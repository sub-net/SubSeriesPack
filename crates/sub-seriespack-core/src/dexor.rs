//! DeXOR (`arxiv:2601.00695`) decimal-space XOR value codecs for `f64` and `f32`.
//!
//! Bit-level case codes per value after the first value (`SSP1` v1 wire format):
//! - `0` (1b): Exact IEEE-754 bit repeat (`v.to_bits() == prev_bits`).
//! - `10` (2b): Reuse `(prev_q, prev_delta, prev_alpha)` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `110` (3b): Reuse `prev_q`, 4-bit `delta` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `1110` (4b): 5-bit `(q + 20)`, 4-bit `delta` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `1111` (4b): Exception Handler (adaptive Exponential Subtraction, guarantees 100% bit-exact lossless round-trip for every IEEE-754 bit pattern including `-0.0`, subnormals, infinities, and payload NaNs).

use crate::bits::{BitReader, BitWriter};
#[cfg(feature = "alloc")]
use crate::bits::{SliceBitReader, VecBitWriter};
use crate::decimal::{
    compute_alpha_pair_f32, compute_alpha_pair_f64, decimal_to_f32, decimal_to_f64, div_pow10_u64,
    exact_int_at_q_f32, exact_int_at_q_f64, find_min_delta_f32, find_min_delta_f64,
    find_tail_f32_after_miss, find_tail_f64_after_miss, is_subnormal_f32, is_subnormal_f64,
    F32_MAX_EXACT_INT, F64_MAX_EXACT_INT, L_BAR, MAX_DELTA_F32, MAX_DELTA_F64, POW10_I64, Q_BIAS,
    Q_MAX, Q_MIN,
};
#[cfg(feature = "alloc")]
use crate::decimal::{POW10_F32, POW10_F64};
use crate::error::SeriesError;

#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) fn cold_eof() -> SeriesError {
    SeriesError::UnexpectedEof
}

#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) fn cold_corrupted(msg: &'static str) -> SeriesError {
    SeriesError::CorruptedStream(msg)
}

#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) fn cold_corrupted_or_eof(inp: &SliceBitReader<'_>, msg: &'static str) -> SeriesError {
    if inp.bits_read() > inp.total_bits() {
        SeriesError::UnexpectedEof
    } else {
        SeriesError::CorruptedStream(msg)
    }
}

#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
pub(crate) fn cold_corrupted_or_eof_after(
    inp: &SliceBitReader<'_>,
    pending_bits: u8,
    msg: &'static str,
) -> SeriesError {
    if inp.bits_read() + (pending_bits as u64) > inp.total_bits() {
        SeriesError::UnexpectedEof
    } else {
        SeriesError::CorruptedStream(msg)
    }
}

/// Exact zero-`idivq` check for whether Case 10 at `delta = d` can profitably shrink to a
/// narrower suffix (`10^1` for `d == 2`, `10^(d-2)` for `d >= 3`).
#[inline(always)]
fn can_shrink_delta(prev_v_int: i64, v_int: i64, d: u8) -> bool {
    if d <= 1 || (prev_v_int ^ v_int) < 0 {
        return false;
    }
    let step_exp = if d == 2 { 1usize } else { (d - 2) as usize };
    if v_int.abs_diff(prev_v_int) >= (POW10_I64[step_exp] as u64) {
        return false;
    }
    div_pow10_u64(v_int.unsigned_abs(), step_exp)
        == div_pow10_u64(prev_v_int.unsigned_abs(), step_exp)
}

pub(crate) const EX_RHO: u8 = 8;
pub(crate) const EX_MAX_EL_F64: u8 = 12;
const EX_MAX_EL_F32: u8 = 9;
const NEG_ZERO_F64_BITS: u64 = 0x8000_0000_0000_0000;
const NEG_ZERO_F32_BITS: u32 = 0x8000_0000;
/// Consecutive exceptions before bypassing decimal tail search (probing 1 in 16 samples).
pub(crate) const EX_BYPASS_THRESHOLD: u8 = 8;
const EX_BYPASS_PROBE_LIMIT: u8 = EX_BYPASS_THRESHOLD + 16;

/// Stateful `O(1)` DeXOR value encoder/decoder state for `f64` (32 bytes, zero heap).
#[derive(Debug, Clone, Copy)]
pub struct DeXorValueStateF64 {
    prev_bits: u64,
    prev_v_int: i64,
    prev_alpha_scaled: i64,
    prev_alpha_sign: i8,
    prev_q: i8,
    prev_delta: u8,
    alpha_valid: bool,
    prev_int_valid: bool,
    ex_el: u8,
    ex_streak: u8,
    ex_run: u8,
}

impl DeXorValueStateF64 {
    /// Creates a new uninitialized value state (seeded by [`Self::init_first`]).
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_bits: 0,
            prev_v_int: 0,
            prev_alpha_scaled: 0,
            prev_alpha_sign: 0,
            prev_q: 0,
            prev_delta: 0,
            alpha_valid: false,
            prev_int_valid: false,
            ex_el: 1,
            ex_streak: 0,
            ex_run: 0,
        }
    }

    /// Seeds the state with the first value of a stream or block (whose raw 64 bits are stored directly).
    #[inline]
    pub fn init_first(&mut self, first_bits: u64) {
        self.prev_bits = first_bits;
        self.prev_v_int = 0;
        self.prev_alpha_scaled = 0;
        self.prev_alpha_sign = 0;
        self.prev_q = 0;
        self.prev_delta = 0;
        self.alpha_valid = false;
        self.prev_int_valid = false;
        self.ex_el = 1;
        self.ex_streak = 0;
        self.ex_run = 0;
    }

    /// Seeds the encoder state with the first value (`prev_q` starts at `0` matching decoder).
    #[inline]
    pub fn init_first_encoder(&mut self, first_bits: u64) {
        self.init_first(first_bits);
    }

    #[cfg(all(
        feature = "alloc",
        feature = "simd",
        target_arch = "x86_64",
        not(target_os = "none")
    ))]
    #[inline(always)]
    pub(crate) const fn prev_bits(&self) -> u64 {
        self.prev_bits
    }

    #[cfg(all(
        feature = "alloc",
        feature = "simd",
        target_arch = "x86_64",
        not(target_os = "none")
    ))]
    #[inline(always)]
    pub(crate) const fn prev_q(&self) -> i8 {
        self.prev_q
    }

    #[cfg(all(
        feature = "alloc",
        feature = "simd",
        target_arch = "x86_64",
        not(target_os = "none")
    ))]
    #[inline(always)]
    pub(crate) const fn ex_run(&self) -> u8 {
        self.ex_run
    }

    /// Encodes a contiguous slice of `f64` values (after `first_bits`) into `out`.
    ///
    /// When `feature = "simd"` is enabled on x86_64, dispatches ONCE per block to a whole-block
    /// `#[target_feature(enable = "avx2")]` encoder (zero inner-loop ABI spills or `vzeroupper`).
    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn encode_block_slice(
        &mut self,
        slice: &[f64],
        out: &mut VecBitWriter,
    ) -> Result<(), SeriesError> {
        #[cfg(feature = "simd")]
        if let Some(res) = crate::simd::try_encode_f64_block_simd(self, slice, out) {
            return res;
        }
        for &v in slice {
            self.encode_next(v, out)?;
        }
        Ok(())
    }

    /// Fast encoder path when caller already proved `exact_int_at_q_f64(val, v_bits, self.prev_q) == Some(v_int)`.
    #[cfg(all(
        feature = "alloc",
        feature = "simd",
        target_arch = "x86_64",
        not(target_os = "none")
    ))]
    #[inline(always)]
    pub(crate) fn encode_next_precomputed(
        &mut self,
        val: f64,
        v_int: i64,
        out: &mut VecBitWriter,
    ) -> Result<(), SeriesError> {
        let v_bits = val.to_bits();
        if v_bits == self.prev_bits {
            out.write_bits_masked(0, 1);
            return Ok(());
        }
        if self.alpha_valid {
            let d = self.prev_delta;
            let beta = v_int - self.prev_alpha_scaled;
            let sign_ok = if self.prev_alpha_sign > 0 {
                beta >= 0
            } else if self.prev_alpha_sign < 0 {
                beta <= 0
            } else {
                true
            };
            if sign_ok
                && beta.unsigned_abs() < (POW10_I64[d as usize] as u64)
                && !(self.prev_int_valid && can_shrink_delta(self.prev_v_int, v_int, d))
            {
                write_header_and_suffix_vec(0b10, 2, self.prev_alpha_sign, d, beta, out);
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
        }
        self.encode_next_with_reuse(val, v_bits, Some(v_int), out)
    }

    /// Encodes the next `f64` value into `out`.
    #[inline]
    pub fn encode_next<W: BitWriter>(&mut self, val: f64, out: &mut W) -> Result<(), SeriesError> {
        let v_bits = val.to_bits();

        // Case 0: exact IEEE-754 bit repeat (1 bit).
        if v_bits == self.prev_bits {
            return out.write_bits(0, 1);
        }

        // Route non-finite, subnormal, and -0.0 straight to the exception handler.
        if !val.is_finite() || is_subnormal_f64(val) || v_bits == NEG_ZERO_F64_BITS {
            return self.encode_exception(v_bits, out);
        }

        // Fast bypass for sustained high-precision (dp=16) exception runs: after 8 consecutive
        // exceptions, route directly to `encode_exception` and probe 1 in 16 samples to re-enter
        // decimal mode cleanly without wasting float scaling/tail searches.
        if self.ex_run >= EX_BYPASS_THRESHOLD {
            if self.ex_run < EX_BYPASS_PROBE_LIMIT {
                self.ex_run += 1;
                return self.encode_exception_bypass(v_bits, out);
            }
            self.ex_run = EX_BYPASS_THRESHOLD;
        }

        // Try reusing prev_q first (avoids .x0 scale thrashing and enables the Case 10 fast path).
        let reuse_candidate = exact_int_at_q_f64(val, v_bits, self.prev_q);

        // Fast path: emit Case 10 directly when v_int fits (prev_q, prev_delta, prev_alpha)
        // and cannot profitably shrink delta.
        if self.alpha_valid {
            if let Some(v_int) = reuse_candidate {
                let d = self.prev_delta;
                let beta = v_int - self.prev_alpha_scaled;
                let sign_ok = if self.prev_alpha_sign > 0 {
                    beta >= 0
                } else if self.prev_alpha_sign < 0 {
                    beta <= 0
                } else {
                    true
                };
                if sign_ok
                    && beta.unsigned_abs() < (POW10_I64[d as usize] as u64)
                    && !(self.prev_int_valid && can_shrink_delta(self.prev_v_int, v_int, d))
                {
                    write_header_and_suffix(0b10, 2, self.prev_alpha_sign, d, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_v_int = v_int;
                    self.prev_int_valid = true;
                    self.ex_run = 0;
                    return Ok(());
                }
            }
        }

        self.encode_next_with_reuse(val, v_bits, reuse_candidate, out)
    }

    #[inline]
    fn encode_next_with_reuse<W: BitWriter>(
        &mut self,
        val: f64,
        v_bits: u64,
        reuse_candidate: Option<i64>,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        let prev_hint = if self.prev_int_valid {
            Some(self.prev_v_int)
        } else {
            None
        };

        // Evaluate reusing prev_q (Case 10 / 110) vs switching to a coarser/finer tail q (Case 1110).
        let reuse_opt = reuse_candidate.and_then(|v_int| {
            find_min_delta_f64(self.prev_bits, prev_hint, v_int, self.prev_q).map(
                |(delta, alpha_sign, alpha_scaled, beta)| {
                    let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                    let is_case10 = self.alpha_valid
                        && delta == self.prev_delta
                        && alpha_sign == self.prev_alpha_sign
                        && alpha_scaled == self.prev_alpha_scaled;
                    let cost = (if is_case10 { 2 } else { 7 }) + sign_b + L_BAR[delta as usize];
                    (
                        cost,
                        is_case10,
                        delta,
                        alpha_sign,
                        alpha_scaled,
                        beta,
                        v_int,
                    )
                },
            )
        });

        // Case 1110 costs at least 13 bits, so skip trailing-zero search whenever `reuse_opt`
        // already costs <= 13 bits (guaranteed winner with zero wasted work).
        let new_q_opt = match reuse_candidate {
            Some(v_int) if v_int != 0 && v_int % 100 == 0 && reuse_opt.is_none_or(|r| r.0 > 13) => {
                let mut q_new = self.prev_q;
                let mut m = v_int;
                while q_new < Q_MAX && m % 10 == 0 {
                    m /= 10;
                    q_new += 1;
                }
                if q_new != self.prev_q && decimal_to_f64(m, q_new).to_bits() == v_bits {
                    find_min_delta_f64(self.prev_bits, None, m, q_new).map(
                        |(delta, alpha_sign, alpha_scaled, beta)| {
                            let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                            let cost = 13 + sign_b + L_BAR[delta as usize];
                            (cost, q_new, delta, alpha_sign, alpha_scaled, beta, m)
                        },
                    )
                } else {
                    None
                }
            }
            Some(_) => None,
            None => {
                find_tail_f64_after_miss(val, v_bits, self.prev_q).and_then(|(q_new, v_int)| {
                    if q_new == self.prev_q {
                        return None;
                    }
                    find_min_delta_f64(self.prev_bits, None, v_int, q_new).map(
                        |(delta, alpha_sign, alpha_scaled, beta)| {
                            let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                            let cost = 13 + sign_b + L_BAR[delta as usize];
                            (cost, q_new, delta, alpha_sign, alpha_scaled, beta, v_int)
                        },
                    )
                })
            }
        };

        match (reuse_opt, new_q_opt) {
            (Some(r), Some(n)) if r.0 <= n.0 => {
                let (_, is_case10, delta, alpha_sign, alpha_scaled, beta, v_int) = r;
                if is_case10 {
                    write_header_and_suffix(0b10, 2, alpha_sign, delta, beta, out)?;
                } else {
                    let hdr = (0b110u64 << 4) | (delta as u64);
                    write_header_and_suffix(hdr, 7, alpha_sign, delta, beta, out)?;
                }
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.prev_delta = delta;
                self.prev_alpha_sign = alpha_sign;
                self.prev_alpha_scaled = alpha_scaled;
                self.alpha_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
            (Some(r), None) => {
                let (_, is_case10, delta, alpha_sign, alpha_scaled, beta, v_int) = r;
                if is_case10 {
                    write_header_and_suffix(0b10, 2, alpha_sign, delta, beta, out)?;
                } else {
                    let hdr = (0b110u64 << 4) | (delta as u64);
                    write_header_and_suffix(hdr, 7, alpha_sign, delta, beta, out)?;
                }
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.prev_delta = delta;
                self.prev_alpha_sign = alpha_sign;
                self.prev_alpha_scaled = alpha_scaled;
                self.alpha_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
            (_, Some(n)) => {
                let (_, q_new, delta, alpha_sign, alpha_scaled, beta, v_int) = n;
                let q_enc = (q_new + Q_BIAS) as u64;
                let hdr = (0b1110u64 << 9) | (q_enc << 4) | (delta as u64);
                write_header_and_suffix(hdr, 13, alpha_sign, delta, beta, out)?;
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.prev_q = q_new;
                self.prev_delta = delta;
                self.prev_alpha_sign = alpha_sign;
                self.prev_alpha_scaled = alpha_scaled;
                self.alpha_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
            (None, None) => {}
        }

        // Case 2: Exception Handler (Exponential Subtraction).
        self.encode_exception(v_bits, out)
    }

    #[inline]
    fn encode_exception<W: BitWriter>(
        &mut self,
        v_bits: u64,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        if self.ex_run < EX_BYPASS_THRESHOLD {
            self.ex_run += 1;
        }
        self.encode_exception_bypass(v_bits, out)
    }

    #[inline(always)]
    fn encode_exception_bypass<W: BitWriter>(
        &mut self,
        v_bits: u64,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        let prev_exp = ((self.prev_bits >> 52) & 0x7FF) as i32;
        let cur_exp = ((v_bits >> 52) & 0x7FF) as i32;
        let es = cur_exp - prev_exp;
        let el = self.ex_el;
        let limit = (1i32 << (el - 1)) - 1;
        let max_code = (1u64 << el) - 1;

        if es.abs() <= limit {
            let code = (es + limit) as u64;
            let sign = (v_bits >> 63) & 1;
            let frac = v_bits & 0x000F_FFFF_FFFF_FFFF;
            let prefix = (0b1111u64 << (el + 1)) | (code << 1) | sign;
            if el <= 7 {
                // Pack the common exponent widths in one accumulator update.
                out.write_bits((prefix << 52) | frac, el + 57)?;
            } else {
                out.write_bits(prefix, el + 5)?;
                out.write_bits(frac, 52)?;
            }
            if el > 1 && es.abs() < (1i32 << (el - 2)) {
                self.ex_streak += 1;
                if self.ex_streak > EX_RHO {
                    self.ex_el -= 1;
                    self.ex_streak = 0;
                }
            } else {
                self.ex_streak = 0;
            }
        } else {
            let prefix = (0b1111u64 << el) | max_code;
            out.write_bits(prefix, el + 4)?;
            out.write_bits(v_bits, 64)?;
            if self.ex_el < EX_MAX_EL_F64 {
                self.ex_el += 1;
            }
            self.ex_streak = 0;
        }

        self.prev_bits = v_bits;
        self.alpha_valid = false;
        self.prev_int_valid = false;
        Ok(())
    }

    /// Decodes the next `f64` value from any [`BitReader`].
    #[inline]
    pub fn decode_next<R: BitReader>(&mut self, inp: &mut R) -> Result<f64, SeriesError> {
        // Case 0: `0` -> exact bit repeat.
        if !inp.read_bit()? {
            return Ok(f64::from_bits(self.prev_bits));
        }

        // Case 10: reuse (prev_q, prev_delta, prev_alpha).
        if !inp.read_bit()? {
            if !self.alpha_valid {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR case 10 without valid cached prefix",
                ));
            }
            let beta = read_suffix(self.prev_alpha_sign, self.prev_delta, inp)?;
            let v_int = self
                .prev_alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
            }
            let val = decimal_to_f64(v_int, self.prev_q);
            self.prev_bits = val.to_bits();
            self.prev_v_int = v_int;
            self.prev_int_valid = true;
            return Ok(val);
        }

        // Case 110: reuse prev_q, new 4-bit delta.
        if !inp.read_bit()? {
            let delta = inp.read_bits(4)? as u8;
            if delta > MAX_DELTA_F64 {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F64 delta"));
            }
            let (alpha_sign, alpha_scaled) =
                compute_alpha_pair_f64(self.prev_bits, self.prev_q, delta);
            let beta = read_suffix(alpha_sign, delta, inp)?;
            let v_int = alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
            }
            let val = decimal_to_f64(v_int, self.prev_q);
            self.prev_bits = val.to_bits();
            self.prev_v_int = v_int;
            self.prev_int_valid = true;
            self.prev_delta = delta;
            self.prev_alpha_sign = alpha_sign;
            self.prev_alpha_scaled = alpha_scaled;
            self.alpha_valid = true;
            return Ok(val);
        }

        // Case 1110: new 5-bit q + 4-bit delta.
        if !inp.read_bit()? {
            let q_enc = inp.read_bits(5)? as i8;
            let q = q_enc - Q_BIAS;
            if !(Q_MIN..=Q_MAX).contains(&q) {
                return Err(SeriesError::CorruptedStream("invalid DeXOR tail q"));
            }
            let delta = inp.read_bits(4)? as u8;
            if delta > MAX_DELTA_F64 {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F64 delta"));
            }
            let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(self.prev_bits, q, delta);
            let beta = read_suffix(alpha_sign, delta, inp)?;
            let v_int = alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
            }
            let val = decimal_to_f64(v_int, q);
            self.prev_bits = val.to_bits();
            self.prev_v_int = v_int;
            self.prev_int_valid = true;
            self.prev_q = q;
            self.prev_delta = delta;
            self.prev_alpha_sign = alpha_sign;
            self.prev_alpha_scaled = alpha_scaled;
            self.alpha_valid = true;
            return Ok(val);
        }

        // Case 1111: Exception Handler (Exponential Subtraction).
        self.decode_exception(inp)
    }

    #[inline]
    fn decode_exception<R: BitReader>(&mut self, inp: &mut R) -> Result<f64, SeriesError> {
        let el = self.ex_el;
        let max_code = (1u64 << el) - 1;
        let code = inp.read_bits(el)?;

        let v_bits = if code == max_code {
            let raw = inp.read_bits(64)?;
            if self.ex_el < EX_MAX_EL_F64 {
                self.ex_el += 1;
            }
            self.ex_streak = 0;
            raw
        } else {
            let limit = (1i32 << (el - 1)) - 1;
            let es = (code as i32) - limit;
            let prev_exp = ((self.prev_bits >> 52) & 0x7FF) as i32;
            let new_exp = prev_exp + es;
            if !(0..=2047).contains(&new_exp) {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR exception exponent out of range",
                ));
            }
            let sign = inp.read_bits(1)?;
            let frac = inp.read_bits(52)?;
            if el > 1 && es.abs() < (1i32 << (el - 2)) {
                self.ex_streak += 1;
                if self.ex_streak > EX_RHO {
                    self.ex_el -= 1;
                    self.ex_streak = 0;
                }
            } else {
                self.ex_streak = 0;
            }
            (sign << 63) | ((new_exp as u64) << 52) | frac
        };

        self.prev_bits = v_bits;
        self.alpha_valid = false;
        self.prev_int_valid = false;
        Ok(f64::from_bits(v_bits))
    }

    /// High-throughput zero-copy block decoder writing directly into pre-sized `dst[..n]`.
    ///
    /// On x86_64 with `feature = "simd"`, dispatches ONCE per block to a whole-block hoisted
    /// `#[target_feature(enable = "avx2")]` decoder (zero inner-loop ABI spills or `vzeroupper`).
    /// On other SIMD targets (AArch64 NEON, WASM `simd128`), uses compile-time SIMD batching.
    #[cfg(feature = "alloc")]
    pub(crate) fn decode_block_into_slice(
        first_bits: u64,
        inp: &mut SliceBitReader<'_>,
        dst: &mut [f64],
    ) -> Result<(), SeriesError> {
        #[cfg(feature = "simd")]
        if let Some(res) = crate::simd::try_decode_f64_block_simd(first_bits, inp, dst) {
            return res;
        }

        let n = dst.len();
        if n == 0 {
            return Ok(());
        }
        let mut last_val = f64::from_bits(first_bits);
        dst[0] = last_val;
        if n == 1 {
            return Ok(());
        }

        let mut prev_alpha_sign = 0i8;
        let mut prev_alpha_scaled = 0i64;
        let mut prev_q = 0i8;
        let mut prev_delta = 0u8;
        let mut alpha_valid = false;
        let mut ex_el = 1u8;
        let mut ex_streak = 0u8;

        // Hoisted Case-10 parameters updated only when (prev_q, prev_delta, prev_alpha_sign) change.
        let mut c10_width = 0u8;
        let mut c10_total_bits = 2u8;
        let mut c10_need_bits = 13u8;
        let mut c10_limit = 1u64;
        let mut c10_scale = 1.0f64;

        // On non-x86_64 SIMD targets (AArch64 NEON / WASM simd128), batch Case 10 runs cleanly.
        #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
        let mut batch_ints = [0i64; 16];
        #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
        let mut batch_len = 0usize;
        #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
        let mut batch_start = 1usize;

        let mut idx = 1usize;
        while idx < n {
            let peek = inp.peek_u64(c10_need_bits);

            // Case 0: exact bit repeat — burst-fill consecutive 0 bits with zero divisions!
            if (peek as i64) >= 0 {
                #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
                if batch_len > 0 {
                    crate::simd::convert_i64_scaled_f64(
                        &batch_ints[..batch_len],
                        prev_q,
                        &mut dst[batch_start..batch_start + batch_len],
                    );
                    last_val = dst[batch_start + batch_len - 1];
                    batch_len = 0;
                }
                let avail = (inp.acc_bits() as usize).min(inp.bits_remaining() as usize);
                let zeros = (peek.leading_zeros() as usize).min(n - idx).min(avail);
                if zeros == 0 {
                    return Err(SeriesError::UnexpectedEof);
                }
                if zeros == 64 {
                    inp.consume(64)?;
                } else {
                    inp.consume_buffered(zeros as u8);
                }
                dst[idx..idx + zeros].fill(last_val);
                idx += zeros;
                continue;
            }

            // Case 10: reuse (prev_q, prev_delta, prev_alpha) — bit 63 == 1, bit 62 == 0.
            if (peek & 0x4000_0000_0000_0000) == 0 {
                if !alpha_valid {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        2,
                        "DeXOR case 10 without valid cached prefix",
                    ));
                }
                if inp.acc_bits() < c10_total_bits {
                    return Err(cold_eof());
                }
                inp.consume_buffered(c10_total_bits);
                let beta = if prev_delta == 0 {
                    0i64
                } else if prev_alpha_sign == 0 {
                    let neg = ((peek >> 61) & 1) != 0;
                    let mag = (peek << 3) >> (64 - c10_width);
                    if mag >= c10_limit {
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
                    }
                    if neg {
                        -(mag as i64)
                    } else {
                        mag as i64
                    }
                } else {
                    let mag = (peek << 2) >> (64 - c10_width);
                    if mag >= c10_limit {
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
                    }
                    if prev_alpha_sign < 0 {
                        -(mag as i64)
                    } else {
                        mag as i64
                    }
                };
                let v_int = prev_alpha_scaled + beta;
                if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa out of range"));
                }
                #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
                {
                    if crate::simd::fits_magic_bias_i64(v_int) {
                        if batch_len == 0 {
                            batch_start = idx;
                        }
                        batch_ints[batch_len] = v_int;
                        batch_len += 1;
                        idx += 1;
                        if batch_len == 16 {
                            crate::simd::convert_i64_scaled_f64(
                                &batch_ints,
                                prev_q,
                                &mut dst[batch_start..batch_start + 16],
                            );
                            last_val = dst[batch_start + 15];
                            batch_len = 0;
                        }
                        continue;
                    }
                    if batch_len > 0 {
                        crate::simd::convert_i64_scaled_f64(
                            &batch_ints[..batch_len],
                            prev_q,
                            &mut dst[batch_start..batch_start + batch_len],
                        );
                        batch_len = 0;
                    }
                }
                let val = if prev_q < 0 {
                    (v_int as f64) / c10_scale
                } else if prev_q > 0 {
                    (v_int as f64) * c10_scale
                } else {
                    v_int as f64
                };
                dst[idx] = val;
                last_val = val;
                idx += 1;
                continue;
            }

            // Cold transition cases (110 / 1110 / 1111): flush pending SIMD batch first.
            #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
            if batch_len > 0 {
                crate::simd::convert_i64_scaled_f64(
                    &batch_ints[..batch_len],
                    prev_q,
                    &mut dst[batch_start..batch_start + batch_len],
                );
                last_val = dst[batch_start + batch_len - 1];
                batch_len = 0;
            }
            let prev_bits = last_val.to_bits();
            let ones = (!peek).leading_zeros();

            if ones == 2 {
                // Case 110: reuse prev_q, new 4-bit delta.
                if inp.acc_bits() < 7 {
                    return Err(cold_eof());
                }
                let delta = ((peek >> 57) & 0xF) as u8;
                if delta > MAX_DELTA_F64 {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        7,
                        "invalid DeXOR F64 delta",
                    ));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(prev_bits, prev_q, delta);
                let width = L_BAR[delta as usize];
                let limit = POW10_I64[delta as usize] as u64;
                let beta = if delta == 0 {
                    inp.consume_buffered(7);
                    0i64
                } else {
                    let need_suffix = if alpha_sign == 0 { width + 1 } else { width };
                    let total = 7 + need_suffix;
                    if total <= 57 && inp.acc_bits() >= total {
                        inp.consume_buffered(total);
                        let (neg, mag) = if alpha_sign == 0 {
                            (((peek >> 56) & 1) != 0, (peek << 8) >> (64 - width))
                        } else {
                            (alpha_sign < 0, (peek << 7) >> (64 - width))
                        };
                        if mag >= limit {
                            return Err(cold_corrupted_or_eof(
                                inp,
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    } else {
                        inp.consume(7)?;
                        read_suffix_fast(alpha_sign, delta, inp)?
                    }
                };
                let Some(v_int) = alpha_scaled.checked_add(beta) else {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa overflow"));
                };
                if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa out of range"));
                }
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                c10_width = width;
                c10_total_bits = if delta == 0 {
                    2
                } else if alpha_sign == 0 {
                    width + 3
                } else {
                    width + 2
                };
                c10_need_bits = c10_total_bits.max(13);
                c10_limit = limit;

                let val = if prev_q < 0 {
                    (v_int as f64) / c10_scale
                } else if prev_q > 0 {
                    (v_int as f64) * c10_scale
                } else {
                    v_int as f64
                };
                dst[idx] = val;
                last_val = val;
                idx += 1;
            } else if ones == 3 {
                // Case 1110: new 5-bit q + 4-bit delta.
                if inp.acc_bits() < 13 {
                    return Err(cold_eof());
                }
                let q_enc = ((peek >> 55) & 0x1F) as i8;
                let q = q_enc - Q_BIAS;
                if !(Q_MIN..=Q_MAX).contains(&q) {
                    return Err(cold_corrupted_or_eof_after(inp, 13, "invalid DeXOR tail q"));
                }
                let delta = ((peek >> 51) & 0xF) as u8;
                if delta > MAX_DELTA_F64 {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        13,
                        "invalid DeXOR F64 delta",
                    ));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(prev_bits, q, delta);
                let width = L_BAR[delta as usize];
                let limit = POW10_I64[delta as usize] as u64;
                let beta = if delta == 0 {
                    inp.consume_buffered(13);
                    0i64
                } else {
                    let need_suffix = if alpha_sign == 0 { width + 1 } else { width };
                    let total = 13 + need_suffix;
                    if total <= 57 && inp.acc_bits() >= total {
                        inp.consume_buffered(total);
                        let (neg, mag) = if alpha_sign == 0 {
                            (((peek >> 50) & 1) != 0, (peek << 14) >> (64 - width))
                        } else {
                            (alpha_sign < 0, (peek << 13) >> (64 - width))
                        };
                        if mag >= limit {
                            return Err(cold_corrupted_or_eof(
                                inp,
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    } else {
                        inp.consume(13)?;
                        read_suffix_fast(alpha_sign, delta, inp)?
                    }
                };
                let Some(v_int) = alpha_scaled.checked_add(beta) else {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa overflow"));
                };
                if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa out of range"));
                }
                prev_q = q;
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                c10_width = width;
                c10_total_bits = if delta == 0 {
                    2
                } else if alpha_sign == 0 {
                    width + 3
                } else {
                    width + 2
                };
                c10_need_bits = c10_total_bits.max(13);
                c10_limit = limit;
                c10_scale = POW10_F64[q.unsigned_abs() as usize];

                let val = if q < 0 {
                    (v_int as f64) / c10_scale
                } else if q > 0 {
                    (v_int as f64) * c10_scale
                } else {
                    v_int as f64
                };
                dst[idx] = val;
                last_val = val;
                idx += 1;
            } else {
                // Case 1111: Exception Handler (Exponential Subtraction).
                inp.consume(4)?;
                let max_code = (1u64 << ex_el) - 1;
                let code = inp.read_bits(ex_el)?;
                let v_bits = if code == max_code {
                    let raw = inp.read_bits(64)?;
                    if ex_el < EX_MAX_EL_F64 {
                        ex_el += 1;
                    }
                    ex_streak = 0;
                    raw
                } else {
                    let limit = (1i32 << (ex_el - 1)) - 1;
                    let es = (code as i32) - limit;
                    let prev_exp = ((prev_bits >> 52) & 0x7FF) as i32;
                    let new_exp = prev_exp + es;
                    if !(0..=2047).contains(&new_exp) {
                        return Err(cold_corrupted("DeXOR exception exponent out of range"));
                    }
                    let sign_and_frac = inp.read_bits(53)?;
                    let sign = sign_and_frac >> 52;
                    let frac = sign_and_frac & 0x000F_FFFF_FFFF_FFFF;
                    if ex_el > 1 && es.abs() < (1i32 << (ex_el - 2)) {
                        ex_streak += 1;
                        if ex_streak > EX_RHO {
                            ex_el -= 1;
                            ex_streak = 0;
                        }
                    } else {
                        ex_streak = 0;
                    }
                    (sign << 63) | ((new_exp as u64) << 52) | frac
                };
                alpha_valid = false;
                c10_need_bits = 13;
                last_val = f64::from_bits(v_bits);
                dst[idx] = last_val;
                idx += 1;
            }
        }

        #[cfg(all(feature = "simd", not(target_arch = "x86_64")))]
        if batch_len > 0 {
            crate::simd::convert_i64_scaled_f64(
                &batch_ints[..batch_len],
                prev_q,
                &mut dst[batch_start..batch_start + batch_len],
            );
        }

        inp.check_eof()
    }
}

impl Default for DeXorValueStateF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful `O(1)` DeXOR value encoder/decoder state for `f32` (32 bytes, zero heap).
#[derive(Debug, Clone, Copy)]
pub struct DeXorValueStateF32 {
    prev_bits: u32,
    prev_v_int: i64,
    prev_alpha_scaled: i64,
    prev_alpha_sign: i8,
    prev_q: i8,
    prev_delta: u8,
    alpha_valid: bool,
    prev_int_valid: bool,
    ex_el: u8,
    ex_streak: u8,
    ex_run: u8,
}

impl DeXorValueStateF32 {
    /// Creates a new uninitialized `f32` value state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_bits: 0,
            prev_v_int: 0,
            prev_alpha_scaled: 0,
            prev_alpha_sign: 0,
            prev_q: 0,
            prev_delta: 0,
            alpha_valid: false,
            prev_int_valid: false,
            ex_el: 1,
            ex_streak: 0,
            ex_run: 0,
        }
    }

    /// Seeds the state with the first `f32` value's raw 32 bits.
    #[inline]
    pub fn init_first(&mut self, first_bits: u32) {
        self.prev_bits = first_bits;
        self.prev_v_int = 0;
        self.prev_alpha_scaled = 0;
        self.prev_alpha_sign = 0;
        self.prev_q = 0;
        self.prev_delta = 0;
        self.alpha_valid = false;
        self.prev_int_valid = false;
        self.ex_el = 1;
        self.ex_streak = 0;
        self.ex_run = 0;
    }

    /// Encodes the next `f32` value into `out`.
    #[inline]
    pub fn encode_next<W: BitWriter>(&mut self, val: f32, out: &mut W) -> Result<(), SeriesError> {
        let v_bits = val.to_bits();

        if v_bits == self.prev_bits {
            return out.write_bits(0, 1);
        }

        if !val.is_finite() || is_subnormal_f32(val) || v_bits == NEG_ZERO_F32_BITS {
            return self.encode_exception(v_bits, out);
        }

        if self.ex_run >= EX_BYPASS_THRESHOLD {
            if self.ex_run < EX_BYPASS_PROBE_LIMIT {
                self.ex_run += 1;
                return self.encode_exception_bypass(v_bits, out);
            }
            self.ex_run = EX_BYPASS_THRESHOLD;
        }

        let reuse_candidate = exact_int_at_q_f32(val, v_bits, self.prev_q);

        if self.alpha_valid {
            if let Some(v_int) = reuse_candidate {
                let d = self.prev_delta;
                let beta = v_int - self.prev_alpha_scaled;
                let sign_ok = if self.prev_alpha_sign > 0 {
                    beta >= 0
                } else if self.prev_alpha_sign < 0 {
                    beta <= 0
                } else {
                    true
                };
                if sign_ok
                    && beta.unsigned_abs() < (POW10_I64[d as usize] as u64)
                    && !(self.prev_int_valid && can_shrink_delta(self.prev_v_int, v_int, d))
                {
                    write_header_and_suffix(0b10, 2, self.prev_alpha_sign, d, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_v_int = v_int;
                    self.prev_int_valid = true;
                    self.ex_run = 0;
                    return Ok(());
                }
            }
        }

        let prev_hint = if self.prev_int_valid {
            Some(self.prev_v_int)
        } else {
            None
        };

        let reuse_opt = reuse_candidate.and_then(|v_int| {
            find_min_delta_f32(self.prev_bits, prev_hint, v_int, self.prev_q).map(
                |(delta, alpha_sign, alpha_scaled, beta)| {
                    let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                    let is_case10 = self.alpha_valid
                        && delta == self.prev_delta
                        && alpha_sign == self.prev_alpha_sign
                        && alpha_scaled == self.prev_alpha_scaled;
                    let cost = (if is_case10 { 2 } else { 7 }) + sign_b + L_BAR[delta as usize];
                    (
                        cost,
                        is_case10,
                        delta,
                        alpha_sign,
                        alpha_scaled,
                        beta,
                        v_int,
                    )
                },
            )
        });

        let new_q_opt = match reuse_candidate {
            Some(v_int) if v_int != 0 && v_int % 100 == 0 && reuse_opt.is_none_or(|r| r.0 > 13) => {
                let mut q_new = self.prev_q;
                let mut m = v_int;
                while q_new < Q_MAX && m % 10 == 0 {
                    m /= 10;
                    q_new += 1;
                }
                if q_new != self.prev_q && decimal_to_f32(m, q_new).to_bits() == v_bits {
                    find_min_delta_f32(self.prev_bits, None, m, q_new).map(
                        |(delta, alpha_sign, alpha_scaled, beta)| {
                            let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                            let cost = 13 + sign_b + L_BAR[delta as usize];
                            (cost, q_new, delta, alpha_sign, alpha_scaled, beta, m)
                        },
                    )
                } else {
                    None
                }
            }
            Some(_) => None,
            None => {
                find_tail_f32_after_miss(val, v_bits, self.prev_q).and_then(|(q_new, v_int)| {
                    if q_new == self.prev_q {
                        return None;
                    }
                    find_min_delta_f32(self.prev_bits, None, v_int, q_new).map(
                        |(delta, alpha_sign, alpha_scaled, beta)| {
                            let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                            let cost = 13 + sign_b + L_BAR[delta as usize];
                            (cost, q_new, delta, alpha_sign, alpha_scaled, beta, v_int)
                        },
                    )
                })
            }
        };

        match (reuse_opt, new_q_opt) {
            (Some(r), Some(n)) if r.0 <= n.0 => {
                let (_, is_case10, delta, alpha_sign, alpha_scaled, beta, v_int) = r;
                if is_case10 {
                    write_header_and_suffix(0b10, 2, alpha_sign, delta, beta, out)?;
                } else {
                    let hdr = (0b110u64 << 4) | (delta as u64);
                    write_header_and_suffix(hdr, 7, alpha_sign, delta, beta, out)?;
                }
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.prev_delta = delta;
                self.prev_alpha_sign = alpha_sign;
                self.prev_alpha_scaled = alpha_scaled;
                self.alpha_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
            (Some(r), None) => {
                let (_, is_case10, delta, alpha_sign, alpha_scaled, beta, v_int) = r;
                if is_case10 {
                    write_header_and_suffix(0b10, 2, alpha_sign, delta, beta, out)?;
                } else {
                    let hdr = (0b110u64 << 4) | (delta as u64);
                    write_header_and_suffix(hdr, 7, alpha_sign, delta, beta, out)?;
                }
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.prev_delta = delta;
                self.prev_alpha_sign = alpha_sign;
                self.prev_alpha_scaled = alpha_scaled;
                self.alpha_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
            (_, Some(n)) => {
                let (_, q_new, delta, alpha_sign, alpha_scaled, beta, v_int) = n;
                let q_enc = (q_new + Q_BIAS) as u64;
                let hdr = (0b1110u64 << 9) | (q_enc << 4) | (delta as u64);
                write_header_and_suffix(hdr, 13, alpha_sign, delta, beta, out)?;
                self.prev_bits = v_bits;
                self.prev_v_int = v_int;
                self.prev_int_valid = true;
                self.prev_q = q_new;
                self.prev_delta = delta;
                self.prev_alpha_sign = alpha_sign;
                self.prev_alpha_scaled = alpha_scaled;
                self.alpha_valid = true;
                self.ex_run = 0;
                return Ok(());
            }
            (None, None) => {}
        }

        self.encode_exception(v_bits, out)
    }

    #[inline]
    fn encode_exception<W: BitWriter>(
        &mut self,
        v_bits: u32,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        if self.ex_run < EX_BYPASS_THRESHOLD {
            self.ex_run += 1;
        }
        self.encode_exception_bypass(v_bits, out)
    }

    #[inline(always)]
    fn encode_exception_bypass<W: BitWriter>(
        &mut self,
        v_bits: u32,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        let prev_exp = ((self.prev_bits >> 23) & 0xFF) as i32;
        let cur_exp = ((v_bits >> 23) & 0xFF) as i32;
        let es = cur_exp - prev_exp;
        let el = self.ex_el;
        let limit = (1i32 << (el - 1)) - 1;
        let max_code = (1u64 << el) - 1;

        if es.abs() <= limit {
            let code = (es + limit) as u64;
            let sign = ((v_bits >> 31) & 1) as u64;
            let frac = (v_bits & 0x007F_FFFF) as u64;
            let word = (0b1111u64 << (el + 24)) | (code << 24) | (sign << 23) | frac;
            out.write_bits(word, el + 28)?;
            if el > 1 && es.abs() < (1i32 << (el - 2)) {
                self.ex_streak += 1;
                if self.ex_streak > EX_RHO {
                    self.ex_el -= 1;
                    self.ex_streak = 0;
                }
            } else {
                self.ex_streak = 0;
            }
        } else {
            let word = (0b1111u64 << (el + 32)) | (max_code << 32) | (v_bits as u64);
            out.write_bits(word, el + 36)?;
            if self.ex_el < EX_MAX_EL_F32 {
                self.ex_el += 1;
            }
            self.ex_streak = 0;
        }

        self.prev_bits = v_bits;
        self.alpha_valid = false;
        self.prev_int_valid = false;
        Ok(())
    }

    /// Decodes the next `f32` value from any [`BitReader`].
    #[inline]
    pub fn decode_next<R: BitReader>(&mut self, inp: &mut R) -> Result<f32, SeriesError> {
        if !inp.read_bit()? {
            return Ok(f32::from_bits(self.prev_bits));
        }

        if !inp.read_bit()? {
            if !self.alpha_valid {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR F32 case 10 without valid cached prefix",
                ));
            }
            let beta = read_suffix(self.prev_alpha_sign, self.prev_delta, inp)?;
            let v_int = self
                .prev_alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR F32 mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR F32 mantissa out of range",
                ));
            }
            let val = decimal_to_f32(v_int, self.prev_q);
            self.prev_bits = val.to_bits();
            self.prev_v_int = v_int;
            self.prev_int_valid = true;
            return Ok(val);
        }

        if !inp.read_bit()? {
            let delta = inp.read_bits(4)? as u8;
            if delta > MAX_DELTA_F32 {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F32 delta"));
            }
            let (alpha_sign, alpha_scaled) =
                compute_alpha_pair_f32(self.prev_bits, self.prev_q, delta);
            let beta = read_suffix(alpha_sign, delta, inp)?;
            let v_int = alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR F32 mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR F32 mantissa out of range",
                ));
            }
            let val = decimal_to_f32(v_int, self.prev_q);
            self.prev_bits = val.to_bits();
            self.prev_v_int = v_int;
            self.prev_int_valid = true;
            self.prev_delta = delta;
            self.prev_alpha_sign = alpha_sign;
            self.prev_alpha_scaled = alpha_scaled;
            self.alpha_valid = true;
            return Ok(val);
        }

        if !inp.read_bit()? {
            let q_enc = inp.read_bits(5)? as i8;
            let q = q_enc - Q_BIAS;
            if !(Q_MIN..=Q_MAX).contains(&q) {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F32 tail q"));
            }
            let delta = inp.read_bits(4)? as u8;
            if delta > MAX_DELTA_F32 {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F32 delta"));
            }
            let (alpha_sign, alpha_scaled) = compute_alpha_pair_f32(self.prev_bits, q, delta);
            let beta = read_suffix(alpha_sign, delta, inp)?;
            let v_int = alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR F32 mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR F32 mantissa out of range",
                ));
            }
            let val = decimal_to_f32(v_int, q);
            self.prev_bits = val.to_bits();
            self.prev_v_int = v_int;
            self.prev_int_valid = true;
            self.prev_q = q;
            self.prev_delta = delta;
            self.prev_alpha_sign = alpha_sign;
            self.prev_alpha_scaled = alpha_scaled;
            self.alpha_valid = true;
            return Ok(val);
        }

        self.decode_exception(inp)
    }

    #[inline]
    fn decode_exception<R: BitReader>(&mut self, inp: &mut R) -> Result<f32, SeriesError> {
        let el = self.ex_el;
        let max_code = (1u64 << el) - 1;
        let code = inp.read_bits(el)?;

        let v_bits = if code == max_code {
            let raw = inp.read_bits(32)? as u32;
            if self.ex_el < EX_MAX_EL_F32 {
                self.ex_el += 1;
            }
            self.ex_streak = 0;
            raw
        } else {
            let limit = (1i32 << (el - 1)) - 1;
            let es = (code as i32) - limit;
            let prev_exp = ((self.prev_bits >> 23) & 0xFF) as i32;
            let new_exp = prev_exp + es;
            if !(0..=255).contains(&new_exp) {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR F32 exception exponent out of range",
                ));
            }
            let sign = inp.read_bits(1)? as u32;
            let frac = inp.read_bits(23)? as u32;
            if el > 1 && es.abs() < (1i32 << (el - 2)) {
                self.ex_streak += 1;
                if self.ex_streak > EX_RHO {
                    self.ex_el -= 1;
                    self.ex_streak = 0;
                }
            } else {
                self.ex_streak = 0;
            }
            (sign << 31) | ((new_exp as u32) << 23) | frac
        };

        self.prev_bits = v_bits;
        self.alpha_valid = false;
        self.prev_int_valid = false;
        Ok(f32::from_bits(v_bits))
    }

    /// High-throughput zero-copy block decoder writing directly into pre-sized `dst[..n]`.
    #[cfg(feature = "alloc")]
    pub(crate) fn decode_block_into_slice(
        first_bits: u32,
        inp: &mut SliceBitReader<'_>,
        dst: &mut [f32],
    ) -> Result<(), SeriesError> {
        let n = dst.len();
        if n == 0 {
            return Ok(());
        }
        let mut last_val = f32::from_bits(first_bits);
        dst[0] = last_val;
        if n == 1 {
            return Ok(());
        }

        let mut prev_alpha_sign = 0i8;
        let mut prev_alpha_scaled = 0i64;
        let mut prev_q = 0i8;
        let mut prev_delta = 0u8;
        let mut alpha_valid = false;
        let mut ex_el = 1u8;
        let mut ex_streak = 0u8;

        let mut c10_width = 0u8;
        let mut c10_total_bits = 2u8;
        let mut c10_need_bits = 13u8;
        let mut c10_limit = 1u64;
        let mut c10_fast_f32 = true;
        let mut c10_scale_f32 = 1.0f32;

        let mut idx = 1usize;
        while idx < n {
            let peek = inp.peek_u64(c10_need_bits);

            if (peek as i64) >= 0 {
                let avail = (inp.acc_bits() as usize).min(inp.bits_remaining() as usize);
                let zeros = (peek.leading_zeros() as usize).min(n - idx).min(avail);
                if zeros == 0 {
                    return Err(SeriesError::UnexpectedEof);
                }
                if zeros == 64 {
                    inp.consume(64)?;
                } else {
                    inp.consume_buffered(zeros as u8);
                }
                dst[idx..idx + zeros].fill(last_val);
                idx += zeros;
                continue;
            }

            if (peek & 0x4000_0000_0000_0000) == 0 {
                if !alpha_valid {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        2,
                        "DeXOR F32 case 10 without valid cached prefix",
                    ));
                }
                if inp.acc_bits() < c10_total_bits {
                    return Err(cold_eof());
                }
                inp.consume_buffered(c10_total_bits);
                let beta = if prev_delta == 0 {
                    0i64
                } else if prev_alpha_sign == 0 {
                    let neg = ((peek >> 61) & 1) != 0;
                    let mag = (peek << 3) >> (64 - c10_width);
                    if mag >= c10_limit {
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
                    }
                    if neg {
                        -(mag as i64)
                    } else {
                        mag as i64
                    }
                } else {
                    let mag = (peek << 2) >> (64 - c10_width);
                    if mag >= c10_limit {
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
                    }
                    if prev_alpha_sign < 0 {
                        -(mag as i64)
                    } else {
                        mag as i64
                    }
                };
                let v_int = prev_alpha_scaled + beta;
                if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                    return Err(cold_corrupted_or_eof(
                        inp,
                        "DeXOR F32 mantissa out of range",
                    ));
                }
                let val = if c10_fast_f32 {
                    if prev_q < 0 {
                        (v_int as f32) / c10_scale_f32
                    } else if prev_q > 0 {
                        (v_int as f32) * c10_scale_f32
                    } else {
                        v_int as f32
                    }
                } else {
                    decimal_to_f32(v_int, prev_q)
                };
                dst[idx] = val;
                last_val = val;
                idx += 1;
                continue;
            }

            let prev_bits = last_val.to_bits();
            let ones = (!peek).leading_zeros();

            if ones == 2 {
                if inp.acc_bits() < 7 {
                    return Err(cold_eof());
                }
                let delta = ((peek >> 57) & 0xF) as u8;
                if delta > MAX_DELTA_F32 {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        7,
                        "invalid DeXOR F32 delta",
                    ));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f32(prev_bits, prev_q, delta);
                let width = L_BAR[delta as usize];
                let limit = POW10_I64[delta as usize] as u64;
                let beta = if delta == 0 {
                    inp.consume_buffered(7);
                    0i64
                } else {
                    let need_suffix = if alpha_sign == 0 { width + 1 } else { width };
                    let total = 7 + need_suffix;
                    if total <= 57 && inp.acc_bits() >= total {
                        inp.consume_buffered(total);
                        let (neg, mag) = if alpha_sign == 0 {
                            (((peek >> 56) & 1) != 0, (peek << 8) >> (64 - width))
                        } else {
                            (alpha_sign < 0, (peek << 7) >> (64 - width))
                        };
                        if mag >= limit {
                            return Err(cold_corrupted_or_eof(
                                inp,
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    } else {
                        inp.consume(7)?;
                        read_suffix_fast(alpha_sign, delta, inp)?
                    }
                };
                let Some(v_int) = alpha_scaled.checked_add(beta) else {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR F32 mantissa overflow"));
                };
                if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                    return Err(cold_corrupted_or_eof(
                        inp,
                        "DeXOR F32 mantissa out of range",
                    ));
                }
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                c10_width = width;
                c10_total_bits = if delta == 0 {
                    2
                } else if alpha_sign == 0 {
                    width + 3
                } else {
                    width + 2
                };
                c10_need_bits = c10_total_bits.max(13);
                c10_limit = limit;
                let val = decimal_to_f32(v_int, prev_q);
                dst[idx] = val;
                last_val = val;
                idx += 1;
            } else if ones == 3 {
                if inp.acc_bits() < 13 {
                    return Err(cold_eof());
                }
                let q_enc = ((peek >> 55) & 0x1F) as i8;
                let q = q_enc - Q_BIAS;
                if !(Q_MIN..=Q_MAX).contains(&q) {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        13,
                        "invalid DeXOR F32 tail q",
                    ));
                }
                let delta = ((peek >> 51) & 0xF) as u8;
                if delta > MAX_DELTA_F32 {
                    return Err(cold_corrupted_or_eof_after(
                        inp,
                        13,
                        "invalid DeXOR F32 delta",
                    ));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f32(prev_bits, q, delta);
                let width = L_BAR[delta as usize];
                let limit = POW10_I64[delta as usize] as u64;
                let beta = if delta == 0 {
                    inp.consume_buffered(13);
                    0i64
                } else {
                    let need_suffix = if alpha_sign == 0 { width + 1 } else { width };
                    let total = 13 + need_suffix;
                    if total <= 57 && inp.acc_bits() >= total {
                        inp.consume_buffered(total);
                        let (neg, mag) = if alpha_sign == 0 {
                            (((peek >> 50) & 1) != 0, (peek << 14) >> (64 - width))
                        } else {
                            (alpha_sign < 0, (peek << 13) >> (64 - width))
                        };
                        if mag >= limit {
                            return Err(cold_corrupted_or_eof(
                                inp,
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    } else {
                        inp.consume(13)?;
                        read_suffix_fast(alpha_sign, delta, inp)?
                    }
                };
                let Some(v_int) = alpha_scaled.checked_add(beta) else {
                    return Err(cold_corrupted_or_eof(inp, "DeXOR F32 mantissa overflow"));
                };
                if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                    return Err(cold_corrupted_or_eof(
                        inp,
                        "DeXOR F32 mantissa out of range",
                    ));
                }
                prev_q = q;
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                c10_width = width;
                c10_total_bits = if delta == 0 {
                    2
                } else if alpha_sign == 0 {
                    width + 3
                } else {
                    width + 2
                };
                c10_need_bits = c10_total_bits.max(13);
                c10_limit = limit;
                c10_fast_f32 = (-10..=10).contains(&q);
                c10_scale_f32 = if c10_fast_f32 {
                    POW10_F32[q.unsigned_abs() as usize]
                } else {
                    1.0
                };
                let val = decimal_to_f32(v_int, q);
                dst[idx] = val;
                last_val = val;
                idx += 1;
            } else {
                inp.consume(4)?;
                let max_code = (1u64 << ex_el) - 1;
                let code = inp.read_bits(ex_el)?;
                let v_bits = if code == max_code {
                    let raw = inp.read_bits(32)? as u32;
                    if ex_el < EX_MAX_EL_F32 {
                        ex_el += 1;
                    }
                    ex_streak = 0;
                    raw
                } else {
                    let limit = (1i32 << (ex_el - 1)) - 1;
                    let es = (code as i32) - limit;
                    let prev_exp = ((prev_bits >> 23) & 0xFF) as i32;
                    let new_exp = prev_exp + es;
                    if !(0..=255).contains(&new_exp) {
                        return Err(cold_corrupted("DeXOR F32 exception exponent out of range"));
                    }
                    let sf = inp.read_bits(24)? as u32;
                    let sign = sf >> 23;
                    let frac = sf & 0x007F_FFFF;
                    if ex_el > 1 && es.abs() < (1i32 << (ex_el - 2)) {
                        ex_streak += 1;
                        if ex_streak > EX_RHO {
                            ex_el -= 1;
                            ex_streak = 0;
                        }
                    } else {
                        ex_streak = 0;
                    }
                    (sign << 31) | ((new_exp as u32) << 23) | frac
                };
                alpha_valid = false;
                c10_need_bits = 13;
                last_val = f32::from_bits(v_bits);
                dst[idx] = last_val;
                idx += 1;
            }
        }

        inp.check_eof()
    }
}

impl Default for DeXorValueStateF32 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Infallible hot-path variant of [`write_header_and_suffix`] targeting [`VecBitWriter`].
#[cfg(all(
    feature = "alloc",
    feature = "simd",
    target_arch = "x86_64",
    not(target_os = "none")
))]
#[inline(always)]
fn write_header_and_suffix_vec(
    header: u64,
    header_bits: u8,
    alpha_sign: i8,
    delta: u8,
    beta: i64,
    out: &mut VecBitWriter,
) {
    if delta == 0 {
        out.write_bits_masked(header, header_bits);
        return;
    }
    let width = L_BAR[delta as usize];
    let mag = beta.unsigned_abs();
    if alpha_sign == 0 {
        let sign_bit = u64::from(beta < 0);
        let shift = width + 1;
        out.write_bits_masked(
            (header << shift) | (sign_bit << width) | mag,
            header_bits + shift,
        );
    } else {
        out.write_bits_masked((header << width) | mag, header_bits + width);
    }
}

/// Fuses case header (`2`, `7`, or `13` bits) + optional sign bit + suffix (`L_BAR[delta]` bits)
/// into a single `BitWriter::write_bits` call (`<= 64` bits total).
#[inline(always)]
fn write_header_and_suffix<W: BitWriter>(
    header: u64,
    header_bits: u8,
    alpha_sign: i8,
    delta: u8,
    beta: i64,
    out: &mut W,
) -> Result<(), SeriesError> {
    if delta == 0 {
        return out.write_bits(header, header_bits);
    }
    let width = L_BAR[delta as usize];
    let mag = beta.unsigned_abs();
    if alpha_sign == 0 {
        let sign_bit = u64::from(beta < 0);
        let shift = width + 1;
        out.write_bits(
            (header << shift) | (sign_bit << width) | mag,
            header_bits + shift,
        )
    } else {
        out.write_bits((header << width) | mag, header_bits + width)
    }
}

#[inline(always)]
fn read_suffix<R: BitReader>(alpha_sign: i8, delta: u8, inp: &mut R) -> Result<i64, SeriesError> {
    if delta == 0 {
        return Ok(0);
    }
    let width = L_BAR[delta as usize];
    let (neg, mag) = if alpha_sign == 0 {
        let raw = inp.read_bits(width + 1)?;
        let neg = (raw >> width) != 0;
        let mag = raw & ((1u64 << width) - 1);
        (neg, mag)
    } else {
        let mag = inp.read_bits(width)?;
        (alpha_sign < 0, mag)
    };
    if mag >= (POW10_I64[delta as usize] as u64) {
        return Err(SeriesError::CorruptedStream(
            "DeXOR suffix exceeds 10^delta",
        ));
    }
    Ok(if neg { -(mag as i64) } else { mag as i64 })
}

#[inline(always)]
#[cfg(feature = "alloc")]
pub(crate) fn read_suffix_fast(
    alpha_sign: i8,
    delta: u8,
    inp: &mut SliceBitReader<'_>,
) -> Result<i64, SeriesError> {
    if delta == 0 {
        return Ok(0);
    }
    let width = L_BAR[delta as usize];
    let limit = POW10_I64[delta as usize] as u64;
    let peek = inp.peek_u64(width + 1);
    let (neg, mag) = if alpha_sign == 0 {
        inp.consume(width + 1)?;
        let neg = (peek >> 63) != 0;
        let mag = (peek << 1) >> (64 - width);
        (neg, mag)
    } else {
        inp.consume(width)?;
        let mag = peek >> (64 - width);
        (alpha_sign < 0, mag)
    };
    if mag >= limit {
        return Err(SeriesError::CorruptedStream(
            "DeXOR suffix exceeds 10^delta",
        ));
    }
    Ok(if neg { -(mag as i64) } else { mag as i64 })
}

// ---------------------------------------------------------------------------
// Adaptive Gorilla Binary-XOR F64 Codec (`CODEC_BINARY_XOR = 1`)
// ---------------------------------------------------------------------------

/// Encodes `slice` (samples `1..n` after `first_bits`) using Gorilla `u64` Binary-XOR:
/// - `xor == 0`: `0` (1 bit)
/// - `xor != 0` fitting cached `(prev_lead, prev_trail)` when `reuse_len <= meaningful_len + 12`:
///   `10` + `(xor >> prev_trail)` in `64 - prev_lead - prev_trail` bits
/// - Otherwise: `11` + `6b lead` (`0..=63`) + `6b (meaningful_len - 1)` (`0..=63`)
///   + `(xor >> trail)` in `meaningful_len` bits.
///
/// Guarantees 100% `to_bits()` bit-exact lossless reconstruction for every IEEE-754 `f64`
/// bit pattern (`-0.0`, subnormals, infinities, canonical and payload NaNs, random `u64`).
#[inline]
pub fn encode_binary_xor_f64_block<W: BitWriter>(
    first_bits: u64,
    slice: &[f64],
    out: &mut W,
) -> Result<(), SeriesError> {
    let mut prev_bits = first_bits;
    let mut prev_lead = 255u8;
    let mut prev_trail = 0u8;

    for &val in slice {
        let bits = val.to_bits();
        let xor = bits ^ prev_bits;
        if xor == 0 {
            out.write_bits(0, 1)?;
            continue;
        }
        let lead = xor.leading_zeros() as u8;
        let trail = xor.trailing_zeros() as u8;
        let meaningful_len = 64 - lead - trail;

        // The two excess zero counts must both be nonnegative and
        // their sum must fit the 12-bit saving from window reuse.
        if (lead >= prev_lead) & (trail >= prev_trail) {
            let reuse_len = 64 - prev_lead - prev_trail;
            if reuse_len <= meaningful_len + 12 {
                let payload = xor >> prev_trail;
                if reuse_len <= 62 {
                    out.write_bits((0b10u64 << reuse_len) | payload, 2 + reuse_len)?;
                } else {
                    out.write_bits(0b10, 2)?;
                    out.write_bits(payload, reuse_len)?;
                }
                prev_bits = bits;
                continue;
            }
        }

        let hdr = (0b11u64 << 12) | ((lead as u64) << 6) | ((meaningful_len - 1) as u64);
        let payload = xor >> trail;
        if meaningful_len <= 50 {
            out.write_bits((hdr << meaningful_len) | payload, 14 + meaningful_len)?;
        } else {
            out.write_bits(hdr, 14)?;
            out.write_bits(payload, meaningful_len)?;
        }
        prev_lead = lead;
        prev_trail = trail;
        prev_bits = bits;
    }
    Ok(())
}

/// Decodes a Gorilla `u64` Binary-XOR block (`CODEC_BINARY_XOR = 1`) directly into `dst[..n]`
/// (writing `f64::from_bits(first_bits)` at `dst[0]` and decoding `dst[1..n]` from `inp`).
#[cfg(feature = "alloc")]
#[inline]
pub fn decode_binary_xor_f64_into_slice(
    first_bits: u64,
    inp: &mut SliceBitReader<'_>,
    dst: &mut [f64],
) -> Result<(), SeriesError> {
    let n = dst.len();
    if n == 0 {
        return Ok(());
    }
    let mut prev_bits = first_bits;
    dst[0] = f64::from_bits(first_bits);
    if n == 1 {
        return Ok(());
    }

    let mut prev_trail = 0u8;
    let mut prev_len = 0u8;

    let mut idx = 1usize;
    while idx < n {
        let peek = inp.peek_u64(56);
        // Fast burst path for consecutive `0` bits (exact bit repeats).
        if (peek as i64) >= 0 {
            let avail = (inp.acc_bits() as usize).min(inp.bits_remaining() as usize);
            let zeros = (peek.leading_zeros() as usize).min(n - idx).min(avail);
            if zeros == 0 {
                return Err(SeriesError::UnexpectedEof);
            }
            if zeros == 64 {
                inp.consume(64)?;
            } else {
                inp.consume_buffered(zeros as u8);
            }
            dst[idx..idx + zeros].fill(f64::from_bits(prev_bits));
            idx += zeros;
            continue;
        }

        if (peek & 0x4000_0000_0000_0000) == 0 {
            // Case 10: reuse previous (lead, trail) window.
            if prev_len == 0 {
                return Err(SeriesError::CorruptedStream(
                    "Binary-XOR reuse without prior window",
                ));
            }
            let start = idx;
            while n - idx >= 4 {
                if let Some([a, b, c, d]) = inp.read_reuse_four(2 + prev_len) {
                    let ab = a ^ b;
                    let abc = ab ^ c;
                    let abcd = ab ^ (c ^ d);
                    for (slot, change) in dst[idx..idx + 4].iter_mut().zip([a, ab, abc, abcd]) {
                        *slot = f64::from_bits(prev_bits ^ (change << prev_trail));
                    }
                    prev_bits ^= abcd << prev_trail;
                    idx += 4;
                } else {
                    break;
                }
            }
            if idx != start {
                continue;
            }
            let total = 2u8.wrapping_add(prev_len);
            let meaningful = if total < 64 && inp.acc_bits() >= total {
                inp.consume_buffered(total);
                (peek << 2) >> (64 - prev_len)
            } else {
                inp.consume(2)?;
                inp.read_bits(prev_len)?
            };
            prev_bits ^= meaningful << prev_trail;
        } else {
            // Case 11: 6-bit lead + 6-bit (meaningful_len - 1) + meaningful bits.
            if inp.acc_bits() < 14 {
                return Err(SeriesError::UnexpectedEof);
            }
            let lead = ((peek >> 56) & 0x3F) as u8;
            let meaningful_len = (((peek >> 50) & 0x3F) as u8) + 1;
            if (lead as u16) + (meaningful_len as u16) > 64 {
                return Err(SeriesError::CorruptedStream(
                    "Binary-XOR window exceeds 64 bits",
                ));
            }
            let trail = 64 - lead - meaningful_len;
            let total = 14u8 + meaningful_len;
            let meaningful = if total < 64 && inp.acc_bits() >= total {
                inp.consume_buffered(total);
                (peek << 14) >> (64 - meaningful_len)
            } else {
                inp.consume(14)?;
                inp.read_bits(meaningful_len)?
            };
            prev_trail = trail;
            prev_len = meaningful_len;
            prev_bits ^= meaningful << trail;
        }
        dst[idx] = f64::from_bits(prev_bits);
        idx += 1;
    }

    inp.check_eof()
}
