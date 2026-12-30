//! DeXOR (`arxiv:2601.00695`) decimal-space XOR value codecs for `f64` and `f32`.
//!
//! Bit-level case codes per value after the first value (`SSP1` v1 wire format):
//! - `0` (1b): Exact IEEE-754 bit repeat (`v.to_bits() == prev_bits`).
//! - `10` (2b): Reuse `(prev_q, prev_delta, prev_alpha)` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `110` (3b): Reuse `prev_q`, 4-bit `delta` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `1110` (4b): 5-bit `(q + 20)`, 4-bit `delta` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `1111` (4b): Exception Handler (adaptive Exponential Subtraction, guarantees 100% bit-exact lossless round-trip for every IEEE-754 bit pattern including `-0.0`, subnormals, infinities, and payload NaNs).

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use crate::bits::SliceBitReader;
use crate::bits::{BitReader, BitWriter};
#[cfg(feature = "alloc")]
use crate::decimal::{POW10_F32, POW10_F64};
use crate::decimal::{
    compute_alpha_pair_f32, compute_alpha_pair_f64, decimal_to_f32, decimal_to_f64,
    exact_int_at_q_f32, exact_int_at_q_f64, find_min_delta_f32, find_min_delta_f64, find_tail_f32,
    find_tail_f64, is_subnormal_f32, is_subnormal_f64, F32_MAX_EXACT_INT, F64_MAX_EXACT_INT, L_BAR,
    MAX_DELTA_F32, MAX_DELTA_F64, POW10_I64, Q_BIAS, Q_MAX, Q_MIN,
};
use crate::error::SeriesError;

const EX_RHO: u8 = 8;
const EX_MAX_EL_F64: u8 = 12;
const EX_MAX_EL_F32: u8 = 9;
const NEG_ZERO_F64_BITS: u64 = 0x8000_0000_0000_0000;
const NEG_ZERO_F32_BITS: u32 = 0x8000_0000;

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
    }

    /// Seeds the encoder state with the first value (`prev_q` starts at `0` matching decoder).
    #[inline]
    pub fn init_first_encoder(&mut self, first_bits: u64) {
        self.init_first(first_bits);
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

        // Try reusing prev_q first (avoids .x0 scale thrashing and enables the Case 10 fast path).
        let reuse_candidate = exact_int_at_q_f64(val, v_bits, self.prev_q);

        // Fast path: emit Case 10 directly when v_int fits (prev_q, prev_delta, prev_alpha)
        // and cannot profitably shrink delta.
        // - For d <= 1: no smaller non-repeat delta exists.
        // - For d == 2: shrink back to d == 1 after decade crossings (21.50 -> 21.51) if
        //   v_int / 10 == prev_v_int / 10; otherwise emit Case 10 immediately.
        // - For d >= 3: only shrink when cand_d <= d - 2 (saves >= 6-7 bits, beating the
        //   +5 bit Case 110 header immediately without d <-> d-1 thrashing on noisy streams).
        if self.alpha_valid {
            if let Some(v_int) = reuse_candidate {
                let d = self.prev_delta;
                if let Some(beta) = v_int.checked_sub(self.prev_alpha_scaled) {
                    let sign_ok = if self.prev_alpha_sign > 0 {
                        beta >= 0
                    } else if self.prev_alpha_sign < 0 {
                        beta <= 0
                    } else {
                        true
                    };
                    if sign_ok && beta.unsigned_abs() < (POW10_I64[d as usize] as u64) {
                        let can_shrink = if d <= 1 {
                            false
                        } else if self.prev_int_valid && (self.prev_v_int ^ v_int) >= 0 {
                            let step = if d == 2 {
                                10i64
                            } else {
                                POW10_I64[(d - 2) as usize]
                            };
                            (v_int / step) == (self.prev_v_int / step)
                        } else {
                            false
                        };
                        if !can_shrink {
                            write_header_and_suffix(0b10, 2, self.prev_alpha_sign, d, beta, out)?;
                            self.prev_bits = v_bits;
                            self.prev_v_int = v_int;
                            self.prev_int_valid = true;
                            return Ok(());
                        }
                    }
                }
            }
        }

        let prev_hint = if self.prev_int_valid {
            Some(self.prev_v_int)
        } else {
            None
        };

        // Evaluate reusing prev_q (Case 10 / 110) vs switching to minimal tail q_min (Case 1110).
        let reuse_opt = reuse_candidate.and_then(|v_int| {
            find_min_delta_f64(self.prev_bits, prev_hint, v_int, self.prev_q).map(
                |(delta, alpha_sign, alpha_scaled, beta)| {
                    let sign_b = u8::from(alpha_sign == 0 && delta > 0);
                    let is_case10 = self.alpha_valid
                        && delta == self.prev_delta
                        && alpha_sign == self.prev_alpha_sign
                        && alpha_scaled == self.prev_alpha_scaled;
                    let cost = (if is_case10 { 2 } else { 7 }) + sign_b + L_BAR[delta as usize];
                    (cost, is_case10, delta, alpha_sign, alpha_scaled, beta, v_int)
                },
            )
        });

        // Only search for a different q if prev_q didn't match OR prev_q might be overly fine.
        let search_new_q = match reuse_candidate {
            None => true,
            Some(v_int) => v_int % 100 == 0,
        };

        let new_q_opt = if search_new_q {
            find_tail_f64(val, v_bits, self.prev_q).and_then(|(q_new, v_int)| {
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
        } else {
            None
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
            // Fuse 4-bit tag + el-bit code + 1-bit sign (total 6..=17 bits) + 52-bit frac.
            let prefix = (0b1111u64 << (el + 1)) | (code << 1) | sign;
            out.write_bits(prefix, el + 5)?;
            out.write_bits(frac, 52)?;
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

    /// High-throughput zero-copy block decoder for `f64` channels using 56-bit peek/dispatch
    /// and batched `[i64; 16]` SIMD-auto-vectorizable `v_int -> f64` conversion.
    #[cfg(feature = "alloc")]
    pub(crate) fn decode_block_into(
        first_bits: u64,
        n: usize,
        inp: &mut SliceBitReader<'_>,
        out: &mut Vec<f64>,
    ) -> Result<(), SeriesError> {
        out.push(f64::from_bits(first_bits));
        if n <= 1 {
            return Ok(());
        }

        let mut prev_bits = first_bits;
        let mut prev_v_int = 0i64;
        let mut prev_alpha_sign = 0i8;
        let mut prev_alpha_scaled = 0i64;
        let mut prev_q = 0i8;
        let mut prev_delta = 0u8;
        let mut alpha_valid = false;
        let mut ex_el = 1u8;
        let mut ex_streak = 0u8;

        let mut batch_ints = [0i64; 16];
        let mut batch_len = 0usize;

        for _ in 1..n {
            let peek = inp.peek_u64(53);
            let ones = (!peek).leading_zeros();

            if ones == 0 {
                // Case 0: exact repeat (1 bit).
                inp.consume(1)?;
                if alpha_valid {
                    batch_ints[batch_len] = prev_v_int;
                    batch_len += 1;
                    if batch_len == 16 {
                        flush_batch_f64(&batch_ints, 16, prev_q, out);
                        batch_len = 0;
                    }
                } else {
                    out.push(f64::from_bits(prev_bits));
                }
                continue;
            }

            if ones == 1 {
                // Case 10: reuse (prev_q, prev_delta, prev_alpha) — decoded in 1 peek + integer add.
                if !alpha_valid {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR case 10 without valid cached prefix",
                    ));
                }
                let beta = if prev_delta == 0 {
                    inp.consume(2)?;
                    0i64
                } else {
                    let width = L_BAR[prev_delta as usize];
                    let limit = POW10_I64[prev_delta as usize] as u64;
                    if prev_alpha_sign == 0 {
                        inp.consume(width + 3)?;
                        let neg = ((peek >> 61) & 1) != 0;
                        let mag = (peek << 3) >> (64 - width);
                        if mag >= limit {
                            return Err(SeriesError::CorruptedStream(
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg { -(mag as i64) } else { mag as i64 }
                    } else {
                        inp.consume(width + 2)?;
                        let mag = (peek << 2) >> (64 - width);
                        if mag >= limit {
                            return Err(SeriesError::CorruptedStream(
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if prev_alpha_sign < 0 {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    }
                };
                let v_int = prev_alpha_scaled
                    .checked_add(beta)
                    .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
                if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                    return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
                }
                prev_v_int = v_int;
                batch_ints[batch_len] = v_int;
                batch_len += 1;
                if batch_len == 16 {
                    flush_batch_f64(&batch_ints, 16, prev_q, out);
                    batch_len = 0;
                }
                continue;
            }

            // Transitioning out of batched Case 0/10 run: flush pending ints and materialize prev_bits.
            if batch_len > 0 {
                flush_batch_f64(&batch_ints, batch_len, prev_q, out);
                batch_len = 0;
            }
            if alpha_valid {
                prev_bits = out.last().copied().unwrap_or(0.0).to_bits();
            }

            if ones == 2 {
                // Case 110: reuse prev_q, new 4-bit delta.
                inp.consume(7)?;
                let delta = ((peek >> 57) & 0xF) as u8;
                if delta > MAX_DELTA_F64 {
                    return Err(SeriesError::CorruptedStream("invalid DeXOR F64 delta"));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(prev_bits, prev_q, delta);
                let beta = read_suffix_fast(alpha_sign, delta, inp)?;
                let v_int = alpha_scaled
                    .checked_add(beta)
                    .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
                if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                    return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
                }
                prev_v_int = v_int;
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                batch_ints[0] = v_int;
                batch_len = 1;
            } else if ones == 3 {
                // Case 1110: new 5-bit q + 4-bit delta.
                inp.consume(13)?;
                let q_enc = ((peek >> 55) & 0x1F) as i8;
                let q = q_enc - Q_BIAS;
                if !(Q_MIN..=Q_MAX).contains(&q) {
                    return Err(SeriesError::CorruptedStream("invalid DeXOR tail q"));
                }
                let delta = ((peek >> 51) & 0xF) as u8;
                if delta > MAX_DELTA_F64 {
                    return Err(SeriesError::CorruptedStream("invalid DeXOR F64 delta"));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(prev_bits, q, delta);
                let beta = read_suffix_fast(alpha_sign, delta, inp)?;
                let v_int = alpha_scaled
                    .checked_add(beta)
                    .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
                if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                    return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
                }
                prev_q = q;
                prev_v_int = v_int;
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                batch_ints[0] = v_int;
                batch_len = 1;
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
                        return Err(SeriesError::CorruptedStream(
                            "DeXOR exception exponent out of range",
                        ));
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
                prev_bits = v_bits;
                alpha_valid = false;
                out.push(f64::from_bits(v_bits));
            }
        }

        if batch_len > 0 {
            flush_batch_f64(&batch_ints, batch_len, prev_q, out);
        }

        Ok(())
    }
}

impl Default for DeXorValueStateF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Converts a batch of up to 16 `i64` decimal mantissas at fixed tail coordinate `q` into
/// bit-exact IEEE-754 `f64` values, enabling LLVM AVX2 `vdivpd`/`vmulpd` auto-vectorization.
#[cfg(feature = "alloc")]
#[inline(always)]
fn flush_batch_f64(ints: &[i64; 16], len: usize, q: i8, out: &mut Vec<f64>) {
    if len == 16 {
        let mut floats = [0.0f64; 16];
        if q < 0 {
            let scale = POW10_F64[(-q) as usize];
            for i in 0..16 {
                floats[i] = (ints[i] as f64) / scale;
            }
        } else if q > 0 {
            let scale = POW10_F64[q as usize];
            for i in 0..16 {
                floats[i] = (ints[i] as f64) * scale;
            }
        } else {
            for i in 0..16 {
                floats[i] = ints[i] as f64;
            }
        }
        out.extend_from_slice(&floats);
    } else if q < 0 {
        let scale = POW10_F64[(-q) as usize];
        for &v in &ints[..len] {
            out.push((v as f64) / scale);
        }
    } else if q > 0 {
        let scale = POW10_F64[q as usize];
        for &v in &ints[..len] {
            out.push((v as f64) * scale);
        }
    } else {
        for &v in &ints[..len] {
            out.push(v as f64);
        }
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

        let reuse_candidate = exact_int_at_q_f32(val, v_bits, self.prev_q);

        if self.alpha_valid {
            if let Some(v_int) = reuse_candidate {
                let d = self.prev_delta;
                if let Some(beta) = v_int.checked_sub(self.prev_alpha_scaled) {
                    let sign_ok = if self.prev_alpha_sign > 0 {
                        beta >= 0
                    } else if self.prev_alpha_sign < 0 {
                        beta <= 0
                    } else {
                        true
                    };
                    if sign_ok && beta.unsigned_abs() < (POW10_I64[d as usize] as u64) {
                        let can_shrink = if d <= 1 {
                            false
                        } else if self.prev_int_valid && (self.prev_v_int ^ v_int) >= 0 {
                            let step = if d == 2 {
                                10i64
                            } else {
                                POW10_I64[(d - 2) as usize]
                            };
                            (v_int / step) == (self.prev_v_int / step)
                        } else {
                            false
                        };
                        if !can_shrink {
                            write_header_and_suffix(0b10, 2, self.prev_alpha_sign, d, beta, out)?;
                            self.prev_bits = v_bits;
                            self.prev_v_int = v_int;
                            self.prev_int_valid = true;
                            return Ok(());
                        }
                    }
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
                    (cost, is_case10, delta, alpha_sign, alpha_scaled, beta, v_int)
                },
            )
        });

        let search_new_q = match reuse_candidate {
            None => true,
            Some(v_int) => v_int % 100 == 0,
        };

        let new_q_opt = if search_new_q {
            find_tail_f32(val, v_bits, self.prev_q).and_then(|(q_new, v_int)| {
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
        } else {
            None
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
            // Fuse 4-bit tag + el-bit code + 1-bit sign + 23-bit frac (total 29..=37 bits <= 64).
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
            // Fuse 4-bit tag + el-bit max_code + 32-bit raw (total 37..=45 bits <= 64).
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

    /// High-throughput zero-copy block decoder for `f32` channels using 56-bit peek/dispatch
    /// and batched `[i64; 16]` SIMD-auto-vectorizable conversion.
    #[cfg(feature = "alloc")]
    pub(crate) fn decode_block_into(
        first_bits: u32,
        n: usize,
        inp: &mut SliceBitReader<'_>,
        out: &mut Vec<f32>,
    ) -> Result<(), SeriesError> {
        out.push(f32::from_bits(first_bits));
        if n <= 1 {
            return Ok(());
        }

        let mut prev_bits = first_bits;
        let mut prev_v_int = 0i64;
        let mut prev_alpha_sign = 0i8;
        let mut prev_alpha_scaled = 0i64;
        let mut prev_q = 0i8;
        let mut prev_delta = 0u8;
        let mut alpha_valid = false;
        let mut ex_el = 1u8;
        let mut ex_streak = 0u8;

        let mut batch_ints = [0i64; 16];
        let mut batch_len = 0usize;

        for _ in 1..n {
            let peek = inp.peek_u64(32);
            let ones = (!peek).leading_zeros();

            if ones == 0 {
                inp.consume(1)?;
                if alpha_valid {
                    batch_ints[batch_len] = prev_v_int;
                    batch_len += 1;
                    if batch_len == 16 {
                        flush_batch_f32(&batch_ints, 16, prev_q, out);
                        batch_len = 0;
                    }
                } else {
                    out.push(f32::from_bits(prev_bits));
                }
                continue;
            }

            if ones == 1 {
                if !alpha_valid {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR F32 case 10 without valid cached prefix",
                    ));
                }
                let beta = if prev_delta == 0 {
                    inp.consume(2)?;
                    0i64
                } else {
                    let width = L_BAR[prev_delta as usize];
                    let limit = POW10_I64[prev_delta as usize] as u64;
                    if prev_alpha_sign == 0 {
                        inp.consume(width + 3)?;
                        let neg = ((peek >> 61) & 1) != 0;
                        let mag = (peek << 3) >> (64 - width);
                        if mag >= limit {
                            return Err(SeriesError::CorruptedStream(
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg { -(mag as i64) } else { mag as i64 }
                    } else {
                        inp.consume(width + 2)?;
                        let mag = (peek << 2) >> (64 - width);
                        if mag >= limit {
                            return Err(SeriesError::CorruptedStream(
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if prev_alpha_sign < 0 {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    }
                };
                let v_int = prev_alpha_scaled
                    .checked_add(beta)
                    .ok_or(SeriesError::CorruptedStream("DeXOR F32 mantissa overflow"))?;
                if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR F32 mantissa out of range",
                    ));
                }
                prev_v_int = v_int;
                batch_ints[batch_len] = v_int;
                batch_len += 1;
                if batch_len == 16 {
                    flush_batch_f32(&batch_ints, 16, prev_q, out);
                    batch_len = 0;
                }
                continue;
            }

            if batch_len > 0 {
                flush_batch_f32(&batch_ints, batch_len, prev_q, out);
                batch_len = 0;
            }
            if alpha_valid {
                prev_bits = out.last().copied().unwrap_or(0.0).to_bits();
            }

            if ones == 2 {
                inp.consume(7)?;
                let delta = ((peek >> 57) & 0xF) as u8;
                if delta > MAX_DELTA_F32 {
                    return Err(SeriesError::CorruptedStream("invalid DeXOR F32 delta"));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f32(prev_bits, prev_q, delta);
                let beta = read_suffix_fast(alpha_sign, delta, inp)?;
                let v_int = alpha_scaled
                    .checked_add(beta)
                    .ok_or(SeriesError::CorruptedStream("DeXOR F32 mantissa overflow"))?;
                if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR F32 mantissa out of range",
                    ));
                }
                prev_v_int = v_int;
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                batch_ints[0] = v_int;
                batch_len = 1;
            } else if ones == 3 {
                inp.consume(13)?;
                let q_enc = ((peek >> 55) & 0x1F) as i8;
                let q = q_enc - Q_BIAS;
                if !(Q_MIN..=Q_MAX).contains(&q) {
                    return Err(SeriesError::CorruptedStream("invalid DeXOR F32 tail q"));
                }
                let delta = ((peek >> 51) & 0xF) as u8;
                if delta > MAX_DELTA_F32 {
                    return Err(SeriesError::CorruptedStream("invalid DeXOR F32 delta"));
                }
                let (alpha_sign, alpha_scaled) = compute_alpha_pair_f32(prev_bits, q, delta);
                let beta = read_suffix_fast(alpha_sign, delta, inp)?;
                let v_int = alpha_scaled
                    .checked_add(beta)
                    .ok_or(SeriesError::CorruptedStream("DeXOR F32 mantissa overflow"))?;
                if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR F32 mantissa out of range",
                    ));
                }
                prev_q = q;
                prev_v_int = v_int;
                prev_delta = delta;
                prev_alpha_sign = alpha_sign;
                prev_alpha_scaled = alpha_scaled;
                alpha_valid = true;
                batch_ints[0] = v_int;
                batch_len = 1;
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
                        return Err(SeriesError::CorruptedStream(
                            "DeXOR F32 exception exponent out of range",
                        ));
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
                prev_bits = v_bits;
                alpha_valid = false;
                out.push(f32::from_bits(v_bits));
            }
        }

        if batch_len > 0 {
            flush_batch_f32(&batch_ints, batch_len, prev_q, out);
        }

        Ok(())
    }
}

impl Default for DeXorValueStateF32 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
#[inline(always)]
fn flush_batch_f32(ints: &[i64; 16], len: usize, q: i8, out: &mut Vec<f32>) {
    if len == 16 && (-10..=10).contains(&q) {
        let mut floats = [0.0f32; 16];
        if q < 0 {
            let scale = POW10_F32[(-q) as usize];
            for i in 0..16 {
                floats[i] = (ints[i] as f32) / scale;
            }
        } else if q > 0 {
            let scale = POW10_F32[q as usize];
            for i in 0..16 {
                floats[i] = (ints[i] as f32) * scale;
            }
        } else {
            for i in 0..16 {
                floats[i] = ints[i] as f32;
            }
        }
        out.extend_from_slice(&floats);
    } else {
        for &v in &ints[..len] {
            out.push(decimal_to_f32(v, q));
        }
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
        out.write_bits((header << shift) | (sign_bit << width) | mag, header_bits + shift)
    } else {
        out.write_bits((header << width) | mag, header_bits + width)
    }
}

#[inline(always)]
fn read_suffix<R: BitReader>(
    alpha_sign: i8,
    delta: u8,
    inp: &mut R,
) -> Result<i64, SeriesError> {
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
fn read_suffix_fast(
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
