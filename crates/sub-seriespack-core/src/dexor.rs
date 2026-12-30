//! DeXOR (`arxiv:2601.00695`) decimal-space XOR value codecs for `f64` and `f32`.
//!
//! Bit-level case codes per value after the first value:
//! - `0` (1b): Exact IEEE-754 bit repeat (`v.to_bits() == prev_bits`).
//! - `10` (2b): Reuse `(prev_q, prev_delta, prev_alpha)` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `110` (3b): Reuse `prev_q`, 4-bit `delta` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `1110` (4b): 5-bit `(q + 20)`, 4-bit `delta` + `[sign if alpha == 0 && delta > 0]` + `|beta|` (`L_BAR[delta]` bits).
//! - `1111` (4b): Exception Handler (adaptive Exponential Subtraction, guarantees 100% bit-exact lossless round-trip for every IEEE-754 bit pattern including `-0.0`, subnormals, infinities, and payload NaNs).

use crate::bits::{BitReader, BitWriter};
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

/// Stateful `O(1)` DeXOR value encoder/decoder state for `f64` (used by both streaming and block codecs).
#[derive(Debug, Clone, Copy)]
pub struct DeXorValueStateF64 {
    prev_bits: u64,
    prev_alpha_int: i64,
    prev_alpha_scaled: i64,
    prev_q: i8,
    prev_delta: u8,
    alpha_valid: bool,
    ex_el: u8,
    ex_streak: u8,
}

impl DeXorValueStateF64 {
    /// Creates a new uninitialized value state (seeded by [`Self::init_first`]).
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_bits: 0,
            prev_alpha_int: 0,
            prev_alpha_scaled: 0,
            prev_q: 0,
            prev_delta: 0,
            alpha_valid: false,
            ex_el: 1,
            ex_streak: 0,
        }
    }

    /// Seeds the state with the first value of a stream or block (whose raw 64 bits are stored directly).
    #[inline]
    pub fn init_first(&mut self, first_bits: u64) {
        self.prev_bits = first_bits;
        self.prev_alpha_int = 0;
        self.prev_alpha_scaled = 0;
        self.prev_q = 0;
        self.prev_delta = 0;
        self.alpha_valid = false;
        self.ex_el = 1;
        self.ex_streak = 0;
    }

    /// Seeds the encoder state with the first value and pre-populates `prev_q` hint if decimal.
    ///
    /// Note: `prev_q` is NOT assumed by Case `10` (since `alpha_valid = false`), and Case `110`
    /// is only allowed when decoder has the exact same `prev_q` (`0` initially). Therefore
    /// `prev_q` MUST start at `0` on both encoder and decoder.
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

        // Fast path: check if Case 10 fits directly without a shrinking opportunity.
        if self.alpha_valid {
            if let Some(v_int) = reuse_candidate {
                let d = self.prev_delta;
                if let Some(beta) = v_int.checked_sub(self.prev_alpha_scaled) {
                    let sign_ok = if self.prev_alpha_int > 0 {
                        beta >= 0
                    } else if self.prev_alpha_int < 0 {
                        beta <= 0
                    } else {
                        true
                    };
                    if sign_ok && beta.unsigned_abs() < (POW10_I64[d as usize] as u64) {
                        // If delta <= 1, no smaller non-repeat delta exists -> emit Case 10 directly.
                        // `exact_int_at_q_f64` already verified `decimal_to_f64(v_int, prev_q).to_bits() == v_bits`.
                        if d <= 1 {
                            out.write_bits(0b10, 2)?;
                            write_suffix(self.prev_alpha_int, d, beta, out)?;
                            self.prev_bits = v_bits;
                            return Ok(());
                        }
                    }
                }
            }
        }

        // Evaluate reusing prev_q (Case 10 / 110) vs switching to minimal tail q_min (Case 1110).
        let reuse_opt = reuse_candidate.and_then(|v_int| {
            find_min_delta_f64(self.prev_bits, v_int, self.prev_q).map(
                |(delta, alpha_int, alpha_scaled, beta)| {
                    let sign_b = u8::from(alpha_int == 0 && delta > 0);
                    let is_case10 = self.alpha_valid
                        && delta == self.prev_delta
                        && alpha_int == self.prev_alpha_int
                        && alpha_scaled == self.prev_alpha_scaled;
                    let cost = (if is_case10 { 2 } else { 7 }) + sign_b + L_BAR[delta as usize];
                    (cost, is_case10, delta, alpha_int, alpha_scaled, beta)
                },
            )
        });

        // Only search for a different q if prev_q didn't match OR prev_q might be overly fine
        // (e.g. v_int is divisible by 100, or prev_q couldn't represent v).
        let search_new_q = match reuse_candidate {
            None => true,
            Some(v_int) => v_int % 100 == 0,
        };

        let new_q_opt = if search_new_q {
            find_tail_f64(val, v_bits, self.prev_q).and_then(|(q_new, v_int)| {
                if q_new == self.prev_q {
                    return None;
                }
                find_min_delta_f64(self.prev_bits, v_int, q_new).map(
                    |(delta, alpha_int, alpha_scaled, beta)| {
                        let sign_b = u8::from(alpha_int == 0 && delta > 0);
                        let cost = 13 + sign_b + L_BAR[delta as usize];
                        (cost, q_new, delta, alpha_int, alpha_scaled, beta)
                    },
                )
            })
        } else {
            None
        };

        match (reuse_opt, new_q_opt) {
            (Some(r), Some(n)) if r.0 <= n.0 => {
                let (_, is_case10, delta, alpha_int, alpha_scaled, beta) = r;
                if decimal_to_f64(alpha_scaled + beta, self.prev_q).to_bits() == v_bits {
                    if is_case10 {
                        out.write_bits(0b10, 2)?;
                    } else {
                        out.write_bits((0b110u64 << 4) | (delta as u64), 7)?;
                    }
                    write_suffix(alpha_int, delta, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_delta = delta;
                    self.prev_alpha_int = alpha_int;
                    self.prev_alpha_scaled = alpha_scaled;
                    self.alpha_valid = true;
                    return Ok(());
                }
            }
            (Some(r), None) => {
                let (_, is_case10, delta, alpha_int, alpha_scaled, beta) = r;
                if decimal_to_f64(alpha_scaled + beta, self.prev_q).to_bits() == v_bits {
                    if is_case10 {
                        out.write_bits(0b10, 2)?;
                    } else {
                        out.write_bits((0b110u64 << 4) | (delta as u64), 7)?;
                    }
                    write_suffix(alpha_int, delta, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_delta = delta;
                    self.prev_alpha_int = alpha_int;
                    self.prev_alpha_scaled = alpha_scaled;
                    self.alpha_valid = true;
                    return Ok(());
                }
            }
            (_, Some(n)) => {
                let (_, q_new, delta, alpha_int, alpha_scaled, beta) = n;
                if decimal_to_f64(alpha_scaled + beta, q_new).to_bits() == v_bits {
                    let q_enc = (q_new + Q_BIAS) as u64;
                    let header = (0b1110u64 << 9) | (q_enc << 4) | (delta as u64);
                    out.write_bits(header, 13)?;
                    write_suffix(alpha_int, delta, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_q = q_new;
                    self.prev_delta = delta;
                    self.prev_alpha_int = alpha_int;
                    self.prev_alpha_scaled = alpha_scaled;
                    self.alpha_valid = true;
                    return Ok(());
                }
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
        out.write_bits(0b1111, 4)?;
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
            out.write_bits((code << 1) | sign, el + 1)?;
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
            out.write_bits(max_code, el)?;
            out.write_bits(v_bits, 64)?;
            if self.ex_el < EX_MAX_EL_F64 {
                self.ex_el += 1;
            }
            self.ex_streak = 0;
        }

        self.prev_bits = v_bits;
        self.alpha_valid = false;
        Ok(())
    }

    /// Decodes the next `f64` value from `inp`.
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
            let beta = read_suffix(self.prev_alpha_int, self.prev_delta, inp)?;
            let v_int = self
                .prev_alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
            }
            let val = decimal_to_f64(v_int, self.prev_q);
            self.prev_bits = val.to_bits();
            return Ok(val);
        }

        // Case 110: reuse prev_q, new 4-bit delta.
        if !inp.read_bit()? {
            let delta = inp.read_bits(4)? as u8;
            if delta > MAX_DELTA_F64 {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F64 delta"));
            }
            let (alpha_int, alpha_scaled) =
                compute_alpha_pair_f64(self.prev_bits, self.prev_q, delta);
            let beta = read_suffix(alpha_int, delta, inp)?;
            let v_int = alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
            }
            let val = decimal_to_f64(v_int, self.prev_q);
            self.prev_bits = val.to_bits();
            self.prev_delta = delta;
            self.prev_alpha_int = alpha_int;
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
            let (alpha_int, alpha_scaled) = compute_alpha_pair_f64(self.prev_bits, q, delta);
            let beta = read_suffix(alpha_int, delta, inp)?;
            let v_int = alpha_scaled
                .checked_add(beta)
                .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
            }
            let val = decimal_to_f64(v_int, q);
            self.prev_bits = val.to_bits();
            self.prev_q = q;
            self.prev_delta = delta;
            self.prev_alpha_int = alpha_int;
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
        Ok(f64::from_bits(v_bits))
    }
}

impl Default for DeXorValueStateF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Stateful `O(1)` DeXOR value encoder/decoder state for `f32`.
#[derive(Debug, Clone, Copy)]
pub struct DeXorValueStateF32 {
    prev_bits: u32,
    prev_alpha_int: i64,
    prev_alpha_scaled: i64,
    prev_q: i8,
    prev_delta: u8,
    alpha_valid: bool,
    ex_el: u8,
    ex_streak: u8,
}

impl DeXorValueStateF32 {
    /// Creates a new uninitialized `f32` value state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_bits: 0,
            prev_alpha_int: 0,
            prev_alpha_scaled: 0,
            prev_q: 0,
            prev_delta: 0,
            alpha_valid: false,
            ex_el: 1,
            ex_streak: 0,
        }
    }

    /// Seeds the state with the first `f32` value's raw 32 bits.
    #[inline]
    pub fn init_first(&mut self, first_bits: u32) {
        self.prev_bits = first_bits;
        self.prev_alpha_int = 0;
        self.prev_alpha_scaled = 0;
        self.prev_q = 0;
        self.prev_delta = 0;
        self.alpha_valid = false;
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
                    let sign_ok = if self.prev_alpha_int > 0 {
                        beta >= 0
                    } else if self.prev_alpha_int < 0 {
                        beta <= 0
                    } else {
                        true
                    };
                    if sign_ok && beta.unsigned_abs() < (POW10_I64[d as usize] as u64) && d <= 1 {
                        out.write_bits(0b10, 2)?;
                        write_suffix(self.prev_alpha_int, d, beta, out)?;
                        self.prev_bits = v_bits;
                        return Ok(());
                    }
                }
            }
        }

        let reuse_opt = reuse_candidate.and_then(|v_int| {
            find_min_delta_f32(self.prev_bits, v_int, self.prev_q).map(
                |(delta, alpha_int, alpha_scaled, beta)| {
                    let sign_b = u8::from(alpha_int == 0 && delta > 0);
                    let is_case10 = self.alpha_valid
                        && delta == self.prev_delta
                        && alpha_int == self.prev_alpha_int
                        && alpha_scaled == self.prev_alpha_scaled;
                    let cost = (if is_case10 { 2 } else { 7 }) + sign_b + L_BAR[delta as usize];
                    (cost, is_case10, delta, alpha_int, alpha_scaled, beta)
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
                find_min_delta_f32(self.prev_bits, v_int, q_new).map(
                    |(delta, alpha_int, alpha_scaled, beta)| {
                        let sign_b = u8::from(alpha_int == 0 && delta > 0);
                        let cost = 13 + sign_b + L_BAR[delta as usize];
                        (cost, q_new, delta, alpha_int, alpha_scaled, beta)
                    },
                )
            })
        } else {
            None
        };

        match (reuse_opt, new_q_opt) {
            (Some(r), Some(n)) if r.0 <= n.0 => {
                let (_, is_case10, delta, alpha_int, alpha_scaled, beta) = r;
                if decimal_to_f32(alpha_scaled + beta, self.prev_q).to_bits() == v_bits {
                    if is_case10 {
                        out.write_bits(0b10, 2)?;
                    } else {
                        out.write_bits((0b110u64 << 4) | (delta as u64), 7)?;
                    }
                    write_suffix(alpha_int, delta, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_delta = delta;
                    self.prev_alpha_int = alpha_int;
                    self.prev_alpha_scaled = alpha_scaled;
                    self.alpha_valid = true;
                    return Ok(());
                }
            }
            (Some(r), None) => {
                let (_, is_case10, delta, alpha_int, alpha_scaled, beta) = r;
                if decimal_to_f32(alpha_scaled + beta, self.prev_q).to_bits() == v_bits {
                    if is_case10 {
                        out.write_bits(0b10, 2)?;
                    } else {
                        out.write_bits((0b110u64 << 4) | (delta as u64), 7)?;
                    }
                    write_suffix(alpha_int, delta, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_delta = delta;
                    self.prev_alpha_int = alpha_int;
                    self.prev_alpha_scaled = alpha_scaled;
                    self.alpha_valid = true;
                    return Ok(());
                }
            }
            (_, Some(n)) => {
                let (_, q_new, delta, alpha_int, alpha_scaled, beta) = n;
                if decimal_to_f32(alpha_scaled + beta, q_new).to_bits() == v_bits {
                    let q_enc = (q_new + Q_BIAS) as u64;
                    let header = (0b1110u64 << 9) | (q_enc << 4) | (delta as u64);
                    out.write_bits(header, 13)?;
                    write_suffix(alpha_int, delta, beta, out)?;
                    self.prev_bits = v_bits;
                    self.prev_q = q_new;
                    self.prev_delta = delta;
                    self.prev_alpha_int = alpha_int;
                    self.prev_alpha_scaled = alpha_scaled;
                    self.alpha_valid = true;
                    return Ok(());
                }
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
        out.write_bits(0b1111, 4)?;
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
            out.write_bits((code << 1) | sign, el + 1)?;
            out.write_bits(frac, 23)?;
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
            out.write_bits(max_code, el)?;
            out.write_bits(v_bits as u64, 32)?;
            if self.ex_el < EX_MAX_EL_F32 {
                self.ex_el += 1;
            }
            self.ex_streak = 0;
        }

        self.prev_bits = v_bits;
        self.alpha_valid = false;
        Ok(())
    }

    /// Decodes the next `f32` value from `inp`.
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
            let beta = read_suffix(self.prev_alpha_int, self.prev_delta, inp)?;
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
            return Ok(val);
        }

        if !inp.read_bit()? {
            let delta = inp.read_bits(4)? as u8;
            if delta > MAX_DELTA_F32 {
                return Err(SeriesError::CorruptedStream("invalid DeXOR F32 delta"));
            }
            let (alpha_int, alpha_scaled) =
                compute_alpha_pair_f32(self.prev_bits, self.prev_q, delta);
            let beta = read_suffix(alpha_int, delta, inp)?;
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
            self.prev_delta = delta;
            self.prev_alpha_int = alpha_int;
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
            let (alpha_int, alpha_scaled) = compute_alpha_pair_f32(self.prev_bits, q, delta);
            let beta = read_suffix(alpha_int, delta, inp)?;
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
            self.prev_q = q;
            self.prev_delta = delta;
            self.prev_alpha_int = alpha_int;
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
        Ok(f32::from_bits(v_bits))
    }
}

impl Default for DeXorValueStateF32 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn write_suffix<W: BitWriter>(
    alpha_int: i64,
    delta: u8,
    beta: i64,
    out: &mut W,
) -> Result<(), SeriesError> {
    if delta == 0 {
        return Ok(());
    }
    let width = L_BAR[delta as usize];
    let mag = beta.unsigned_abs();
    if alpha_int == 0 {
        let sign_bit = u64::from(beta < 0);
        out.write_bits((sign_bit << width) | mag, width + 1)
    } else {
        out.write_bits(mag, width)
    }
}

#[inline(always)]
fn read_suffix<R: BitReader>(
    alpha_int: i64,
    delta: u8,
    inp: &mut R,
) -> Result<i64, SeriesError> {
    if delta == 0 {
        return Ok(0);
    }
    let width = L_BAR[delta as usize];
    let (neg, mag) = if alpha_int == 0 {
        let raw = inp.read_bits(width + 1)?;
        let neg = (raw >> width) != 0;
        let mag = raw & ((1u64 << width) - 1);
        (neg, mag)
    } else {
        let mag = inp.read_bits(width)?;
        (alpha_int < 0, mag)
    };
    if mag >= (POW10_I64[delta as usize] as u64) {
        return Err(SeriesError::CorruptedStream(
            "DeXOR suffix exceeds 10^delta",
        ));
    }
    Ok(if neg { -(mag as i64) } else { mag as i64 })
}
