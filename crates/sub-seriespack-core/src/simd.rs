//! Explicit SIMD kernels for `sub-seriespack-core` (enabled via the opt-in `simd` feature,
//! with optional `avx512` sub-feature).
//!
//! All `unsafe` intrinsics are confined to this module with `#![deny(unsafe_op_in_unsafe_fn)]`
//! and zero external crate dependencies. Every kernel is 100% IEEE-754 `to_bits()` bit-exact
//! with its scalar counterpart and preserves `SSP1` v1 wire compatibility.
//!
//! Targets supported:
//! - `x86_64`: SSE4.2 hardware CRC-32C (`_mm_crc32_u64`), AVX2 4-wide decimal-to-float /
//!   float-to-int / minmax / arithmetic-progression timestamp fill, and optional AVX-512
//!   (`avx512f + avx512dq + avx512vl`) 8-wide kernels.
//! - `aarch64`: Hardware CRC-32C (`__crc32cd`) and NEON 2-wide `f64` / `i64` kernels.
//! - `wasm32`: Compile-time `simd128` 2-wide `f64x2` / `i64x2` and 4-wide `f32x4` kernels.

#![cfg(feature = "simd")]

use crate::decimal::{POW10_F32, POW10_F64};

/// Exact magic bias `2^52 + 2^51` (`0x4338_0000_0000_0000`) for signed `i64 <-> f64`
/// conversion when `|v| < 2^51`.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MAGIC_BIAS_I64: i64 = 0x4338_0000_0000_0000_u64 as i64;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MAGIC_BIAS_F64: f64 = f64::from_bits(0x4338_0000_0000_0000);

/// Limit `2^51` for exact AVX2 / WASM-simd128 magic-bias `i64 <-> f64` conversion.
pub const MAGIC_BIAS_LIMIT_I64: i64 = 1i64 << 51;

/// Returns `true` if `v` is strictly inside `[-2^51, 2^51 - 1]` (safe for exact magic-bias SIMD).
#[inline(always)]
pub const fn fits_magic_bias_i64(v: i64) -> bool {
    (v.wrapping_add(MAGIC_BIAS_LIMIT_I64) as u64) < (1u64 << 52)
}

/// Hardware-accelerated CRC-32C update returning `Some(new_state)` when supported on the
/// current CPU, or `None` to fall back to pure-Rust slicing-by-8.
#[inline]
pub fn crc32c_update_hw(state: u32, data: &[u8]) -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_sse42() {
            // SAFETY: SSE4.2 availability verified by `has_sse42()`.
            return Some(unsafe { crc32c_x86_sse42(state, data) });
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_aarch64_crc() {
            // SAFETY: AArch64 CRC extension verified by `has_aarch64_crc()`.
            return Some(unsafe { crc32c_aarch64(state, data) });
        }
    }
    let _ = (state, data);
    None
}

/// Converts `ints[..len]` (all satisfying `|v| < 2^51`, `q in -20..=11`) into bit-exact
/// IEEE-754 `f64` values in `dst[..len]` scaled by `10^q`.
///
/// # Panics
/// Panics if `ints.len() != dst.len()` or `q.unsigned_abs() > 22`.
#[inline]
pub fn convert_i64_scaled_f64(ints: &[i64], q: i8, dst: &mut [f64]) {
    assert_eq!(ints.len(), dst.len(), "ints and dst slices must have equal length");
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if ints.len() >= 8 && has_avx512_dq_vl() {
            // SAFETY: `ints.len() == dst.len()` asserted above; AVX-512F/DQ/VL verified.
            unsafe { convert_i64_scaled_f64_avx512(ints, q, dst) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if ints.len() >= 4 && has_avx2() {
            // SAFETY: `ints.len() == dst.len()` asserted above; AVX2 verified.
            unsafe { convert_i64_scaled_f64_avx2(ints, q, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if ints.len() >= 2 && has_neon() {
            // SAFETY: `ints.len() == dst.len()` asserted above; NEON verified.
            unsafe { convert_i64_scaled_f64_neon(ints, q, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if ints.len() >= 2 {
            // SAFETY: `ints.len() == dst.len()` asserted above; compiled with `+simd128`.
            unsafe { convert_i64_scaled_f64_wasm(ints, q, dst) };
            return;
        }
    }
    convert_i64_scaled_f64_scalar(ints, q, dst);
}

/// Converts `ints[..len]` (`|v| < 2^24`, `q in -10..=10`) into bit-exact IEEE-754 `f32` values
/// in `dst[..len]` scaled by `10^q`.
///
/// # Panics
/// Panics if `ints.len() != dst.len()` or `q.unsigned_abs() > 10`.
#[inline]
pub fn convert_i64_scaled_f32(ints: &[i64], q: i8, dst: &mut [f32]) {
    assert_eq!(ints.len(), dst.len(), "ints and dst slices must have equal length");
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if ints.len() >= 4 && (-10..=10).contains(&q) {
            // SAFETY: `ints.len() == dst.len()` asserted above; compiled with `+simd128`.
            unsafe { convert_i64_scaled_f32_wasm(ints, q, dst) };
            return;
        }
    }
    let scale = POW10_F32[q.unsigned_abs() as usize];
    if q < 0 {
        for (&v, out) in ints.iter().zip(dst.iter_mut()) {
            *out = (v as f32) / scale;
        }
    } else if q > 0 {
        for (&v, out) in ints.iter().zip(dst.iter_mut()) {
            *out = (v as f32) * scale;
        }
    } else {
        for (&v, out) in ints.iter().zip(dst.iter_mut()) {
            *out = v as f32;
        }
    }
}

/// Batched `f64 -> exact v_int` scale + round + IEEE-754 `to_bits()` verification at `q`
/// for up to 8 consecutive values (`vals.len() == 8`).
///
/// Returns an 8-bit validity mask where bit `k` is `1` iff `vals[k]` is finite, non-subnormal,
/// not `-0.0`, satisfies `|v_int| < 2^51` (AVX2) / `< 2^52` (AVX-512), and reconstructs
/// bit-for-bit identically via `decimal_to_f64(out_ints[k], q).to_bits() == vals[k].to_bits()`.
#[inline]
pub fn batch_exact_int_at_q_f64_x8(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if has_avx512_dq_vl() {
            // SAFETY: AVX-512F + AVX-512DQ + AVX-512VL verified by `has_avx512_dq_vl()`.
            return unsafe { batch_exact_int_at_q_f64_avx512(vals, q, out_ints) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: AVX2 availability verified by `has_avx2()`.
            return unsafe { batch_exact_int_at_q_f64_avx2(vals, q, out_ints) };
        }
    }
    let mut mask = 0u8;
    for k in 0..8 {
        let v = vals[k];
        let bits = v.to_bits();
        if v.is_finite()
            && !crate::decimal::is_subnormal_f64(v)
            && bits != 0x8000_0000_0000_0000
        {
            if let Some(vi) = crate::decimal::exact_int_at_q_f64(v, bits, q) {
                out_ints[k] = vi;
                mask |= 1u8 << k;
            }
        }
    }
    mask
}

/// NaN-safe `(min, max)` scan over `slice` (returns `(NaN, NaN)` if all entries are `NaN`).
#[inline]
pub fn minmax_f64(slice: &[f64]) -> (f64, f64) {
    if slice.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if slice.len() >= 8 && has_avx2() {
            // SAFETY: AVX2 availability verified by `has_avx2()`.
            return unsafe { minmax_f64_avx2(slice) };
        }
    }
    minmax_f64_scalar(slice)
}

/// `(min, max)` scan over a non-empty `i64` slice.
#[inline]
pub fn minmax_i64(slice: &[i64]) -> (i64, i64) {
    debug_assert!(!slice.is_empty());
    let mut t_min = slice[0];
    let mut t_max = slice[0];
    for &t in &slice[1..] {
        if t < t_min {
            t_min = t;
        }
        if t > t_max {
            t_max = t;
        }
    }
    (t_min, t_max)
}

/// Fills `dst` with the wrapping arithmetic progression `prev_ts + delta, prev_ts + 2*delta, ...`
/// and returns the final written timestamp.
#[inline]
pub fn fill_arithmetic_i64(dst: &mut [i64], mut prev_ts: i64, delta: i64) -> i64 {
    if dst.is_empty() {
        return prev_ts;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if dst.len() >= 8 && has_avx512_dq_vl() {
            // SAFETY: AVX-512F + AVX-512DQ + AVX-512VL verified by `has_avx512_dq_vl()`.
            return unsafe { fill_arithmetic_i64_avx512(dst, prev_ts, delta) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 4 && has_avx2() {
            // SAFETY: AVX2 availability verified by `has_avx2()`.
            return unsafe { fill_arithmetic_i64_avx2(dst, prev_ts, delta) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if dst.len() >= 2 {
            // SAFETY: Compiled with `+simd128`.
            return unsafe { fill_arithmetic_i64_wasm(dst, prev_ts, delta) };
        }
    }
    for slot in dst.iter_mut() {
        prev_ts = prev_ts.wrapping_add(delta);
        *slot = prev_ts;
    }
    prev_ts
}

// ---------------------------------------------------------------------------
// Scalar fallbacks
// ---------------------------------------------------------------------------

#[inline]
fn convert_i64_scaled_f64_scalar(ints: &[i64], q: i8, dst: &mut [f64]) {
    let scale = POW10_F64[q.unsigned_abs() as usize];
    if q < 0 {
        for (&v, out) in ints.iter().zip(dst.iter_mut()) {
            *out = (v as f64) / scale;
        }
    } else if q > 0 {
        for (&v, out) in ints.iter().zip(dst.iter_mut()) {
            *out = (v as f64) * scale;
        }
    } else {
        for (&v, out) in ints.iter().zip(dst.iter_mut()) {
            *out = v as f64;
        }
    }
}

#[inline]
fn minmax_f64_scalar(slice: &[f64]) -> (f64, f64) {
    let mut vmin = f64::NAN;
    let mut vmax = f64::NAN;
    let mut has_valid = false;
    for &v in slice {
        if !v.is_nan() {
            if !has_valid {
                vmin = v;
                vmax = v;
                has_valid = true;
            } else {
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
        }
    }
    (vmin, vmax)
}

// ---------------------------------------------------------------------------
// Runtime / compile-time feature detection
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_sse42() -> bool {
    #[cfg(target_feature = "sse4.2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "sse4.2"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(all(not(target_feature = "sse4.2"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[inline(always)]
fn has_avx512_dq_vl() -> bool {
    #[cfg(all(
        target_feature = "avx512f",
        target_feature = "avx512dq",
        target_feature = "avx512vl"
    ))]
    {
        true
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        )),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(all(
        not(all(
            target_feature = "avx512f",
            target_feature = "avx512dq",
            target_feature = "avx512vl"
        )),
        not(feature = "std")
    ))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn has_aarch64_crc() -> bool {
    #[cfg(target_feature = "crc")]
    {
        true
    }
    #[cfg(all(not(target_feature = "crc"), feature = "std"))]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }
    #[cfg(all(not(target_feature = "crc"), not(feature = "std")))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn has_neon() -> bool {
    #[cfg(target_feature = "neon")]
    {
        true
    }
    #[cfg(all(not(target_feature = "neon"), feature = "std"))]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(all(not(target_feature = "neon"), not(feature = "std")))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// x86_64 SSE4.2 / AVX2 / AVX-512 implementations
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_x86_sse42(state: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u32, _mm_crc32_u64, _mm_crc32_u8};

    let mut crc = state as u64;
    let mut chunks32 = data.chunks_exact(32);
    for c in &mut chunks32 {
        let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
        let w2 = u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
        let w3 = u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
        crc = _mm_crc32_u64(crc, w0);
        crc = _mm_crc32_u64(crc, w1);
        crc = _mm_crc32_u64(crc, w2);
        crc = _mm_crc32_u64(crc, w3);
    }
    let mut chunks8 = chunks32.remainder().chunks_exact(8);
    for c in &mut chunks8 {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        crc = _mm_crc32_u64(crc, w);
    }
    let mut rem = chunks8.remainder();
    let mut crc32 = crc as u32;
    if rem.len() >= 4 {
        let w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
        crc32 = _mm_crc32_u32(crc32, w);
        rem = &rem[4..];
    }
    for &b in rem {
        crc32 = _mm_crc32_u8(crc32, b);
    }
    crc32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_i64_scaled_f64_avx2(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_div_pd, _mm256_loadu_si256, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, __m256i,
    };

    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);
    let scale_f = _mm256_set1_pd(POW10_F64[q.unsigned_abs() as usize]);

    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= min(ints.len(), dst.len())` guarantees valid 4-lane loads/stores.
        unsafe {
            let vi = _mm256_loadu_si256(ints.as_ptr().add(i).cast::<__m256i>());
            let biased = _mm256_add_epi64(vi, magic_i);
            let vf = _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_f);
            let out = if q < 0 {
                _mm256_div_pd(vf, scale_f)
            } else if q > 0 {
                _mm256_mul_pd(vf, scale_f)
            } else {
                vf
            };
            _mm256_storeu_pd(dst.as_mut_ptr().add(i), out);
        }
        i += 4;
    }
    if i < n {
        convert_i64_scaled_f64_scalar(&ints[i..], q, &mut dst[i..]);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn convert_i64_scaled_f64_avx512(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::x86_64::{
        _mm512_cvtepi64_pd, _mm512_div_pd, _mm512_loadu_si512, _mm512_mul_pd, _mm512_set1_pd,
        _mm512_storeu_pd,
    };

    let scale_f = _mm512_set1_pd(POW10_F64[q.unsigned_abs() as usize]);
    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= min(ints.len(), dst.len())` guarantees valid 8-lane loads/stores.
        unsafe {
            let vi = _mm512_loadu_si512(ints.as_ptr().add(i).cast());
            let vf = _mm512_cvtepi64_pd(vi);
            let out = if q < 0 {
                _mm512_div_pd(vf, scale_f)
            } else if q > 0 {
                _mm512_mul_pd(vf, scale_f)
            } else {
                vf
            };
            _mm512_storeu_pd(dst.as_mut_ptr().add(i), out);
        }
        i += 8;
    }
    if i < n {
        convert_i64_scaled_f64_scalar(&ints[i..], q, &mut dst[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn batch_exact_int_at_q_f64_avx2(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_cmpeq_epi64, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64, _mm256_sub_pd,
        __m256i, _CMP_LT_OQ,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    // Strictly < 2^51 guarantees exact magic-bias rounding in AVX2 without overflow.
    let limit = _mm256_set1_pd((1i64 << 51) as f64);
    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);
    let scale_f = _mm256_set1_pd(POW10_F64[q.unsigned_abs() as usize]);

    let mut mask = 0u8;
    for chunk in 0..2usize {
        let off = chunk * 4;
        // SAFETY: `vals` and `out_ints` have length 8; `off` is 0 or 4.
        unsafe {
            let v = _mm256_loadu_pd(vals.as_ptr().add(off));
            let scaled = if q < 0 {
                _mm256_mul_pd(v, scale_f)
            } else if q > 0 {
                _mm256_div_pd(v, scale_f)
            } else {
                v
            };
            let abs_s = _mm256_and_pd(scaled, abs_mask);
            let in_range = _mm256_cmp_pd(abs_s, limit, _CMP_LT_OQ);
            // Round to nearest integer via magic-bias addition (exact for |scaled| < 2^51).
            let biased = _mm256_add_pd(scaled, magic_f);
            let vi = _mm256_sub_epi64(_mm256_castpd_si256(biased), magic_i);
            let vf = _mm256_sub_pd(biased, magic_f);
            let rec = if q < 0 {
                _mm256_div_pd(vf, scale_f)
            } else if q > 0 {
                _mm256_mul_pd(vf, scale_f)
            } else {
                vf
            };
            // Exact 64-bit IEEE-754 equality automatically rejects -0.0, subnormals, NaN, and Inf.
            let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(rec), _mm256_castpd_si256(v));
            let ok = _mm256_and_pd(_mm256_castsi256_pd(eq), in_range);
            _mm256_storeu_si256(out_ints.as_mut_ptr().add(off).cast::<__m256i>(), vi);
            mask |= (_mm256_movemask_pd(ok) as u8) << off;
        }
    }
    mask
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn batch_exact_int_at_q_f64_avx512(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_cmpeq_epi64_mask,
        _mm512_cmp_pd_mask, _mm512_cvtepi64_pd, _mm512_cvtpd_epi64, _mm512_div_pd, _mm512_loadu_pd,
        _mm512_mul_pd, _mm512_set1_epi64, _mm512_set1_pd, _mm512_storeu_si512, _CMP_LT_OQ,
    };

    let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
    let limit = _mm512_set1_pd(4_503_599_627_370_496.0); // 2^52
    let scale_f = _mm512_set1_pd(POW10_F64[q.unsigned_abs() as usize]);

    // SAFETY: `vals` and `out_ints` have exact length 8.
    unsafe {
        let v = _mm512_loadu_pd(vals.as_ptr());
        let scaled = if q < 0 {
            _mm512_mul_pd(v, scale_f)
        } else if q > 0 {
            _mm512_div_pd(v, scale_f)
        } else {
            v
        };
        let abs_s = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(scaled), abs_mask));
        let in_range_mask = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_s, limit);
        let vi = _mm512_cvtpd_epi64(scaled);
        let vf = _mm512_cvtepi64_pd(vi);
        let rec = if q < 0 {
            _mm512_div_pd(vf, scale_f)
        } else if q > 0 {
            _mm512_mul_pd(vf, scale_f)
        } else {
            vf
        };
        let eq_mask = _mm512_cmpeq_epi64_mask(_mm512_castpd_si512(rec), _mm512_castpd_si512(v));
        _mm512_storeu_si512(out_ints.as_mut_ptr().cast(), vi);
        eq_mask & in_range_mask
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn minmax_f64_avx2(slice: &[f64]) -> (f64, f64) {
    use core::arch::x86_64::{
        _mm256_cmp_pd, _mm256_loadu_pd, _mm256_max_pd, _mm256_min_pd, _mm256_movemask_pd,
        _mm256_or_pd, _mm256_set1_pd, _mm256_storeu_pd, _CMP_ORD_Q,
    };

    let mut vmin_v = _mm256_set1_pd(f64::INFINITY);
    let mut vmax_v = _mm256_set1_pd(f64::NEG_INFINITY);
    let mut any_ord = _mm256_set1_pd(0.0);

    let n = slice.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 valid `f64`s at `slice.as_ptr().add(i)`.
        unsafe {
            let v = _mm256_loadu_pd(slice.as_ptr().add(i));
            let ord = _mm256_cmp_pd(v, v, _CMP_ORD_Q);
            any_ord = _mm256_or_pd(any_ord, ord);
            // x86 VMINPD/VMAXPD returns the second operand when the first is NaN.
            vmin_v = _mm256_min_pd(v, vmin_v);
            vmax_v = _mm256_max_pd(v, vmax_v);
        }
        i += 4;
    }

    let mut min_arr = [0.0f64; 4];
    let mut max_arr = [0.0f64; 4];
    // SAFETY: local 4-element arrays.
    unsafe {
        _mm256_storeu_pd(min_arr.as_mut_ptr(), vmin_v);
        _mm256_storeu_pd(max_arr.as_mut_ptr(), vmax_v);
    }

    let mut has_valid = _mm256_movemask_pd(any_ord) != 0;
    let (mut vmin, mut vmax) = if has_valid {
        let mut lo = min_arr[0];
        let mut hi = max_arr[0];
        for k in 1..4 {
            if min_arr[k] < lo {
                lo = min_arr[k];
            }
            if max_arr[k] > hi {
                hi = max_arr[k];
            }
        }
        (lo, hi)
    } else {
        (f64::NAN, f64::NAN)
    };

    for &v in &slice[i..] {
        if !v.is_nan() {
            if !has_valid {
                vmin = v;
                vmax = v;
                has_valid = true;
            } else {
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
        }
    }
    (vmin, vmax)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_arithmetic_i64_avx2(dst: &mut [i64], prev_ts: i64, delta: i64) -> i64 {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_set1_epi64x, _mm256_set_epi64x, _mm256_storeu_si256, __m256i,
    };

    let d1 = delta;
    let d2 = delta.wrapping_mul(2);
    let d3 = delta.wrapping_mul(3);
    let d4 = delta.wrapping_mul(4);
    let mut cur = _mm256_set_epi64x(
        prev_ts.wrapping_add(d4),
        prev_ts.wrapping_add(d3),
        prev_ts.wrapping_add(d2),
        prev_ts.wrapping_add(d1),
    );
    let step = _mm256_set1_epi64x(d4);

    let n = dst.len();
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` guarantees 4 `i64` slots at `dst.as_mut_ptr().add(i)`.
        unsafe {
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast::<__m256i>(), cur);
        }
        cur = _mm256_add_epi64(cur, step);
        i += 4;
    }
    let mut last = prev_ts.wrapping_add(delta.wrapping_mul(i as i64));
    for slot in &mut dst[i..] {
        last = last.wrapping_add(delta);
        *slot = last;
    }
    last
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn fill_arithmetic_i64_avx512(dst: &mut [i64], prev_ts: i64, delta: i64) -> i64 {
    use core::arch::x86_64::{
        _mm512_add_epi64, _mm512_set1_epi64, _mm512_set_epi64, _mm512_storeu_si512,
    };

    let d8 = delta.wrapping_mul(8);
    let mut cur = _mm512_set_epi64(
        prev_ts.wrapping_add(delta.wrapping_mul(8)),
        prev_ts.wrapping_add(delta.wrapping_mul(7)),
        prev_ts.wrapping_add(delta.wrapping_mul(6)),
        prev_ts.wrapping_add(delta.wrapping_mul(5)),
        prev_ts.wrapping_add(delta.wrapping_mul(4)),
        prev_ts.wrapping_add(delta.wrapping_mul(3)),
        prev_ts.wrapping_add(delta.wrapping_mul(2)),
        prev_ts.wrapping_add(delta),
    );
    let step = _mm512_set1_epi64(d8);

    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` guarantees 8 `i64` slots at `dst.as_mut_ptr().add(i)`.
        unsafe {
            _mm512_storeu_si512(dst.as_mut_ptr().add(i).cast(), cur);
        }
        cur = _mm512_add_epi64(cur, step);
        i += 8;
    }
    let mut last = prev_ts.wrapping_add(delta.wrapping_mul(i as i64));
    for slot in &mut dst[i..] {
        last = last.wrapping_add(delta);
        *slot = last;
    }
    last
}

// ---------------------------------------------------------------------------
// AArch64 CRC + NEON implementations
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_aarch64(mut crc: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{__crc32cb, __crc32cd, __crc32cw};

    let mut chunks8 = data.chunks_exact(8);
    for c in &mut chunks8 {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        // SAFETY: AArch64 `crc` target feature is active.
        crc = unsafe { __crc32cd(crc, w) };
    }
    let mut rem = chunks8.remainder();
    if rem.len() >= 4 {
        let w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
        // SAFETY: AArch64 `crc` target feature is active.
        crc = unsafe { __crc32cw(crc, w) };
        rem = &rem[4..];
    }
    for &b in rem {
        // SAFETY: AArch64 `crc` target feature is active.
        crc = unsafe { __crc32cb(crc, b) };
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_i64_scaled_f64_neon(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::aarch64::{
        vcvtq_f64_s64, vdivq_f64, vdupq_n_f64, vld1q_s64, vmulq_f64, vst1q_f64,
    };

    let scale_f = vdupq_n_f64(POW10_F64[q.unsigned_abs() as usize]);
    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n <= min(ints.len(), dst.len())` guarantees valid 2-lane loads/stores.
        unsafe {
            let vi = vld1q_s64(ints.as_ptr().add(i));
            let vf = vcvtq_f64_s64(vi);
            let out = if q < 0 {
                vdivq_f64(vf, scale_f)
            } else if q > 0 {
                vmulq_f64(vf, scale_f)
            } else {
                vf
            };
            vst1q_f64(dst.as_mut_ptr().add(i), out);
        }
        i += 2;
    }
    if i < n {
        convert_i64_scaled_f64_scalar(&ints[i..], q, &mut dst[i..]);
    }
}

// ---------------------------------------------------------------------------
// WASM simd128 implementations (zero `std` required)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn convert_i64_scaled_f64_wasm(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::wasm32::{
        f64x2_div, f64x2_mul, f64x2_splat, f64x2_sub, i64x2_add, i64x2_splat, v128, v128_load,
        v128_store,
    };

    let magic_i = i64x2_splat(MAGIC_BIAS_I64);
    let magic_f = f64x2_splat(MAGIC_BIAS_F64);
    let scale_f = f64x2_splat(POW10_F64[q.unsigned_abs() as usize]);
    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n <= min(ints.len(), dst.len())` guarantees valid 2-lane loads/stores.
        unsafe {
            let vi = v128_load(ints.as_ptr().add(i).cast::<v128>());
            let vf = f64x2_sub(i64x2_add(vi, magic_i), magic_f);
            let out = if q < 0 {
                f64x2_div(vf, scale_f)
            } else if q > 0 {
                f64x2_mul(vf, scale_f)
            } else {
                vf
            };
            v128_store(dst.as_mut_ptr().add(i).cast::<v128>(), out);
        }
        i += 2;
    }
    if i < n {
        convert_i64_scaled_f64_scalar(&ints[i..], q, &mut dst[i..]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn convert_i64_scaled_f32_wasm(ints: &[i64], q: i8, dst: &mut [f32]) {
    use core::arch::wasm32::{
        f32x4_convert_i32x4, f32x4_div, f32x4_mul, f32x4_splat, i32x4, v128, v128_store,
    };

    let scale_f = f32x4_splat(POW10_F32[q.unsigned_abs() as usize]);
    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 4 <= n {
        let vi = i32x4(
            ints[i] as i32,
            ints[i + 1] as i32,
            ints[i + 2] as i32,
            ints[i + 3] as i32,
        );
        let vf = f32x4_convert_i32x4(vi);
        let out = if q < 0 {
            f32x4_div(vf, scale_f)
        } else if q > 0 {
            f32x4_mul(vf, scale_f)
        } else {
            vf
        };
        // SAFETY: `i + 4 <= n` guarantees 4 `f32` elements in `dst`.
        unsafe {
            v128_store(dst.as_mut_ptr().add(i).cast::<v128>(), out);
        }
        i += 4;
    }
    let scale = POW10_F32[q.unsigned_abs() as usize];
    for (&v, slot) in ints[i..].iter().zip(dst[i..].iter_mut()) {
        *slot = if q < 0 {
            (v as f32) / scale
        } else if q > 0 {
            (v as f32) * scale
        } else {
            v as f32
        };
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn fill_arithmetic_i64_wasm(dst: &mut [i64], prev_ts: i64, delta: i64) -> i64 {
    use core::arch::wasm32::{i64x2, i64x2_add, i64x2_splat, v128, v128_store};

    let d2 = delta.wrapping_mul(2);
    let mut cur = i64x2(prev_ts.wrapping_add(delta), prev_ts.wrapping_add(d2));
    let step = i64x2_splat(d2);
    let n = dst.len();
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n` guarantees 2 `i64` elements in `dst`.
        unsafe {
            v128_store(dst.as_mut_ptr().add(i).cast::<v128>(), cur);
        }
        cur = i64x2_add(cur, step);
        i += 2;
    }
    let mut last = prev_ts.wrapping_add(delta.wrapping_mul(i as i64));
    for slot in &mut dst[i..] {
        last = last.wrapping_add(delta);
        *slot = last;
    }
    last
}
