//! Explicit SIMD kernels for `sub-seriespack-core` (enabled via the opt-in `simd` feature,
//! with optional `avx512` sub-feature).
//!
//! All `unsafe` intrinsics are confined to this module with `#![deny(unsafe_op_in_unsafe_fn)]`
//! and zero external crate dependencies. Every kernel is 100% IEEE-754 `to_bits()` bit-exact
//! with its scalar counterpart and preserves `SSP1` v1 wire compatibility.
//!
//! Architecture design:
//! - Bare-metal x86_64-unknown-none uses the scalar paths. Its soft-float ABI
//!   prohibits compiling even unreachable SSE/AVX target-feature functions.
//! - Whole-block `#[target_feature(enable = "avx2")]` wrappers hoist runtime feature detection
//!   to ONE check per 1,024-sample block, eliminating inner-loop cross-feature ABI spills and
//!   `vzeroupper` penalties while keeping 256-bit YMM execution free of Skylake-SP ZMM
//!   frequency downclocking unless `--features avx512` is explicitly opted into.
//! - Hardware CRC-32C uses x86_64 SSE4.2 (`_mm_crc32_u64`) and AArch64 (`__crc32cd`).
//! - AArch64 NEON and compile-time WASM `simd128` (`-C target-feature=+simd128`, zero `std`)
//!   accelerate 2-wide `f64` and 4-wide `f32` decimal-to-float conversions.

#![cfg(feature = "simd")]

#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
use crate::bits::{BitReader, SliceBitReader, VecBitWriter};
#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
use crate::decimal::{
    compute_alpha_pair_f64, F64_MAX_EXACT_INT, L_BAR, MAX_DELTA_F64, POW10_I64, Q_BIAS, Q_MAX,
    Q_MIN,
};
use crate::decimal::{POW10_F32, POW10_F64};
#[cfg(any(
    all(target_arch = "x86_64", not(target_os = "none")),
    target_arch = "aarch64"
))]
use crate::decimal::{RECIP10_HI_F64, RECIP10_LO_F64};
#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
use crate::dexor::{
    cold_corrupted, cold_corrupted_or_eof, cold_corrupted_or_eof_after, cold_eof, read_suffix_fast,
    DeXorValueStateF64, EX_BYPASS_THRESHOLD, EX_MAX_EL_F64, EX_RHO,
};
#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
use crate::error::SeriesError;

// Keep each dispatch predicate identical across runtime and static builds.
#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
macro_rules! x86_has {
    ($($feature:tt),+) => {{
        #[cfg(feature="std")]
        { $(std::arch::is_x86_feature_detected!($feature))&&+ }
        #[cfg(not(feature="std"))]
        { cfg!(all($(target_feature=$feature),+)) }
    }};
}

/// Return nearest and truncated integers after one shared range check.
/// The encoder needs only the first result and inlining removes the other
/// conversion. Prefix reconstruction uses both.
#[inline(always)]
pub(crate) fn scaled_integers(x: f64) -> Option<(i64, i64)> {
    if x.abs() < crate::decimal::MAX_SCALED_INT_F64 {
        let rounded = x + 0.5_f64.copysign(x);
        // SAFETY: the ordered comparison excludes NaN and infinity and
        // bounds both operands by 2^52, strictly inside the i64 range.
        Some(unsafe {
            (
                rounded.to_int_unchecked::<i64>(),
                x.to_int_unchecked::<i64>(),
            )
        })
    } else {
        None
    }
}

/// Exact magic bias `2^52 + 2^51` (`0x4338_0000_0000_0000`) for signed `i64 <-> f64`
/// conversion when `|v| < 2^51`.
#[cfg(any(
    all(target_arch = "x86_64", not(target_os = "none")),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MAGIC_BIAS_I64: i64 = 0x4338_0000_0000_0000_u64 as i64;
#[cfg(any(
    all(target_arch = "x86_64", not(target_os = "none")),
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

/// Divides an exact integer `f64` (`|v| < 2^52`) by `10^k` (`k in 0..=20`) using
/// hardware FMA double-double multiplication (`fma(v, RECIP10_HI[k], v * RECIP10_LO[k])`)
/// when supported, falling back to `v / POW10_F64[k]`.
///
/// 100% IEEE-754 `to_bits()` bit-exact with `v / POW10_F64[k]` for all `k in 0..=20` and
/// every exact integer `|v| < 2^53`.
#[inline]
pub fn fma_div_pow10_f64(v: f64, k: usize) -> f64 {
    if k == 0 || v == 0.0 {
        return v;
    }
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if k <= 20 && has_avx2_fma() {
            // SAFETY: AVX2 + FMA availability verified by `has_avx2_fma()`.
            return unsafe { div_pow10_sd_fma(v, RECIP10_HI_F64[k], RECIP10_LO_F64[k]) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if k <= 20 && has_neon() {
            // SAFETY: NEON availability verified by `has_neon()`.
            return unsafe { div_pow10_neon_f64(v, RECIP10_HI_F64[k], RECIP10_LO_F64[k]) };
        }
    }
    v / POW10_F64[k]
}

/// Hardware-accelerated CRC-32C update returning `Some(new_state)` when supported on the
/// current CPU, or `None` to fall back to pure-Rust slicing-by-8.
///
/// Uses optional AVX-512 VPCLMULQDQ folding for buffers `>= 2048 B`,
/// 3-way pipelined SSE4.2 + `pclmulqdq` on x86_64 for buffers `>= 384 B`,
/// single-lane SSE4.2 for smaller buffers, and AArch64 `__crc32cd` on ARM64.
#[inline]
pub fn crc32c_update_hw(state: u32, data: &[u8]) -> Option<u32> {
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        #[cfg(feature = "avx512")]
        if data.len() >= 2048 && has_sse42() && has_avx2() && has_vpclmul512() {
            // SAFETY: checked SSE4.2, AVX2, AVX-512F and VPCLMULQDQ, length >= 272.
            return Some(unsafe { crc32c_vpclmul(state, data) });
        }
        if data.len() >= 384 && has_sse42_pclmulqdq() {
            // SAFETY: SSE4.2 and PCLMULQDQ verified by `has_sse42_pclmulqdq()`.
            return Some(unsafe { crc32c_x86_sse42_pclmul(state, data) });
        }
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

/// Whole-block AVX2(+FMA)-hoisted `f64` DeXOR decoder (ONE runtime check per block, zero
/// inner-loop cross-feature calls or `vzeroupper` spills). Returns `None` if AVX2 is unavailable.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn try_decode_f64_block_simd(
    first_bits: u64,
    inp: &mut crate::bits::SliceBitReader<'_>,
    dst: &mut [f64],
) -> Option<Result<(), crate::error::SeriesError>> {
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if dst.len() >= 8 {
            if has_avx2_fma() {
                // SAFETY: AVX2 + FMA availability verified by `has_avx2_fma()`.
                return Some(unsafe { decode_f64_block_avx2_fma(first_bits, inp, dst) });
            }
            if has_avx2() {
                // SAFETY: AVX2 availability verified by `has_avx2()`.
                return Some(unsafe { decode_f64_block_avx2(first_bits, inp, dst) });
            }
        }
    }
    let _ = (first_bits, inp, dst);
    None
}

/// Whole-block AVX2(+FMA)-hoisted `f64` DeXOR encoder (ONE runtime check per block, inlined
/// 4-wide repeat burst + 4-wide AVX2 decimal scale/round/verify directly from `&[f64]`).
/// Returns `None` if AVX2 is unavailable.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn try_encode_f64_block_simd(
    state: &mut crate::dexor::DeXorValueStateF64,
    slice: &[f64],
    out: &mut crate::bits::VecBitWriter,
) -> Option<Result<(), crate::error::SeriesError>> {
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if slice.len() >= 8 {
            if has_avx2_fma() {
                // SAFETY: AVX2 + FMA availability verified by `has_avx2_fma()`.
                return Some(unsafe { encode_f64_block_avx2_fma(state, slice, out) });
            }
            if has_avx2() {
                // SAFETY: AVX2 availability verified by `has_avx2()`.
                return Some(unsafe { encode_f64_block_avx2(state, slice, out) });
            }
        }
    }
    let _ = (state, slice, out);
    None
}

/// Converts `ints[..len]` (all satisfying `|v| < 2^51`, `q in -20..=11`) into bit-exact
/// IEEE-754 `f64` values in `dst[..len]` scaled by `10^q`.
///
/// # Panics
/// Panics if `ints.len() != dst.len()` or `q.unsigned_abs() > 22`.
#[inline]
pub fn convert_i64_scaled_f64(ints: &[i64], q: i8, dst: &mut [f64]) {
    assert_eq!(
        ints.len(),
        dst.len(),
        "ints and dst slices must have equal length"
    );
    #[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
    {
        if ints.len() >= 8 && has_avx512_dq_vl() {
            // SAFETY: `ints.len() == dst.len()` asserted above; AVX-512F/DQ/VL verified.
            unsafe { convert_i64_scaled_f64_avx512(ints, q, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if ints.len() >= 4 && q.unsigned_abs() <= 20 && has_avx2_fma() {
            // SAFETY: `ints.len() == dst.len()` asserted above; AVX2 + FMA verified.
            unsafe { convert_i64_scaled_f64_avx2_fma(ints, q, dst) };
            return;
        }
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
    assert_eq!(
        ints.len(),
        dst.len(),
        "ints and dst slices must have equal length"
    );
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
/// for 8 consecutive values (`vals.len() == 8`).
///
/// Returns an 8-bit validity mask where bit `k` is `1` iff `vals[k]` is finite, non-subnormal,
/// not `-0.0`, satisfies `|v_int| < 2^51` (AVX2) / `< 2^52` (AVX-512), and reconstructs
/// bit-for-bit identically via `decimal_to_f64(out_ints[k], q).to_bits() == vals[k].to_bits()`.
#[inline]
pub fn batch_exact_int_at_q_f64_x8(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    #[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
    {
        if has_avx512_dq_vl() {
            // SAFETY: AVX-512F + AVX-512DQ + AVX-512VL verified by `has_avx512_dq_vl()`.
            return unsafe { batch_exact_int_at_q_f64_avx512(vals, q, out_ints) };
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if q.unsigned_abs() <= 20 && has_avx2_fma() {
            // SAFETY: AVX2 + FMA availability verified by `has_avx2_fma()`.
            return unsafe { batch_exact_int_at_q_f64_avx2_fma(vals, q, out_ints) };
        }
        if has_avx2() {
            // SAFETY: AVX2 availability verified by `has_avx2()`.
            return unsafe { batch_exact_int_at_q_f64_avx2(vals, q, out_ints) };
        }
    }
    let mut mask = 0u8;
    for k in 0..8 {
        let v = vals[k];
        let bits = v.to_bits();
        if v.is_finite() && !crate::decimal::is_subnormal_f64(v) && bits != 0x8000_0000_0000_0000 {
            if let Some(vi) = crate::decimal::exact_int_at_q_f64(v, bits, q) {
                out_ints[k] = vi;
                mask |= 1u8 << k;
            }
        }
    }
    mask
}

// Keep lane order out of the signed-zero tie break. These paths replace
// scalar scans, which select the first zero when an extremum is zero.
#[cfg(any(
    all(target_arch = "x86_64", not(target_os = "none")),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
fn finish_extrema(slice: &[f64], min: [f64; 2], max: [f64; 2]) -> (f64, f64) {
    let mut lo = min[0].min(min[1]);
    let mut hi = max[0].max(max[1]);
    if slice.len() % 2 == 1 {
        let v = slice[slice.len() - 1];
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo > hi {
        return (f64::NAN, f64::NAN);
    }
    if lo == 0. || hi == 0. {
        if let Some(&zero) = slice.iter().find(|&&v| v == 0.) {
            if lo == 0. {
                lo = zero;
            }
            if hi == 0. {
                hi = zero;
            }
        }
    }
    (lo, hi)
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "sse2")]
unsafe fn minmax_sse2(slice: &[f64]) -> (f64, f64) {
    use core::arch::x86_64::*;
    let mut lo = _mm_set1_pd(f64::INFINITY);
    let mut hi = _mm_set1_pd(f64::NEG_INFINITY);
    for pair in slice.chunks_exact(2) {
        // SAFETY: exactly two doubles. MINPD/MAXPD retain the second
        // operand on unordered comparisons.
        let v = unsafe { _mm_loadu_pd(pair.as_ptr()) };
        lo = _mm_min_pd(v, lo);
        hi = _mm_max_pd(v, hi);
    }
    let unpack = |v| [_mm_cvtsd_f64(v), _mm_cvtsd_f64(_mm_unpackhi_pd(v, v))];
    finish_extrema(slice, unpack(lo), unpack(hi))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn minmax_neon(slice: &[f64]) -> (f64, f64) {
    use core::arch::aarch64::*;
    let mut lo = vdupq_n_f64(f64::INFINITY);
    let mut hi = vdupq_n_f64(f64::NEG_INFINITY);
    for pair in slice.chunks_exact(2) {
        // SAFETY: exactly two doubles. Ordered compares also ignore signaling NaNs.
        let v = unsafe { vld1q_f64(pair.as_ptr()) };
        lo = vbslq_f64(vcltq_f64(v, lo), v, lo);
        hi = vbslq_f64(vcgtq_f64(v, hi), v, hi);
    }
    finish_extrema(
        slice,
        [vgetq_lane_f64::<0>(lo), vgetq_lane_f64::<1>(lo)],
        [vgetq_lane_f64::<0>(hi), vgetq_lane_f64::<1>(hi)],
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn minmax_wasm(slice: &[f64]) -> (f64, f64) {
    use core::arch::wasm32::*;
    let mut lo = f64x2_splat(f64::INFINITY);
    let mut hi = f64x2_splat(f64::NEG_INFINITY);
    for pair in slice.chunks_exact(2) {
        // SAFETY: exactly 16 bytes. Pseudo-min/max keep the first
        // operand on unordered comparisons.
        let v = unsafe { v128_load(pair.as_ptr().cast()) };
        lo = f64x2_pmin(lo, v);
        hi = f64x2_pmax(hi, v);
    }
    finish_extrema(
        slice,
        [f64x2_extract_lane::<0>(lo), f64x2_extract_lane::<1>(lo)],
        [f64x2_extract_lane::<0>(hi), f64x2_extract_lane::<1>(hi)],
    )
}

/// NaN-safe `(min, max)` scan over `slice` (returns `(NaN, NaN)` if all entries are `NaN`).
#[inline]
pub fn minmax_f64(slice: &[f64]) -> (f64, f64) {
    if slice.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if slice.len() >= 8 && has_avx2() {
            // SAFETY: AVX2 availability verified by `has_avx2()`.
            return unsafe { minmax_f64_avx2(slice) };
        }
    }
    if slice.len() >= 8 {
        #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
        if x86_has!("sse2") {
            // SAFETY: SSE2 checked, kernel uses complete pairs only.
            return unsafe { minmax_sse2(slice) };
        }
        #[cfg(target_arch = "aarch64")]
        if has_neon() {
            // SAFETY: NEON checked, kernel uses complete pairs only.
            return unsafe { minmax_neon(slice) };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: simd128 checked at compile time. Only complete pairs are loaded.
        return unsafe { minmax_wasm(slice) };
    }
    minmax_f64_scalar(slice)
}

/// `(min, max)` scan over a non-empty `i64` slice.
#[inline]
pub fn minmax_i64(slice: &[i64]) -> (i64, i64) {
    if slice.is_empty() {
        return (0, 0);
    }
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
    #[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
    {
        if dst.len() >= 16 && has_avx512_dq_vl() {
            // SAFETY: AVX-512F + AVX-512DQ + AVX-512VL verified by `has_avx512_dq_vl()`.
            return unsafe { fill_arithmetic_i64_avx512(dst, prev_ts, delta) };
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        if dst.len() >= 8 && has_avx2() {
            // SAFETY: AVX2 availability verified by `has_avx2()`.
            return unsafe { fill_arithmetic_i64_avx2(dst, prev_ts, delta) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if dst.len() >= 4 {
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

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[inline(always)]
fn has_sse42() -> bool {
    x86_has!("sse4.2")
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[inline(always)]
fn has_sse42_pclmulqdq() -> bool {
    x86_has!("sse4.2", "pclmulqdq")
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[inline(always)]
fn has_avx2_fma() -> bool {
    x86_has!("avx2", "fma")
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[inline(always)]
fn has_avx2() -> bool {
    x86_has!("avx2")
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
#[inline(always)]
fn has_avx512_dq_vl() -> bool {
    x86_has!("avx2", "avx512f", "avx512dq", "avx512vl")
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
#[inline(always)]
fn has_vpclmul512() -> bool {
    x86_has!("avx512f", "vpclmulqdq")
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
// Four short Case-10 codes fit in one word. Check all tags with a
// single mask, then gather their suffixes by lane-variable shifts.
#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn short_suffixes(word: u64, delta: u8) -> Option<core::arch::x86_64::__m256i> {
    use core::arch::x86_64::*;
    const fn row(bits: u32) -> (u64, [i64; 4], i64) {
        let tag = 1u64 << 63;
        (
            tag | (tag >> bits) | (tag >> (2 * bits)) | (tag >> (3 * bits)),
            [
                (64 - bits) as i64,
                (64 - 2 * bits) as i64,
                (64 - 3 * bits) as i64,
                (64 - 4 * bits) as i64,
            ],
            (1 << (bits - 2)) - 1,
        )
    }
    const ROWS: [(u64, [i64; 4], i64); 3] = [row(6), row(9), row(12)];
    let (tag, shifts, mask) = ROWS.get(delta.wrapping_sub(1) as usize)?;
    if word & (tag | (tag >> 1)) != *tag {
        return None;
    }
    // SAFETY: shifts contains exactly four i64 lanes.
    let amount = unsafe { _mm256_loadu_si256(shifts.as_ptr().cast()) };
    let fields = _mm256_srlv_epi64(_mm256_set1_epi64x(word as i64), amount);
    let magnitudes = _mm256_and_si256(fields, _mm256_set1_epi64x(*mask));
    let invalid = _mm256_cmpgt_epi64(
        magnitudes,
        _mm256_set1_epi64x(POW10_I64[delta as usize] - 1),
    );
    // Fall back to the single-value path to report the first invalid suffix.
    (_mm256_movemask_pd(_mm256_castsi256_pd(invalid)) == 0).then_some(magnitudes)
}

// Whole-block hoisted AVX2+FMA decode & encode (x86_64, zero vdivpd/vdivsd!)
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn div_pow10_sd_fma(v: f64, r_hi: f64, r_lo: f64) -> f64 {
    use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_mul_sd, _mm_set_sd};
    let vv = _mm_set_sd(v);
    let vh = _mm_set_sd(r_hi);
    let vl = _mm_set_sd(r_lo);
    _mm_cvtsd_f64(_mm_fmadd_sd(vv, vh, _mm_mul_sd(vv, vl)))
}

#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_f64_block_avx2_fma(
    first_bits: u64,
    inp: &mut SliceBitReader<'_>,
    dst: &mut [f64],
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_set_epi64x, _mm256_storeu_pd, _mm256_sub_epi64, _mm256_sub_pd,
    };

    let n = dst.len();
    if n == 0 {
        return Ok(());
    }
    dst[0] = f64::from_bits(first_bits);
    if n == 1 {
        return Ok(());
    }

    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);

    let mut prev_alpha_sign = 0i8;
    let mut prev_alpha_scaled = 0i64;
    let mut prev_q = 0i8;
    let mut prev_delta = 0u8;
    let mut alpha_valid = false;
    let mut ex_el = 1u8;
    let mut ex_streak = 0u8;

    let mut c10_width = 0u8;
    let mut c10_total_bits = 2u8;
    let mut c10_total_x4 = 8u8;
    let mut c10_need_bits = 13u8;
    let mut c10_limit = 1u64;
    let mut c10_fits_magic = false;
    let mut c10_always_in_range = false;
    let mut c10_scale = 1.0f64;
    let mut c10_r_hi = RECIP10_HI_F64[0];
    let mut c10_r_lo = RECIP10_LO_F64[0];
    let mut c10_scale_v = _mm256_set1_pd(1.0);
    let mut c10_r_hi_v = _mm256_set1_pd(c10_r_hi);
    let mut c10_r_lo_v = _mm256_set1_pd(c10_r_lo);
    let mut c10_alpha_biased_v = _mm256_set1_epi64x(MAGIC_BIAS_I64);

    let mut idx = 1usize;
    while idx < n {
        let mut peek = inp.peek_u64(c10_need_bits);

        // Case 0: exact bit repeat — burst-fill consecutive 0 bits with zero arithmetic!
        if (peek as i64) >= 0 {
            if ((peek << 1) as i64) < 0 {
                inp.consume_buffered(1);
                dst[idx] = dst[idx - 1];
                idx += 1;
                continue;
            }
            let avail = (inp.acc_bits() as usize).min(inp.bits_remaining() as usize);
            let zeros = (peek.leading_zeros() as usize).min(n - idx).min(avail);
            if zeros == 0 {
                return Err(cold_eof());
            }
            if zeros == 64 {
                inp.consume(64)?;
            } else {
                inp.consume_buffered(zeros as u8);
            }
            let last_val = dst[idx - 1];
            if zeros <= 4 {
                for slot in &mut dst[idx..idx + zeros] {
                    *slot = last_val;
                }
            } else {
                dst[idx..idx + zeros].fill(last_val);
            }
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

            // Fast in-register 4-wide AVX2+FMA Case-10 burst (zero vdivpd, zero 256->64 store-fwd stall!).
            if idx + 4 <= n && prev_delta > 0 && prev_alpha_sign != 0 && c10_fits_magic {
                if c10_total_x4 <= 56 {
                    // Single-peek 4-wide fast path (delta in 1..=3: 24..=48 bits in one u64 peek!).
                    peek = inp.peek_u64(c10_total_x4);
                    if inp.acc_bits() >= c10_total_x4 {
                        // SAFETY: AVX2 enabled, unsigned short suffixes have delta 1..=3.
                        if let Some(mv) = unsafe { short_suffixes(peek, prev_delta) } {
                            inp.consume_buffered(c10_total_x4);
                            let biased = if prev_alpha_sign < 0 {
                                _mm256_sub_epi64(c10_alpha_biased_v, mv)
                            } else {
                                _mm256_add_epi64(c10_alpha_biased_v, mv)
                            };
                            let vf = _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_f);
                            let out = if prev_q < 0 {
                                _mm256_fmadd_pd(vf, c10_r_hi_v, _mm256_mul_pd(vf, c10_r_lo_v))
                            } else if prev_q > 0 {
                                _mm256_mul_pd(vf, c10_scale_v)
                            } else {
                                vf
                            };
                            // SAFETY: `idx + 4 <= n == dst.len()` checked above.
                            unsafe {
                                _mm256_storeu_pd(dst.as_mut_ptr().add(idx), out);
                            }
                            idx += 4;
                            continue;
                        }
                    }
                } else {
                    // Multi-peek 4-wide burst for wider suffixes (delta >= 4).
                    let mut mags = [0i64; 4];
                    let mut k = 0usize;
                    let mut cur_peek = peek;
                    let sh = 64 - c10_width;
                    while k < 4 {
                        if (cur_peek as i64) >= 0 || (cur_peek & 0x4000_0000_0000_0000) != 0 {
                            break;
                        }
                        if inp.acc_bits() < c10_total_bits {
                            return Err(cold_eof());
                        }
                        inp.consume_buffered(c10_total_bits);
                        let mag = (cur_peek << 2) >> sh;
                        if mag >= c10_limit {
                            return Err(cold_corrupted_or_eof(
                                inp,
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        mags[k] = mag as i64;
                        k += 1;
                        if k < 4 {
                            cur_peek = inp.peek_u64(c10_need_bits);
                        }
                    }

                    if k == 4 {
                        let mv = _mm256_set_epi64x(mags[3], mags[2], mags[1], mags[0]);
                        let biased = if prev_alpha_sign < 0 {
                            _mm256_sub_epi64(c10_alpha_biased_v, mv)
                        } else {
                            _mm256_add_epi64(c10_alpha_biased_v, mv)
                        };
                        let vf = _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_f);
                        let out = if prev_q < 0 {
                            _mm256_fmadd_pd(vf, c10_r_hi_v, _mm256_mul_pd(vf, c10_r_lo_v))
                        } else if prev_q > 0 {
                            _mm256_mul_pd(vf, c10_scale_v)
                        } else {
                            vf
                        };
                        // SAFETY: `idx + 4 <= n == dst.len()` checked above.
                        unsafe {
                            _mm256_storeu_pd(dst.as_mut_ptr().add(idx), out);
                        }
                        idx += 4;
                        continue;
                    }

                    for &mag in &mags[..k] {
                        let vi = if prev_alpha_sign < 0 {
                            prev_alpha_scaled - mag
                        } else {
                            prev_alpha_scaled + mag
                        };
                        let val = if prev_q < 0 {
                            // SAFETY: AVX2 + FMA enabled on enclosing function.
                            unsafe { div_pow10_sd_fma(vi as f64, c10_r_hi, c10_r_lo) }
                        } else if prev_q > 0 {
                            (vi as f64) * c10_scale
                        } else {
                            vi as f64
                        };
                        dst[idx] = val;
                        idx += 1;
                    }
                    continue;
                }
            }

            // Single-lane Case 10 (tail < 4 samples, mixed Case 0/10, delta == 0, or alpha_sign == 0).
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
            if !c10_always_in_range && v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa out of range"));
            }
            let val = if prev_q < 0 {
                // SAFETY: AVX2 + FMA enabled on enclosing function.
                unsafe { div_pow10_sd_fma(v_int as f64, c10_r_hi, c10_r_lo) }
            } else if prev_q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            idx += 1;
            continue;
        }

        // Cold transition cases (110 / 1110 / 1111): materialize prev_bits lazily from dst[idx - 1].
        let prev_bits = dst[idx - 1].to_bits();
        if peek & (1 << 61) == 0 {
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
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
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
            c10_total_x4 = c10_total_bits.saturating_mul(4);
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = limit;
            let max_abs_vi = alpha_scaled.unsigned_abs().saturating_add(limit - 1);
            c10_fits_magic = max_abs_vi < (MAGIC_BIAS_LIMIT_I64 as u64);
            c10_always_in_range = max_abs_vi < (F64_MAX_EXACT_INT as u64);
            c10_alpha_biased_v = _mm256_set1_epi64x(alpha_scaled.wrapping_add(MAGIC_BIAS_I64));

            let val = if prev_q < 0 {
                // SAFETY: AVX2 + FMA enabled on enclosing function.
                unsafe { div_pow10_sd_fma(v_int as f64, c10_r_hi, c10_r_lo) }
            } else if prev_q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            idx += 1;
        } else if peek & (1 << 60) == 0 {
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
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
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
            c10_total_x4 = c10_total_bits.saturating_mul(4);
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = limit;
            let max_abs_vi = alpha_scaled.unsigned_abs().saturating_add(limit - 1);
            c10_fits_magic = max_abs_vi < (MAGIC_BIAS_LIMIT_I64 as u64);
            c10_always_in_range = max_abs_vi < (F64_MAX_EXACT_INT as u64);
            c10_alpha_biased_v = _mm256_set1_epi64x(alpha_scaled.wrapping_add(MAGIC_BIAS_I64));
            let q_abs = q.unsigned_abs() as usize;
            c10_scale = POW10_F64[q_abs];
            c10_r_hi = RECIP10_HI_F64[q_abs];
            c10_r_lo = RECIP10_LO_F64[q_abs];
            c10_scale_v = _mm256_set1_pd(c10_scale);
            c10_r_hi_v = _mm256_set1_pd(c10_r_hi);
            c10_r_lo_v = _mm256_set1_pd(c10_r_lo);

            let val = if q < 0 {
                // SAFETY: AVX2 + FMA enabled on enclosing function.
                unsafe { div_pow10_sd_fma(v_int as f64, c10_r_hi, c10_r_lo) }
            } else if q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            idx += 1;
        } else {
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
            dst[idx] = f64::from_bits(v_bits);
            idx += 1;
        }
    }

    inp.check_eof()
}

#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2,fma")]
unsafe fn encode_f64_block_avx2_fma(
    state: &mut DeXorValueStateF64,
    slice: &[f64],
    out: &mut VecBitWriter,
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        __m256i, _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd,
        _mm256_cmp_pd, _mm256_cmpeq_epi64, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64,
        _mm256_sub_pd, _CMP_LT_OQ,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    let limit = _mm256_set1_pd((1i64 << 51) as f64);
    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);

    let mut cached_q = state.prev_q();
    let q_abs0 = cached_q.unsigned_abs() as usize;
    let mut scale_f = _mm256_set1_pd(POW10_F64[q_abs0]);
    let mut r_hi_f = _mm256_set1_pd(RECIP10_HI_F64[q_abs0]);
    let mut r_lo_f = _mm256_set1_pd(RECIP10_LO_F64[q_abs0]);

    let n = slice.len();
    let mut i = 0usize;
    let mut v_ints = [0i64; 4];

    while i + 4 <= n {
        let chunk = &slice[i..i + 4];
        // Bypass AVX2 decimal pre-conversion immediately during sustained high-precision
        // exception runs so `high_precision_dp16` incurs zero float-scaling overhead.
        if state.ex_run() >= EX_BYPASS_THRESHOLD {
            for &v in chunk {
                state.encode_next(v, out)?;
            }
            i += 4;
            continue;
        }

        // SAFETY: `chunk.len() == 4` guarantees 4 valid `f64` elements.
        let v = unsafe { _mm256_loadu_pd(chunk.as_ptr()) };
        let prev_v = _mm256_set1_epi64x(state.prev_bits() as i64);
        let eq_prev = _mm256_cmpeq_epi64(_mm256_castpd_si256(v), prev_v);
        if _mm256_movemask_pd(_mm256_castsi256_pd(eq_prev)) == 0xF {
            // All 4 consecutive samples are exact IEEE-754 repeats of prev_bits!
            out.write_bits_masked(0, 4);
            i += 4;
            continue;
        }

        let q_batch = state.prev_q();
        if q_batch != cached_q {
            cached_q = q_batch;
            let q_abs = cached_q.unsigned_abs() as usize;
            scale_f = _mm256_set1_pd(POW10_F64[q_abs]);
            r_hi_f = _mm256_set1_pd(RECIP10_HI_F64[q_abs]);
            r_lo_f = _mm256_set1_pd(RECIP10_LO_F64[q_abs]);
        }

        let scaled = if q_batch < 0 {
            _mm256_mul_pd(v, scale_f)
        } else if q_batch > 0 {
            _mm256_fmadd_pd(v, r_hi_f, _mm256_mul_pd(v, r_lo_f))
        } else {
            v
        };
        let abs_s = _mm256_and_pd(scaled, abs_mask);
        let in_range = _mm256_cmp_pd(abs_s, limit, _CMP_LT_OQ);
        let biased = _mm256_add_pd(scaled, magic_f);
        let vi = _mm256_sub_epi64(_mm256_castpd_si256(biased), magic_i);
        let vf = _mm256_sub_pd(biased, magic_f);
        let rec = if q_batch < 0 {
            _mm256_fmadd_pd(vf, r_hi_f, _mm256_mul_pd(vf, r_lo_f))
        } else if q_batch > 0 {
            _mm256_mul_pd(vf, scale_f)
        } else {
            vf
        };
        let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(rec), _mm256_castpd_si256(v));
        let ok = _mm256_and_pd(_mm256_castsi256_pd(eq), in_range);
        // SAFETY: `v_ints` is a local `[i64; 4]`.
        unsafe {
            _mm256_storeu_si256(v_ints.as_mut_ptr().cast::<__m256i>(), vi);
        }
        let valid_mask = _mm256_movemask_pd(ok) as u8;

        for k in 0..4 {
            let val = chunk[k];
            if state.prev_q() == q_batch && ((valid_mask >> k) & 1) != 0 {
                state.encode_next_precomputed(val, v_ints[k], out)?;
            } else {
                state.encode_next(val, out)?;
            }
        }
        i += 4;
    }

    for &v in &slice[i..] {
        state.encode_next(v, out)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Whole-block hoisted AVX2 decode & encode (x86_64, fallback when FMA absent)
// ---------------------------------------------------------------------------

#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2")]
unsafe fn decode_f64_block_avx2(
    first_bits: u64,
    inp: &mut SliceBitReader<'_>,
    dst: &mut [f64],
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_div_pd, _mm256_mul_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_set_epi64x, _mm256_storeu_pd, _mm256_sub_epi64, _mm256_sub_pd,
    };

    let n = dst.len();
    if n == 0 {
        return Ok(());
    }
    dst[0] = f64::from_bits(first_bits);
    if n == 1 {
        return Ok(());
    }

    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);

    let mut prev_alpha_sign = 0i8;
    let mut prev_alpha_scaled = 0i64;
    let mut prev_q = 0i8;
    let mut prev_delta = 0u8;
    let mut alpha_valid = false;
    let mut ex_el = 1u8;
    let mut ex_streak = 0u8;

    let mut c10_width = 0u8;
    let mut c10_total_bits = 2u8;
    let mut c10_total_x4 = 8u8;
    let mut c10_need_bits = 13u8;
    let mut c10_limit = 1u64;
    let mut c10_fits_magic = false;
    let mut c10_always_in_range = false;
    let mut c10_scale = 1.0f64;
    let mut c10_scale_v = _mm256_set1_pd(1.0);
    let mut c10_alpha_biased_v = _mm256_set1_epi64x(MAGIC_BIAS_I64);

    let mut idx = 1usize;
    while idx < n {
        let mut peek = inp.peek_u64(c10_need_bits);

        // Case 0: exact bit repeat — burst-fill consecutive 0 bits with zero divisions!
        if (peek as i64) >= 0 {
            if ((peek << 1) as i64) < 0 {
                inp.consume_buffered(1);
                dst[idx] = dst[idx - 1];
                idx += 1;
                continue;
            }
            let avail = (inp.acc_bits() as usize).min(inp.bits_remaining() as usize);
            let zeros = (peek.leading_zeros() as usize).min(n - idx).min(avail);
            if zeros == 0 {
                return Err(cold_eof());
            }
            if zeros == 64 {
                inp.consume(64)?;
            } else {
                inp.consume_buffered(zeros as u8);
            }
            let last_val = dst[idx - 1];
            if zeros <= 4 {
                for slot in &mut dst[idx..idx + zeros] {
                    *slot = last_val;
                }
            } else {
                dst[idx..idx + zeros].fill(last_val);
            }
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

            // Fast in-register 4-wide AVX2 Case-10 burst when steady (`delta > 0`, `alpha_sign != 0`).
            if idx + 4 <= n && prev_delta > 0 && prev_alpha_sign != 0 && c10_fits_magic {
                if c10_total_x4 <= 56 {
                    peek = inp.peek_u64(c10_total_x4);
                    if inp.acc_bits() >= c10_total_x4 {
                        // SAFETY: AVX2 enabled, unsigned short suffixes have delta 1..=3.
                        if let Some(mv) = unsafe { short_suffixes(peek, prev_delta) } {
                            inp.consume_buffered(c10_total_x4);
                            let biased = if prev_alpha_sign < 0 {
                                _mm256_sub_epi64(c10_alpha_biased_v, mv)
                            } else {
                                _mm256_add_epi64(c10_alpha_biased_v, mv)
                            };
                            let vf = _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_f);
                            let out = if prev_q < 0 {
                                _mm256_div_pd(vf, c10_scale_v)
                            } else if prev_q > 0 {
                                _mm256_mul_pd(vf, c10_scale_v)
                            } else {
                                vf
                            };
                            // SAFETY: `idx + 4 <= n == dst.len()` checked above.
                            unsafe {
                                _mm256_storeu_pd(dst.as_mut_ptr().add(idx), out);
                            }
                            idx += 4;
                            continue;
                        }
                    }
                } else {
                    let mut mags = [0i64; 4];
                    let mut k = 0usize;
                    let mut cur_peek = peek;
                    let sh = 64 - c10_width;
                    while k < 4 {
                        if (cur_peek as i64) >= 0 || (cur_peek & 0x4000_0000_0000_0000) != 0 {
                            break;
                        }
                        if inp.acc_bits() < c10_total_bits {
                            return Err(cold_eof());
                        }
                        inp.consume_buffered(c10_total_bits);
                        let mag = (cur_peek << 2) >> sh;
                        if mag >= c10_limit {
                            return Err(cold_corrupted_or_eof(
                                inp,
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        mags[k] = mag as i64;
                        k += 1;
                        if k < 4 {
                            cur_peek = inp.peek_u64(c10_need_bits);
                        }
                    }

                    if k == 4 {
                        let mv = _mm256_set_epi64x(mags[3], mags[2], mags[1], mags[0]);
                        let biased = if prev_alpha_sign < 0 {
                            _mm256_sub_epi64(c10_alpha_biased_v, mv)
                        } else {
                            _mm256_add_epi64(c10_alpha_biased_v, mv)
                        };
                        let vf = _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_f);
                        let out = if prev_q < 0 {
                            _mm256_div_pd(vf, c10_scale_v)
                        } else if prev_q > 0 {
                            _mm256_mul_pd(vf, c10_scale_v)
                        } else {
                            vf
                        };
                        // SAFETY: `idx + 4 <= n == dst.len()` checked above.
                        unsafe {
                            _mm256_storeu_pd(dst.as_mut_ptr().add(idx), out);
                        }
                        idx += 4;
                        continue;
                    }

                    for &mag in &mags[..k] {
                        let vi = if prev_alpha_sign < 0 {
                            prev_alpha_scaled - mag
                        } else {
                            prev_alpha_scaled + mag
                        };
                        let val = if prev_q < 0 {
                            (vi as f64) / c10_scale
                        } else if prev_q > 0 {
                            (vi as f64) * c10_scale
                        } else {
                            vi as f64
                        };
                        dst[idx] = val;
                        idx += 1;
                    }
                    continue;
                }
            }

            // Single-lane Case 10 (tail < 4 samples, delta == 0, or alpha_sign == 0).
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
            if !c10_always_in_range && v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(cold_corrupted_or_eof(inp, "DeXOR mantissa out of range"));
            }
            let val = if prev_q < 0 {
                (v_int as f64) / c10_scale
            } else if prev_q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            idx += 1;
            continue;
        }

        // Cold transition cases (110 / 1110 / 1111): materialize prev_bits lazily.
        let prev_bits = dst[idx - 1].to_bits();
        if peek & (1 << 61) == 0 {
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
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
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
            c10_total_x4 = c10_total_bits.saturating_mul(4);
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = limit;
            let max_abs_vi = alpha_scaled.unsigned_abs().saturating_add(limit - 1);
            c10_fits_magic = max_abs_vi < (MAGIC_BIAS_LIMIT_I64 as u64);
            c10_always_in_range = max_abs_vi < (F64_MAX_EXACT_INT as u64);
            c10_alpha_biased_v = _mm256_set1_epi64x(alpha_scaled.wrapping_add(MAGIC_BIAS_I64));

            let val = if prev_q < 0 {
                (v_int as f64) / c10_scale
            } else if prev_q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            idx += 1;
        } else if peek & (1 << 60) == 0 {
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
                        return Err(cold_corrupted_or_eof(inp, "DeXOR suffix exceeds 10^delta"));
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
            c10_total_x4 = c10_total_bits.saturating_mul(4);
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = limit;
            let max_abs_vi = alpha_scaled.unsigned_abs().saturating_add(limit - 1);
            c10_fits_magic = max_abs_vi < (MAGIC_BIAS_LIMIT_I64 as u64);
            c10_always_in_range = max_abs_vi < (F64_MAX_EXACT_INT as u64);
            c10_alpha_biased_v = _mm256_set1_epi64x(alpha_scaled.wrapping_add(MAGIC_BIAS_I64));
            c10_scale = POW10_F64[q.unsigned_abs() as usize];
            c10_scale_v = _mm256_set1_pd(c10_scale);

            let val = if q < 0 {
                (v_int as f64) / c10_scale
            } else if q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            idx += 1;
        } else {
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
            dst[idx] = f64::from_bits(v_bits);
            idx += 1;
        }
    }

    inp.check_eof()
}

#[cfg(all(feature = "alloc", target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2")]
unsafe fn encode_f64_block_avx2(
    state: &mut DeXorValueStateF64,
    slice: &[f64],
    out: &mut VecBitWriter,
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        __m256i, _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd,
        _mm256_cmp_pd, _mm256_cmpeq_epi64, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64,
        _mm256_sub_pd, _CMP_LT_OQ,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    let limit = _mm256_set1_pd((1i64 << 51) as f64);
    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);

    let mut cached_q = state.prev_q();
    let mut scale_f = _mm256_set1_pd(POW10_F64[cached_q.unsigned_abs() as usize]);

    let n = slice.len();
    let mut i = 0usize;
    let mut v_ints = [0i64; 4];

    while i + 4 <= n {
        let chunk = &slice[i..i + 4];
        // Bypass AVX2 decimal pre-conversion immediately during sustained high-precision
        // exception runs so `high_precision_dp16` incurs zero float-scaling overhead.
        if state.ex_run() >= EX_BYPASS_THRESHOLD {
            for &v in chunk {
                state.encode_next(v, out)?;
            }
            i += 4;
            continue;
        }

        // SAFETY: `chunk.len() == 4` guarantees 4 valid `f64` elements.
        let v = unsafe { _mm256_loadu_pd(chunk.as_ptr()) };
        let prev_v = _mm256_set1_epi64x(state.prev_bits() as i64);
        let eq_prev = _mm256_cmpeq_epi64(_mm256_castpd_si256(v), prev_v);
        if _mm256_movemask_pd(_mm256_castsi256_pd(eq_prev)) == 0xF {
            // All 4 consecutive samples are exact IEEE-754 repeats of prev_bits!
            out.write_bits_masked(0, 4);
            i += 4;
            continue;
        }

        let q_batch = state.prev_q();
        if q_batch != cached_q {
            cached_q = q_batch;
            scale_f = _mm256_set1_pd(POW10_F64[cached_q.unsigned_abs() as usize]);
        }

        let scaled = if q_batch < 0 {
            _mm256_mul_pd(v, scale_f)
        } else if q_batch > 0 {
            _mm256_div_pd(v, scale_f)
        } else {
            v
        };
        let abs_s = _mm256_and_pd(scaled, abs_mask);
        let in_range = _mm256_cmp_pd(abs_s, limit, _CMP_LT_OQ);
        let biased = _mm256_add_pd(scaled, magic_f);
        let vi = _mm256_sub_epi64(_mm256_castpd_si256(biased), magic_i);
        let vf = _mm256_sub_pd(biased, magic_f);
        let rec = if q_batch < 0 {
            _mm256_div_pd(vf, scale_f)
        } else if q_batch > 0 {
            _mm256_mul_pd(vf, scale_f)
        } else {
            vf
        };
        let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(rec), _mm256_castpd_si256(v));
        let ok = _mm256_and_pd(_mm256_castsi256_pd(eq), in_range);
        // SAFETY: `v_ints` is a local `[i64; 4]`.
        unsafe {
            _mm256_storeu_si256(v_ints.as_mut_ptr().cast::<__m256i>(), vi);
        }
        let valid_mask = _mm256_movemask_pd(ok) as u8;

        for k in 0..4 {
            let val = chunk[k];
            if state.prev_q() == q_batch && ((valid_mask >> k) & 1) != 0 {
                state.encode_next_precomputed(val, v_ints[k], out)?;
            } else {
                state.encode_next(val, out)?;
            }
        }
        i += 4;
    }

    for &v in &slice[i..] {
        state.encode_next(v, out)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// x86_64 SSE4.2 (+ PCLMULQDQ 3-way) / AVX2(+FMA) / AVX-512 standalone kernels
// ---------------------------------------------------------------------------

/// Fold four interleaved 64-byte vectors. Each of their four independent
/// 128-bit lanes advances by 256 bytes per iteration. A reflected multiplier
/// for N bytes is the CRC state of 1 advanced through N zero bytes. The high
/// half of each lane starts eight bytes later, so advances by N - 8.
#[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,vpclmulqdq,sse4.2")]
unsafe fn crc32c_vpclmul(state: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::*;
    #[inline]
    #[target_feature(enable = "avx512f,vpclmulqdq")]
    unsafe fn fold(x: __m512i, k: __m512i) -> __m512i {
        _mm512_xor_si512(
            _mm512_clmulepi64_epi128::<0>(x, k),
            _mm512_clmulepi64_epi128::<0x11>(x, k),
        )
    }
    const fn factor(n: usize) -> i64 {
        let mut v = 1u32;
        let mut i = 0;
        while i < n * 8 {
            v = (v >> 1) ^ ((v & 1) * 0x82f6_3b78);
            i += 1;
        }
        v as i64
    }
    let stride = |lo, hi| _mm512_set_epi64(hi, lo, hi, lo, hi, lo, hi, lo);
    const K256: (i64, i64) = (factor(256), factor(248));
    const K128: (i64, i64) = (factor(128), factor(120));
    const K64: (i64, i64) = (factor(64), factor(56));
    const K48: (i64, i64) = (factor(48), factor(40));
    const K32: (i64, i64) = (factor(32), factor(24));
    const K16: (i64, i64) = (factor(16), factor(8));
    let stride256 = stride(K256.0, K256.1);
    let stride128 = stride(K128.0, K128.1);
    let stride64 = stride(K64.0, K64.1);
    let collapse = _mm512_set_epi64(K16.1, K16.0, K32.1, K32.0, K48.1, K48.0, K64.1, K64.0);

    // Keep at least 16 bytes to absorb the final lane reduction.
    assert!(data.len() >= 272);
    let mut groups = data[..data.len() - 16].chunks_exact(256);
    let mut lanes = [_mm512_setzero_si512(); 4];
    for (acc, bytes) in lanes
        .iter_mut()
        .zip(groups.next().unwrap().chunks_exact(64))
    {
        // SAFETY: the first complete group has four 64-byte chunks.
        *acc = unsafe { _mm512_loadu_si512(bytes.as_ptr().cast()) };
    }
    let seed = _mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, i64::from(state));
    lanes[0] = _mm512_xor_si512(lanes[0], seed);
    for group in &mut groups {
        for (acc, bytes) in lanes.iter_mut().zip(group.chunks_exact(64)) {
            // SAFETY: exactly 64 readable bytes, features inherited from caller.
            unsafe {
                *acc = _mm512_xor_si512(
                    fold(*acc, stride256),
                    _mm512_loadu_si512(bytes.as_ptr().cast()),
                );
            }
        }
    }
    // SAFETY: the enclosing function enables both instructions used by fold.
    let reduced = unsafe {
        let a = _mm512_xor_si512(fold(lanes[0], stride128), lanes[2]);
        let b = _mm512_xor_si512(fold(lanes[1], stride128), lanes[3]);
        fold(_mm512_xor_si512(fold(a, stride64), b), collapse)
    };
    let mut words = [0u64; 8];
    // SAFETY: words is 64 writable bytes.
    unsafe {
        _mm512_storeu_si512(words.as_mut_ptr().cast(), reduced);
    }
    let tail = &data[data.len() - 16 - groups.remainder().len()..];
    let lo = u64::from_le_bytes(tail[..8].try_into().unwrap())
        ^ words[0]
        ^ words[2]
        ^ words[4]
        ^ words[6];
    let hi = u64::from_le_bytes(tail[8..16].try_into().unwrap())
        ^ words[1]
        ^ words[3]
        ^ words[5]
        ^ words[7];
    let crc = _mm_crc32_u64(_mm_crc32_u64(0, lo), hi);
    // SAFETY: SSE4.2 is enabled on this function.
    unsafe { crc32c_x86_sse42(crc as u32, &tail[16..]) }
}

/// Shifts a 32-bit reflected CRC-32C state forward by `N` zero bytes using `pclmulqdq` +
/// `_mm_crc32_u64`, where `k = x^(8*N - 33) mod P_castagnoli(x)` in reflected bit order.
#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[inline]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_shift_pclmul(crc: u64, k: u64) -> u64 {
    use core::arch::x86_64::{
        _mm_clmulepi64_si128, _mm_crc32_u64, _mm_cvtsi128_si64, _mm_cvtsi64_si128,
    };
    let prod = _mm_clmulepi64_si128(
        _mm_cvtsi64_si128(crc as i64),
        _mm_cvtsi64_si128(k as i64),
        0x00,
    );
    _mm_crc32_u64(0, _mm_cvtsi128_si64(prod) as u64)
}

/// 3-way pipelined SSE4.2 + `pclmulqdq` hardware CRC-32C update for large buffers (`>= 384 B`).
///
/// Runs 3 independent `_mm_crc32_u64` chains in parallel to break the 3-cycle serial dependency
/// of `crc32q` (~24–30 GB/s per core), then recombines the 3 lanes via exact Castagnoli
/// `pclmulqdq` shift constants (`K_1024`/`K_2048` for 3 KiB chunks and `K_128`/`K_256` for
/// 384 B chunks).
#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "sse4.2,pclmulqdq")]
unsafe fn crc32c_x86_sse42_pclmul(state: u32, mut data: &[u8]) -> u32 {
    use core::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};

    const LONG_LANE: usize = 1024; // 3 * 1024 = 3072 B per chunk
    const K_1024: u64 = 0x1700_76FA;
    const K_2048: u64 = 0xA51B_6135;

    const SHORT_LANE: usize = 128; // 3 * 128 = 384 B per chunk
    const K_128: u64 = 0x0D3B_6092;
    const K_256: u64 = 0xB9E0_2B86;

    let mut crc = state as u64;

    // Align pointer to 8 bytes so all 3-way 64-bit loads never split 64-byte cachelines.
    while !data.is_empty() && ((data.as_ptr() as usize) & 7) != 0 {
        crc = _mm_crc32_u8(crc as u32, data[0]) as u64;
        data = &data[1..];
    }

    while data.len() >= 3 * LONG_LANE {
        let mut c0 = crc;
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let p = data.as_ptr();
        let mut off = 0usize;
        while off < LONG_LANE {
            // SAFETY: `off + 8 <= LONG_LANE` and `data.len() >= 3 * LONG_LANE`, so all three
            // 8-byte loads are strictly in-bounds.
            let (w0, w1, w2) = unsafe {
                (
                    p.add(off).cast::<u64>().read_unaligned().to_le(),
                    p.add(LONG_LANE + off)
                        .cast::<u64>()
                        .read_unaligned()
                        .to_le(),
                    p.add(2 * LONG_LANE + off)
                        .cast::<u64>()
                        .read_unaligned()
                        .to_le(),
                )
            };
            c0 = _mm_crc32_u64(c0, w0);
            c1 = _mm_crc32_u64(c1, w1);
            c2 = _mm_crc32_u64(c2, w2);
            off += 8;
        }
        // SAFETY: SSE4.2 + PCLMULQDQ enabled on enclosing function.
        crc = unsafe { crc32c_shift_pclmul(c0, K_2048) ^ crc32c_shift_pclmul(c1, K_1024) } ^ c2;
        data = &data[3 * LONG_LANE..];
    }

    while data.len() >= 3 * SHORT_LANE {
        let mut c0 = crc;
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let p = data.as_ptr();
        let mut off = 0usize;
        while off < SHORT_LANE {
            // SAFETY: `off + 8 <= SHORT_LANE` and `data.len() >= 3 * SHORT_LANE`, so all three
            // 8-byte loads are strictly in-bounds.
            let (w0, w1, w2) = unsafe {
                (
                    p.add(off).cast::<u64>().read_unaligned().to_le(),
                    p.add(SHORT_LANE + off)
                        .cast::<u64>()
                        .read_unaligned()
                        .to_le(),
                    p.add(2 * SHORT_LANE + off)
                        .cast::<u64>()
                        .read_unaligned()
                        .to_le(),
                )
            };
            c0 = _mm_crc32_u64(c0, w0);
            c1 = _mm_crc32_u64(c1, w1);
            c2 = _mm_crc32_u64(c2, w2);
            off += 8;
        }
        // SAFETY: SSE4.2 + PCLMULQDQ enabled on enclosing function.
        crc = unsafe { crc32c_shift_pclmul(c0, K_256) ^ crc32c_shift_pclmul(c1, K_128) } ^ c2;
        data = &data[3 * SHORT_LANE..];
    }

    // SAFETY: SSE4.2 enabled on enclosing function.
    unsafe { crc32c_x86_sse42(crc as u32, data) }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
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

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2,fma")]
unsafe fn convert_i64_scaled_f64_avx2_fma(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_loadu_si256,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);
    let q_abs = q.unsigned_abs() as usize;
    let scale_f = _mm256_set1_pd(POW10_F64[q_abs]);
    let r_hi_f = _mm256_set1_pd(RECIP10_HI_F64[q_abs]);
    let r_lo_f = _mm256_set1_pd(RECIP10_LO_F64[q_abs]);

    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= min(ints.len(), dst.len())` guarantees valid 4-lane loads/stores.
        unsafe {
            let vi = _mm256_loadu_si256(ints.as_ptr().add(i).cast::<__m256i>());
            let biased = _mm256_add_epi64(vi, magic_i);
            let vf = _mm256_sub_pd(_mm256_castsi256_pd(biased), magic_f);
            let out = if q < 0 {
                _mm256_fmadd_pd(vf, r_hi_f, _mm256_mul_pd(vf, r_lo_f))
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
        if q < 0 {
            let r_hi = RECIP10_HI_F64[q_abs];
            let r_lo = RECIP10_LO_F64[q_abs];
            for (&v, out) in ints[i..n].iter().zip(dst[i..n].iter_mut()) {
                // SAFETY: AVX2 + FMA enabled on enclosing function.
                *out = unsafe { div_pow10_sd_fma(v as f64, r_hi, r_lo) };
            }
        } else {
            convert_i64_scaled_f64_scalar(&ints[i..n], q, &mut dst[i..n]);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2")]
unsafe fn convert_i64_scaled_f64_avx2(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_castsi256_pd, _mm256_div_pd, _mm256_loadu_si256,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd,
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
        convert_i64_scaled_f64_scalar(&ints[i..n], q, &mut dst[i..n]);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn convert_i64_scaled_f64_avx512(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::x86_64::{
        _mm512_cvtepi64_pd, _mm512_div_pd, _mm512_fmadd_pd, _mm512_loadu_si512, _mm512_mul_pd,
        _mm512_set1_pd, _mm512_storeu_pd,
    };

    let q_abs = q.unsigned_abs() as usize;
    let scale_f = _mm512_set1_pd(POW10_F64[q_abs]);
    let use_fma = q < 0 && q_abs <= 20;
    let r_hi_f = _mm512_set1_pd(RECIP10_HI_F64[q_abs]);
    let r_lo_f = _mm512_set1_pd(RECIP10_LO_F64[q_abs]);
    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= min(ints.len(), dst.len())` guarantees valid 8-lane loads/stores.
        unsafe {
            let vi = _mm512_loadu_si512(ints.as_ptr().add(i).cast());
            let vf = _mm512_cvtepi64_pd(vi);
            let out = if use_fma {
                _mm512_fmadd_pd(vf, r_hi_f, _mm512_mul_pd(vf, r_lo_f))
            } else if q < 0 {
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
        convert_i64_scaled_f64_scalar(&ints[i..n], q, &mut dst[i..n]);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2,fma")]
unsafe fn batch_exact_int_at_q_f64_avx2_fma(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd,
        _mm256_cmp_pd, _mm256_cmpeq_epi64, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64,
        _mm256_sub_pd, _CMP_LT_OQ,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
    let limit = _mm256_set1_pd((1i64 << 51) as f64);
    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);
    let q_abs = q.unsigned_abs() as usize;
    let scale_f = _mm256_set1_pd(POW10_F64[q_abs]);
    let r_hi_f = _mm256_set1_pd(RECIP10_HI_F64[q_abs]);
    let r_lo_f = _mm256_set1_pd(RECIP10_LO_F64[q_abs]);

    let mut mask = 0u8;
    for chunk in 0..2usize {
        let off = chunk * 4;
        // SAFETY: `vals` and `out_ints` have length 8; `off` is 0 or 4.
        unsafe {
            let v = _mm256_loadu_pd(vals.as_ptr().add(off));
            let scaled = if q < 0 {
                _mm256_mul_pd(v, scale_f)
            } else if q > 0 {
                _mm256_fmadd_pd(v, r_hi_f, _mm256_mul_pd(v, r_lo_f))
            } else {
                v
            };
            let abs_s = _mm256_and_pd(scaled, abs_mask);
            let in_range = _mm256_cmp_pd(abs_s, limit, _CMP_LT_OQ);
            let biased = _mm256_add_pd(scaled, magic_f);
            let vi = _mm256_sub_epi64(_mm256_castpd_si256(biased), magic_i);
            let vf = _mm256_sub_pd(biased, magic_f);
            let rec = if q < 0 {
                _mm256_fmadd_pd(vf, r_hi_f, _mm256_mul_pd(vf, r_lo_f))
            } else if q > 0 {
                _mm256_mul_pd(vf, scale_f)
            } else {
                vf
            };
            let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(rec), _mm256_castpd_si256(v));
            let ok = _mm256_and_pd(_mm256_castsi256_pd(eq), in_range);
            _mm256_storeu_si256(out_ints.as_mut_ptr().add(off).cast::<__m256i>(), vi);
            mask |= (_mm256_movemask_pd(ok) as u8) << off;
        }
    }
    mask
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2")]
unsafe fn batch_exact_int_at_q_f64_avx2(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd,
        _mm256_cmp_pd, _mm256_cmpeq_epi64, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd,
        _mm256_mul_pd, _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64,
        _mm256_sub_pd, _CMP_LT_OQ,
    };

    let abs_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FFF_FFFF_FFFF_FFFF_u64 as i64));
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
            let eq = _mm256_cmpeq_epi64(_mm256_castpd_si256(rec), _mm256_castpd_si256(v));
            let ok = _mm256_and_pd(_mm256_castsi256_pd(eq), in_range);
            _mm256_storeu_si256(out_ints.as_mut_ptr().add(off).cast::<__m256i>(), vi);
            mask |= (_mm256_movemask_pd(ok) as u8) << off;
        }
    }
    mask
}

#[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn batch_exact_int_at_q_f64_avx512(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_cmp_pd_mask,
        _mm512_cmpeq_epi64_mask, _mm512_cvtepi64_pd, _mm512_cvtpd_epi64, _mm512_div_pd,
        _mm512_fmadd_pd, _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_epi64, _mm512_set1_pd,
        _mm512_storeu_si512, _CMP_LT_OQ,
    };

    let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
    let limit = _mm512_set1_pd(4_503_599_627_370_496.0);
    let q_abs = q.unsigned_abs() as usize;
    let scale_f = _mm512_set1_pd(POW10_F64[q_abs]);
    let use_fma = q_abs <= 20;
    let r_hi_f = _mm512_set1_pd(RECIP10_HI_F64[q_abs]);
    let r_lo_f = _mm512_set1_pd(RECIP10_LO_F64[q_abs]);

    // SAFETY: `vals` and `out_ints` have exact length 8.
    unsafe {
        let v = _mm512_loadu_pd(vals.as_ptr());
        let scaled = if q < 0 {
            _mm512_mul_pd(v, scale_f)
        } else if q > 0 {
            if use_fma {
                _mm512_fmadd_pd(v, r_hi_f, _mm512_mul_pd(v, r_lo_f))
            } else {
                _mm512_div_pd(v, scale_f)
            }
        } else {
            v
        };
        let abs_s = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(scaled), abs_mask));
        let in_range_mask = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_s, limit);
        let vi = _mm512_cvtpd_epi64(scaled);
        let vf = _mm512_cvtepi64_pd(vi);
        let rec = if q < 0 {
            if use_fma {
                _mm512_fmadd_pd(vf, r_hi_f, _mm512_mul_pd(vf, r_lo_f))
            } else {
                _mm512_div_pd(vf, scale_f)
            }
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

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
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

#[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
#[target_feature(enable = "avx2")]
unsafe fn fill_arithmetic_i64_avx2(dst: &mut [i64], prev_ts: i64, delta: i64) -> i64 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_set1_epi64x, _mm256_set_epi64x, _mm256_storeu_si256,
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

#[cfg(all(target_arch = "x86_64", not(target_os = "none"), feature = "avx512"))]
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
        crc = __crc32cd(crc, w);
    }
    let mut rem = chunks8.remainder();
    if rem.len() >= 4 {
        let w = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]);
        crc = __crc32cw(crc, w);
        rem = &rem[4..];
    }
    for &b in rem {
        crc = __crc32cb(crc, b);
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn div_pow10_neon_f64(v: f64, r_hi: f64, r_lo: f64) -> f64 {
    use core::arch::aarch64::{vdupq_n_f64, vfmaq_f64, vgetq_lane_f64, vmulq_f64};
    let vv = vdupq_n_f64(v);
    let out = vfmaq_f64(vmulq_f64(vv, vdupq_n_f64(r_lo)), vv, vdupq_n_f64(r_hi));
    vgetq_lane_f64(out, 0)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn convert_i64_scaled_f64_neon(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::aarch64::{
        vcvtq_f64_s64, vdivq_f64, vdupq_n_f64, vfmaq_f64, vld1q_s64, vmulq_f64, vst1q_f64,
    };

    let q_abs = q.unsigned_abs() as usize;
    let scale_f = vdupq_n_f64(POW10_F64[q_abs]);
    let use_fma = q < 0 && q_abs <= 20;
    let r_hi_f = vdupq_n_f64(RECIP10_HI_F64[q_abs]);
    let r_lo_f = vdupq_n_f64(RECIP10_LO_F64[q_abs]);
    let n = ints.len().min(dst.len());
    let mut i = 0usize;
    while i + 2 <= n {
        // SAFETY: `i + 2 <= n <= min(ints.len(), dst.len())` guarantees valid 2-lane loads/stores.
        unsafe {
            let vi = vld1q_s64(ints.as_ptr().add(i));
            let vf = vcvtq_f64_s64(vi);
            let out = if use_fma {
                vfmaq_f64(vmulq_f64(vf, r_lo_f), vf, r_hi_f)
            } else if q < 0 {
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
        convert_i64_scaled_f64_scalar(&ints[i..n], q, &mut dst[i..n]);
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
        convert_i64_scaled_f64_scalar(&ints[i..n], q, &mut dst[i..n]);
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
        // SAFETY: `i + 4 <= n <= min(ints.len(), dst.len())` guarantees 4 `f32` elements in `dst`.
        unsafe {
            v128_store(dst.as_mut_ptr().add(i).cast::<v128>(), out);
        }
        i += 4;
    }
    let scale = POW10_F32[q.unsigned_abs() as usize];
    for (&v, slot) in ints[i..n].iter().zip(dst[i..n].iter_mut()) {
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

/// Check every adjacent timestamp, including the vector tail. The XOR/OR
/// reduction lets LLVM use packed 64-bit adds even on SSE2 and wasm simd128.
#[cfg(feature = "alloc")]
#[inline(always)]
fn constant_delta_inner(ts: &[i64], delta: i64) -> bool {
    let mut mismatch = 0;
    for (&a, &b) in ts.iter().zip(&ts[1..]) {
        mismatch |= a.wrapping_add(delta) ^ b;
    }
    mismatch == 0
}

#[cfg(feature = "alloc")]
pub(crate) fn constant_delta(ts: &[i64], delta: i64) -> bool {
    assert!(ts.len() >= 2);
    #[cfg(all(target_arch = "x86_64", not(target_os = "none")))]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(ts: &[i64], delta: i64) -> bool {
            constant_delta_inner(ts, delta)
        }
        if has_avx2() {
            // SAFETY: AVX2 checked above, all loads are slice bounded.
            return unsafe { avx2(ts, delta) };
        }
        #[target_feature(enable = "sse4.1")]
        unsafe fn sse41(ts: &[i64], delta: i64) -> bool {
            use core::arch::x86_64::*;
            let step = _mm_set1_epi64x(delta);
            let mut diff = _mm_setzero_si128();
            let mut pairs = ts[1..].chunks_exact(2);
            for (prev, next) in ts.chunks_exact(2).zip(&mut pairs) {
                // SAFETY: both slices have two complete i64 lanes.
                let (a, b) = unsafe {
                    (
                        _mm_loadu_si128(prev.as_ptr().cast()),
                        _mm_loadu_si128(next.as_ptr().cast()),
                    )
                };
                diff = _mm_or_si128(diff, _mm_xor_si128(_mm_add_epi64(a, step), b));
            }
            _mm_testz_si128(diff, diff) != 0
                && (pairs.remainder().is_empty()
                    || ts[ts.len() - 2].wrapping_add(delta) == ts[ts.len() - 1])
        }
        if x86_has!("sse2", "sse4.1") {
            // SAFETY: SSE2 and SSE4.1 checked, at least two timestamps.
            return unsafe { sse41(ts, delta) };
        }
    }
    constant_delta_inner(ts, delta)
}
