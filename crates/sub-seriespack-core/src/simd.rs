//! Explicit SIMD kernels for `sub-seriespack-core` (enabled via the opt-in `simd` feature,
//! with optional `avx512` sub-feature).
//!
//! All `unsafe` intrinsics are confined to this module with `#![deny(unsafe_op_in_unsafe_fn)]`
//! and zero external crate dependencies. Every kernel is 100% IEEE-754 `to_bits()` bit-exact
//! with its scalar counterpart and preserves `SSP1` v1 wire compatibility.
//!
//! Architecture design:
//! - Whole-block `#[target_feature(enable = "avx2")]` wrappers hoist runtime feature detection
//!   to ONE check per 1,024-sample block, eliminating inner-loop cross-feature ABI spills and
//!   `vzeroupper` penalties while keeping 256-bit YMM execution free of Skylake-SP ZMM
//!   frequency downclocking unless `--features avx512` is explicitly opted into.
//! - Hardware CRC-32C uses x86_64 SSE4.2 (`_mm_crc32_u64`) and AArch64 (`__crc32cd`).
//! - AArch64 NEON and compile-time WASM `simd128` (`-C target-feature=+simd128`, zero `std`)
//!   accelerate 2-wide `f64` and 4-wide `f32` decimal-to-float conversions.

#![cfg(feature = "simd")]

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
use crate::bits::{BitReader, BitWriter, SliceBitReader};
use crate::decimal::{POW10_F32, POW10_F64};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::decimal::{RECIP10_HI_F64, RECIP10_LO_F64};
#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
use crate::decimal::{
    compute_alpha_pair_f64, F64_MAX_EXACT_INT, L_BAR, MAX_DELTA_F64, POW10_I64, Q_BIAS, Q_MAX,
    Q_MIN,
};
#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
use crate::dexor::{read_suffix_fast, DeXorValueStateF64, EX_BYPASS_THRESHOLD, EX_MAX_EL_F64, EX_RHO};
#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
use crate::error::SeriesError;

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
    #[cfg(target_arch = "x86_64")]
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
/// Uses 3-way pipelined SSE4.2 + `pclmulqdq` recombination on x86_64 for buffers `>= 384 B`,
/// single-lane SSE4.2 for smaller buffers, and AArch64 `__crc32cd` on ARM64.
#[inline]
pub fn crc32c_update_hw(state: u32, data: &[u8]) -> Option<u32> {
    #[cfg(target_arch = "x86_64")]
    {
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

/// Whole-block AVX2(+FMA)-hoisted 4-stream vertical `f64` DeXOR decoder.
///
/// Decodes 4 independent channels of the same block in lockstep on one core, feeding 4
/// independent lane mantissas into a single `_mm256_fmadd_pd` (`vf * R_hi + vf * R_lo`)
/// to break the single-channel serial bit-offset dependency chain. Returns `None` if AVX2+FMA
/// is unavailable or `dsts` have fewer than 8 samples.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn try_decode_f64_4ch_simd(
    first_bits: [u64; 4],
    inps: [&mut crate::bits::SliceBitReader<'_>; 4],
    dsts: [&mut [f64]; 4],
) -> Option<Result<(), crate::error::SeriesError>> {
    #[cfg(target_arch = "x86_64")]
    {
        let n = dsts[0].len();
        if n >= 8
            && dsts[1].len() == n
            && dsts[2].len() == n
            && dsts[3].len() == n
            && has_avx2_fma()
        {
            // SAFETY: AVX2 + FMA verified by `has_avx2_fma()`, and all 4 slices have equal length.
            return Some(unsafe { decode_f64_4ch_avx2_fma(first_bits, inps, dsts) });
        }
    }
    let _ = (first_bits, inps, dsts);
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
    #[cfg(target_arch = "x86_64")]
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
pub(crate) fn try_encode_f64_block_simd<W: crate::bits::BitWriter>(
    state: &mut crate::dexor::DeXorValueStateF64,
    slice: &[f64],
    out: &mut W,
) -> Option<Result<(), crate::error::SeriesError>> {
    #[cfg(target_arch = "x86_64")]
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
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if has_avx512_dq_vl() {
            // SAFETY: AVX-512F + AVX-512DQ + AVX-512VL verified by `has_avx512_dq_vl()`.
            return unsafe { batch_exact_int_at_q_f64_avx512(vals, q, out_ints) };
        }
    }
    #[cfg(target_arch = "x86_64")]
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
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        if dst.len() >= 16 && has_avx512_dq_vl() {
            // SAFETY: AVX-512F + AVX-512DQ + AVX-512VL verified by `has_avx512_dq_vl()`.
            return unsafe { fill_arithmetic_i64_avx512(dst, prev_ts, delta) };
        }
    }
    #[cfg(target_arch = "x86_64")]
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
fn has_sse42_pclmulqdq() -> bool {
    #[cfg(all(target_feature = "sse4.2", target_feature = "pclmulqdq"))]
    {
        true
    }
    #[cfg(all(
        not(all(target_feature = "sse4.2", target_feature = "pclmulqdq")),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("sse4.2")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
    }
    #[cfg(all(
        not(all(target_feature = "sse4.2", target_feature = "pclmulqdq")),
        not(feature = "std")
    ))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        true
    }
    #[cfg(all(
        not(all(target_feature = "avx2", target_feature = "fma")),
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(all(
        not(all(target_feature = "avx2", target_feature = "fma")),
        not(feature = "std")
    ))]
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
// Whole-block hoisted AVX2+FMA decode & encode (x86_64, zero vdivpd/vdivsd!)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn div_pow10_sd_fma(v: f64, r_hi: f64, r_lo: f64) -> f64 {
    use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_mul_sd, _mm_set_sd};
    let vv = _mm_set_sd(v);
    let vh = _mm_set_sd(r_hi);
    let vl = _mm_set_sd(r_lo);
    _mm_cvtsd_f64(_mm_fmadd_sd(vv, vh, _mm_mul_sd(vv, vl)))
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[derive(Clone, Copy)]
struct VerticalLaneF64 {
    last_val: f64,
    prev_alpha_sign: i8,
    prev_alpha_scaled: i64,
    prev_q: i8,
    prev_delta: u8,
    alpha_valid: bool,
    ex_el: u8,
    ex_streak: u8,
    c10_width: u8,
    c10_total_bits: u8,
    c10_need_bits: u8,
    c10_limit: u64,
    c10_scale: f64,
    c10_r_hi: f64,
    c10_r_lo: f64,
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
impl VerticalLaneF64 {
    #[inline(always)]
    fn new(first_bits: u64) -> Self {
        Self {
            last_val: f64::from_bits(first_bits),
            prev_alpha_sign: 0,
            prev_alpha_scaled: 0,
            prev_q: 0,
            prev_delta: 0,
            alpha_valid: false,
            ex_el: 1,
            ex_streak: 0,
            c10_width: 0,
            c10_total_bits: 2,
            c10_need_bits: 13,
            c10_limit: 1,
            c10_scale: 1.0,
            c10_r_hi: RECIP10_HI_F64[0],
            c10_r_lo: RECIP10_LO_F64[0],
        }
    }
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_vertical_lane_cold_avx2_fma(
    st: &mut VerticalLaneF64,
    peek: u64,
    inp: &mut SliceBitReader<'_>,
    lane_hi: &mut f64,
    lane_lo: &mut f64,
    scales_dirty: &mut bool,
) -> Result<f64, SeriesError> {
    let prev_bits = st.last_val.to_bits();
    let ones = (!peek).leading_zeros();

    if ones == 2 {
        inp.consume(7)?;
        let delta = ((peek >> 57) & 0xF) as u8;
        if delta > MAX_DELTA_F64 {
            return Err(SeriesError::CorruptedStream("invalid DeXOR F64 delta"));
        }
        let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(prev_bits, st.prev_q, delta);
        let beta = read_suffix_fast(alpha_sign, delta, inp)?;
        let v_int = alpha_scaled
            .checked_add(beta)
            .ok_or(SeriesError::CorruptedStream("DeXOR mantissa overflow"))?;
        if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
            return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
        }
        st.prev_delta = delta;
        st.prev_alpha_sign = alpha_sign;
        st.prev_alpha_scaled = alpha_scaled;
        st.alpha_valid = true;
        st.c10_width = L_BAR[delta as usize];
        st.c10_total_bits = if delta == 0 {
            2
        } else if alpha_sign == 0 {
            st.c10_width + 3
        } else {
            st.c10_width + 2
        };
        st.c10_need_bits = st.c10_total_bits.max(13);
        st.c10_limit = POW10_I64[delta as usize] as u64;

        let val = if st.prev_q < 0 {
            // SAFETY: AVX2 + FMA enabled on enclosing function.
            unsafe { div_pow10_sd_fma(v_int as f64, st.c10_r_hi, st.c10_r_lo) }
        } else if st.prev_q > 0 {
            (v_int as f64) * st.c10_scale
        } else {
            v_int as f64
        };
        st.last_val = val;
        Ok(val)
    } else if ones == 3 {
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
        st.prev_q = q;
        st.prev_delta = delta;
        st.prev_alpha_sign = alpha_sign;
        st.prev_alpha_scaled = alpha_scaled;
        st.alpha_valid = true;
        st.c10_width = L_BAR[delta as usize];
        st.c10_total_bits = if delta == 0 {
            2
        } else if alpha_sign == 0 {
            st.c10_width + 3
        } else {
            st.c10_width + 2
        };
        st.c10_need_bits = st.c10_total_bits.max(13);
        st.c10_limit = POW10_I64[delta as usize] as u64;
        let q_abs = q.unsigned_abs() as usize;
        st.c10_scale = POW10_F64[q_abs];
        st.c10_r_hi = RECIP10_HI_F64[q_abs];
        st.c10_r_lo = RECIP10_LO_F64[q_abs];
        if q < 0 {
            *lane_hi = st.c10_r_hi;
            *lane_lo = st.c10_r_lo;
        } else if q > 0 {
            *lane_hi = st.c10_scale;
            *lane_lo = 0.0;
        } else {
            *lane_hi = 1.0;
            *lane_lo = 0.0;
        }
        *scales_dirty = true;

        let val = if q < 0 {
            // SAFETY: AVX2 + FMA enabled on enclosing function.
            unsafe { div_pow10_sd_fma(v_int as f64, st.c10_r_hi, st.c10_r_lo) }
        } else if q > 0 {
            (v_int as f64) * st.c10_scale
        } else {
            v_int as f64
        };
        st.last_val = val;
        Ok(val)
    } else {
        inp.consume(4)?;
        let max_code = (1u64 << st.ex_el) - 1;
        let code = inp.read_bits(st.ex_el)?;
        let v_bits = if code == max_code {
            let raw = inp.read_bits(64)?;
            if st.ex_el < EX_MAX_EL_F64 {
                st.ex_el += 1;
            }
            st.ex_streak = 0;
            raw
        } else {
            let limit = (1i32 << (st.ex_el - 1)) - 1;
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
            if st.ex_el > 1 && es.abs() < (1i32 << (st.ex_el - 2)) {
                st.ex_streak += 1;
                if st.ex_streak > EX_RHO {
                    st.ex_el -= 1;
                    st.ex_streak = 0;
                }
            } else {
                st.ex_streak = 0;
            }
            (sign << 63) | ((new_exp as u64) << 52) | frac
        };
        st.alpha_valid = false;
        st.c10_need_bits = 13;
        let val = f64::from_bits(v_bits);
        st.last_val = val;
        Ok(val)
    }
}

/// 4-stream vertical AVX2+FMA `f64` DeXOR decoder advancing 4 independent channel bitstreams
/// in lockstep on one core, packing up to 4 Case-10 mantissas per row into one branchless
/// `_mm256_fmadd_pd(vf, vr_hi, _mm256_mul_pd(vf, vr_lo))` (handles mixed `q < 0`, `q == 0`,
/// and `q > 0` across all 4 channels simultaneously with zero divisions).
#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_f64_4ch_avx2_fma(
    first_bits: [u64; 4],
    inps: [&mut SliceBitReader<'_>; 4],
    dsts: [&mut [f64]; 4],
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_set_epi64x, _mm256_set_pd, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let n = dsts[0].len();
    if n == 0 {
        return Ok(());
    }
    let mut st = [
        VerticalLaneF64::new(first_bits[0]),
        VerticalLaneF64::new(first_bits[1]),
        VerticalLaneF64::new(first_bits[2]),
        VerticalLaneF64::new(first_bits[3]),
    ];
    for l in 0..4 {
        dsts[l][0] = st[l].last_val;
    }
    if n == 1 {
        return Ok(());
    }

    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
    let magic_f = _mm256_set1_pd(MAGIC_BIAS_F64);
    let mut lane_hi = [1.0f64; 4];
    let mut lane_lo = [0.0f64; 4];
    let mut vr_hi = _mm256_set1_pd(1.0);
    let mut vr_lo = _mm256_set1_pd(0.0);

    let [inp0, inp1, inp2, inp3] = inps;
    let [dst0, dst1, dst2, dst3] = dsts;

    let mut idx = 1usize;
    let mut v_ints = [0i64; 4];
    let mut out4 = [0.0f64; 4];

    while idx < n {
        let p0 = inp0.peek_u64(st[0].c10_need_bits);
        let p1 = inp1.peek_u64(st[1].c10_need_bits);
        let p2 = inp2.peek_u64(st[2].c10_need_bits);
        let p3 = inp3.peek_u64(st[3].c10_need_bits);

        // Lockstep Case 0 burst: when all 4 channels start with `0` bits, burst-fill all 4!
        if ((p0 | p1 | p2 | p3) as i64) >= 0 {
            let z0 = (p0.leading_zeros() as usize)
                .min(inp0.acc_bits() as usize)
                .min(inp0.bits_remaining() as usize);
            let z1 = (p1.leading_zeros() as usize)
                .min(inp1.acc_bits() as usize)
                .min(inp1.bits_remaining() as usize);
            let z2 = (p2.leading_zeros() as usize)
                .min(inp2.acc_bits() as usize)
                .min(inp2.bits_remaining() as usize);
            let z3 = (p3.leading_zeros() as usize)
                .min(inp3.acc_bits() as usize)
                .min(inp3.bits_remaining() as usize);
            let zeros = z0.min(z1).min(z2).min(z3).min(n - idx);
            if zeros == 0 {
                return Err(SeriesError::UnexpectedEof);
            }
            if zeros == 64 {
                inp0.consume(64)?;
                inp1.consume(64)?;
                inp2.consume(64)?;
                inp3.consume(64)?;
            } else {
                let zb = zeros as u8;
                inp0.consume_buffered(zb);
                inp1.consume_buffered(zb);
                inp2.consume_buffered(zb);
                inp3.consume_buffered(zb);
            }
            dst0[idx..idx + zeros].fill(st[0].last_val);
            dst1[idx..idx + zeros].fill(st[1].last_val);
            dst2[idx..idx + zeros].fill(st[2].last_val);
            dst3[idx..idx + zeros].fill(st[3].last_val);
            idx += zeros;
            continue;
        }

        let mut conv_mask = 0u8;
        let mut scales_dirty = false;

        macro_rules! step_lane {
            ($l:expr, $p:expr, $inp:expr, $dst:expr) => {{
                let s = &mut st[$l];
                if ($p as i64) >= 0 {
                    $inp.consume(1)?;
                    $dst[idx] = s.last_val;
                } else if ($p & 0x4000_0000_0000_0000) == 0 {
                    if !s.alpha_valid {
                        return Err(SeriesError::CorruptedStream(
                            "DeXOR case 10 without valid cached prefix",
                        ));
                    }
                    $inp.consume(s.c10_total_bits)?;
                    let beta = if s.prev_delta == 0 {
                        0i64
                    } else if s.prev_alpha_sign == 0 {
                        let neg = (($p >> 61) & 1) != 0;
                        let mag = ($p << 3) >> (64 - s.c10_width);
                        if mag >= s.c10_limit {
                            return Err(SeriesError::CorruptedStream(
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if neg { -(mag as i64) } else { mag as i64 }
                    } else {
                        let mag = ($p << 2) >> (64 - s.c10_width);
                        if mag >= s.c10_limit {
                            return Err(SeriesError::CorruptedStream(
                                "DeXOR suffix exceeds 10^delta",
                            ));
                        }
                        if s.prev_alpha_sign < 0 {
                            -(mag as i64)
                        } else {
                            mag as i64
                        }
                    };
                    let vi = s.prev_alpha_scaled + beta;
                    if vi.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                        return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
                    }
                    if fits_magic_bias_i64(vi) {
                        v_ints[$l] = vi;
                        conv_mask |= 1u8 << $l;
                    } else {
                        let val = if s.prev_q < 0 {
                            // SAFETY: AVX2 + FMA enabled on enclosing function.
                            unsafe { div_pow10_sd_fma(vi as f64, s.c10_r_hi, s.c10_r_lo) }
                        } else if s.prev_q > 0 {
                            (vi as f64) * s.c10_scale
                        } else {
                            vi as f64
                        };
                        $dst[idx] = val;
                        s.last_val = val;
                    }
                } else {
                    // SAFETY: AVX2 + FMA enabled on enclosing function.
                    let val = unsafe {
                        decode_vertical_lane_cold_avx2_fma(
                            s,
                            $p,
                            $inp,
                            &mut lane_hi[$l],
                            &mut lane_lo[$l],
                            &mut scales_dirty,
                        )
                    }?;
                    $dst[idx] = val;
                }
            }};
        }

        step_lane!(0, p0, inp0, dst0);
        step_lane!(1, p1, inp1, dst1);
        step_lane!(2, p2, inp2, dst2);
        step_lane!(3, p3, inp3, dst3);

        if conv_mask != 0 {
            let vi = _mm256_set_epi64x(v_ints[3], v_ints[2], v_ints[1], v_ints[0]);
            let vf = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(vi, magic_i)), magic_f);
            let out = _mm256_fmadd_pd(vf, vr_hi, _mm256_mul_pd(vf, vr_lo));
            // SAFETY: `out4` is a local `[f64; 4]`.
            unsafe {
                _mm256_storeu_pd(out4.as_mut_ptr(), out);
            }
            if (conv_mask & 1) != 0 {
                dst0[idx] = out4[0];
                st[0].last_val = out4[0];
            }
            if (conv_mask & 2) != 0 {
                dst1[idx] = out4[1];
                st[1].last_val = out4[1];
            }
            if (conv_mask & 4) != 0 {
                dst2[idx] = out4[2];
                st[2].last_val = out4[2];
            }
            if (conv_mask & 8) != 0 {
                dst3[idx] = out4[3];
                st[3].last_val = out4[3];
            }
        }

        if scales_dirty {
            vr_hi = _mm256_set_pd(lane_hi[3], lane_hi[2], lane_hi[1], lane_hi[0]);
            vr_lo = _mm256_set_pd(lane_lo[3], lane_lo[2], lane_lo[1], lane_lo[0]);
        }

        idx += 1;
    }

    inp0.check_eof()?;
    inp1.check_eof()?;
    inp2.check_eof()?;
    inp3.check_eof()?;
    Ok(())
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn decode_f64_block_avx2_fma(
    first_bits: u64,
    inp: &mut SliceBitReader<'_>,
    dst: &mut [f64],
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_mul_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_set_epi64x, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let n = dst.len();
    if n == 0 {
        return Ok(());
    }
    let mut last_val = f64::from_bits(first_bits);
    dst[0] = last_val;
    if n == 1 {
        return Ok(());
    }

    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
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
    let mut c10_need_bits = 13u8;
    let mut c10_limit = 1u64;
    let mut c10_scale = 1.0f64;
    let mut c10_r_hi = RECIP10_HI_F64[0];
    let mut c10_r_lo = RECIP10_LO_F64[0];
    let mut c10_scale_v = _mm256_set1_pd(1.0);
    let mut c10_r_hi_v = _mm256_set1_pd(c10_r_hi);
    let mut c10_r_lo_v = _mm256_set1_pd(c10_r_lo);

    let mut idx = 1usize;
    while idx < n {
        let peek = inp.peek_u64(c10_need_bits);

        // Case 0: exact bit repeat — burst-fill consecutive 0 bits with zero arithmetic!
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

        // Case 10: reuse (prev_q, prev_delta, prev_alpha) — bit 63 == 1, bit 62 == 0.
        if (peek & 0x4000_0000_0000_0000) == 0 {
            if !alpha_valid {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR case 10 without valid cached prefix",
                ));
            }

            // Fast in-register 4-wide AVX2+FMA Case-10 burst (zero vdivpd!).
            if idx + 4 <= n && prev_delta > 0 && prev_alpha_sign != 0 {
                let mut v_ints = [0i64; 4];
                let mut k = 0usize;
                let mut cur_peek = peek;
                while k < 4 {
                    if (cur_peek as i64) >= 0 || (cur_peek & 0x4000_0000_0000_0000) != 0 {
                        break;
                    }
                    inp.consume(c10_total_bits)?;
                    let mag = (cur_peek << 2) >> (64 - c10_width);
                    if mag >= c10_limit {
                        return Err(SeriesError::CorruptedStream(
                            "DeXOR suffix exceeds 10^delta",
                        ));
                    }
                    let beta = if prev_alpha_sign < 0 {
                        -(mag as i64)
                    } else {
                        mag as i64
                    };
                    let vi = prev_alpha_scaled + beta;
                    if vi.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                        return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
                    }
                    v_ints[k] = vi;
                    k += 1;
                    if k < 4 {
                        cur_peek = inp.peek_u64(c10_need_bits);
                    }
                }

                if k == 4
                    && fits_magic_bias_i64(v_ints[0])
                    && fits_magic_bias_i64(v_ints[1])
                    && fits_magic_bias_i64(v_ints[2])
                    && fits_magic_bias_i64(v_ints[3])
                {
                    let vi = _mm256_set_epi64x(v_ints[3], v_ints[2], v_ints[1], v_ints[0]);
                    let vf =
                        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(vi, magic_i)), magic_f);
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
                    last_val = dst[idx + 3];
                    idx += 4;
                    continue;
                }

                // Short 1..3 Case-10 run (or rare |v_int| >= 2^51): emit directly with scalar FMA.
                if prev_q < 0 {
                    for &vi in &v_ints[..k] {
                        // SAFETY: AVX2 + FMA enabled on enclosing function.
                        let val = unsafe { div_pow10_sd_fma(vi as f64, c10_r_hi, c10_r_lo) };
                        dst[idx] = val;
                        last_val = val;
                        idx += 1;
                    }
                } else if prev_q > 0 {
                    for &vi in &v_ints[..k] {
                        let val = (vi as f64) * c10_scale;
                        dst[idx] = val;
                        last_val = val;
                        idx += 1;
                    }
                } else {
                    for &vi in &v_ints[..k] {
                        let val = vi as f64;
                        dst[idx] = val;
                        last_val = val;
                        idx += 1;
                    }
                }
                continue;
            }

            // Single-lane Case 10 (tail < 4 samples, delta == 0, or alpha_sign == 0).
            inp.consume(c10_total_bits)?;
            let beta = if prev_delta == 0 {
                0i64
            } else if prev_alpha_sign == 0 {
                let neg = ((peek >> 61) & 1) != 0;
                let mag = (peek << 3) >> (64 - c10_width);
                if mag >= c10_limit {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR suffix exceeds 10^delta",
                    ));
                }
                if neg { -(mag as i64) } else { mag as i64 }
            } else {
                let mag = (peek << 2) >> (64 - c10_width);
                if mag >= c10_limit {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR suffix exceeds 10^delta",
                    ));
                }
                if prev_alpha_sign < 0 {
                    -(mag as i64)
                } else {
                    mag as i64
                }
            };
            let v_int = prev_alpha_scaled + beta;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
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
            last_val = val;
            idx += 1;
            continue;
        }

        // Cold transition cases (110 / 1110 / 1111): materialize prev_bits lazily.
        let prev_bits = last_val.to_bits();
        let ones = (!peek).leading_zeros();

        if ones == 2 {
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
            prev_delta = delta;
            prev_alpha_sign = alpha_sign;
            prev_alpha_scaled = alpha_scaled;
            alpha_valid = true;
            c10_width = L_BAR[delta as usize];
            c10_total_bits = if delta == 0 {
                2
            } else if alpha_sign == 0 {
                c10_width + 3
            } else {
                c10_width + 2
            };
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = POW10_I64[delta as usize] as u64;

            let val = if prev_q < 0 {
                // SAFETY: AVX2 + FMA enabled on enclosing function.
                unsafe { div_pow10_sd_fma(v_int as f64, c10_r_hi, c10_r_lo) }
            } else if prev_q > 0 {
                (v_int as f64) * c10_scale
            } else {
                v_int as f64
            };
            dst[idx] = val;
            last_val = val;
            idx += 1;
        } else if ones == 3 {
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
            prev_delta = delta;
            prev_alpha_sign = alpha_sign;
            prev_alpha_scaled = alpha_scaled;
            alpha_valid = true;
            c10_width = L_BAR[delta as usize];
            c10_total_bits = if delta == 0 {
                2
            } else if alpha_sign == 0 {
                c10_width + 3
            } else {
                c10_width + 2
            };
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = POW10_I64[delta as usize] as u64;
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
            last_val = val;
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
            alpha_valid = false;
            c10_need_bits = 13;
            last_val = f64::from_bits(v_bits);
            dst[idx] = last_val;
            idx += 1;
        }
    }

    inp.check_eof()
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn encode_f64_block_avx2_fma<W: BitWriter>(
    state: &mut DeXorValueStateF64,
    slice: &[f64],
    out: &mut W,
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_cmpeq_epi64, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64, _mm256_sub_pd,
        __m256i, _CMP_LT_OQ,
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
        // Bypass AVX2 decimal pre-conversion immediately during sustained high-precision
        // exception runs so `high_precision_dp16` incurs zero float-scaling overhead.
        if state.ex_run() >= EX_BYPASS_THRESHOLD {
            for &v in &slice[i..i + 4] {
                state.encode_next(v, out)?;
            }
            i += 4;
            continue;
        }

        // SAFETY: `i + 4 <= n == slice.len()` guarantees 4 valid `f64` elements.
        let v = unsafe { _mm256_loadu_pd(slice.as_ptr().add(i)) };
        let prev_v = _mm256_set1_epi64x(state.prev_bits() as i64);
        let eq_prev = _mm256_cmpeq_epi64(_mm256_castpd_si256(v), prev_v);
        if _mm256_movemask_pd(_mm256_castsi256_pd(eq_prev)) == 0xF {
            // All 4 consecutive samples are exact IEEE-754 repeats of prev_bits!
            out.write_bits(0, 4)?;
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

        for (k, &vi_k) in v_ints.iter().enumerate() {
            let val = slice[i + k];
            if state.prev_q() == q_batch && ((valid_mask >> k) & 1) != 0 {
                state.encode_next_precomputed(val, vi_k, out)?;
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

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn decode_f64_block_avx2(
    first_bits: u64,
    inp: &mut SliceBitReader<'_>,
    dst: &mut [f64],
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_div_pd, _mm256_mul_pd, _mm256_set1_epi64x,
        _mm256_set1_pd, _mm256_set_epi64x, _mm256_storeu_pd, _mm256_sub_pd,
    };

    let n = dst.len();
    if n == 0 {
        return Ok(());
    }
    let mut last_val = f64::from_bits(first_bits);
    dst[0] = last_val;
    if n == 1 {
        return Ok(());
    }

    let magic_i = _mm256_set1_epi64x(MAGIC_BIAS_I64);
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
    let mut c10_need_bits = 13u8;
    let mut c10_limit = 1u64;
    let mut c10_scale = 1.0f64;
    let mut c10_scale_v = _mm256_set1_pd(1.0);

    let mut idx = 1usize;
    while idx < n {
        let peek = inp.peek_u64(c10_need_bits);

        // Case 0: exact bit repeat — burst-fill consecutive 0 bits with zero divisions!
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

        // Case 10: reuse (prev_q, prev_delta, prev_alpha) — bit 63 == 1, bit 62 == 0.
        if (peek & 0x4000_0000_0000_0000) == 0 {
            if !alpha_valid {
                return Err(SeriesError::CorruptedStream(
                    "DeXOR case 10 without valid cached prefix",
                ));
            }

            // Fast in-register 4-wide AVX2 Case-10 burst when steady (`delta > 0`, `alpha_sign != 0`).
            if idx + 4 <= n && prev_delta > 0 && prev_alpha_sign != 0 {
                let mut v_ints = [0i64; 4];
                let mut k = 0usize;
                let mut cur_peek = peek;
                while k < 4 {
                    if (cur_peek as i64) >= 0 || (cur_peek & 0x4000_0000_0000_0000) != 0 {
                        break;
                    }
                    inp.consume(c10_total_bits)?;
                    let mag = (cur_peek << 2) >> (64 - c10_width);
                    if mag >= c10_limit {
                        return Err(SeriesError::CorruptedStream(
                            "DeXOR suffix exceeds 10^delta",
                        ));
                    }
                    let beta = if prev_alpha_sign < 0 {
                        -(mag as i64)
                    } else {
                        mag as i64
                    };
                    let vi = prev_alpha_scaled + beta;
                    if vi.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                        return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
                    }
                    v_ints[k] = vi;
                    k += 1;
                    if k < 4 {
                        cur_peek = inp.peek_u64(c10_need_bits);
                    }
                }

                if k == 4
                    && fits_magic_bias_i64(v_ints[0])
                    && fits_magic_bias_i64(v_ints[1])
                    && fits_magic_bias_i64(v_ints[2])
                    && fits_magic_bias_i64(v_ints[3])
                {
                    let vi = _mm256_set_epi64x(v_ints[3], v_ints[2], v_ints[1], v_ints[0]);
                    let vf = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(vi, magic_i)), magic_f);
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
                    last_val = dst[idx + 3];
                    idx += 4;
                    continue;
                }

                // Short 1..3 Case-10 run (or rare |v_int| >= 2^51): emit directly with VEX scalar.
                if prev_q < 0 {
                    for &vi in &v_ints[..k] {
                        let val = (vi as f64) / c10_scale;
                        dst[idx] = val;
                        last_val = val;
                        idx += 1;
                    }
                } else if prev_q > 0 {
                    for &vi in &v_ints[..k] {
                        let val = (vi as f64) * c10_scale;
                        dst[idx] = val;
                        last_val = val;
                        idx += 1;
                    }
                } else {
                    for &vi in &v_ints[..k] {
                        let val = vi as f64;
                        dst[idx] = val;
                        last_val = val;
                        idx += 1;
                    }
                }
                continue;
            }

            // Single-lane Case 10 (tail < 4 samples, delta == 0, or alpha_sign == 0).
            inp.consume(c10_total_bits)?;
            let beta = if prev_delta == 0 {
                0i64
            } else if prev_alpha_sign == 0 {
                let neg = ((peek >> 61) & 1) != 0;
                let mag = (peek << 3) >> (64 - c10_width);
                if mag >= c10_limit {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR suffix exceeds 10^delta",
                    ));
                }
                if neg { -(mag as i64) } else { mag as i64 }
            } else {
                let mag = (peek << 2) >> (64 - c10_width);
                if mag >= c10_limit {
                    return Err(SeriesError::CorruptedStream(
                        "DeXOR suffix exceeds 10^delta",
                    ));
                }
                if prev_alpha_sign < 0 {
                    -(mag as i64)
                } else {
                    mag as i64
                }
            };
            let v_int = prev_alpha_scaled + beta;
            if v_int.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
                return Err(SeriesError::CorruptedStream("DeXOR mantissa out of range"));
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

        // Cold transition cases (110 / 1110 / 1111): materialize prev_bits lazily.
        let prev_bits = last_val.to_bits();
        let ones = (!peek).leading_zeros();

        if ones == 2 {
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
            prev_delta = delta;
            prev_alpha_sign = alpha_sign;
            prev_alpha_scaled = alpha_scaled;
            alpha_valid = true;
            c10_width = L_BAR[delta as usize];
            c10_total_bits = if delta == 0 {
                2
            } else if alpha_sign == 0 {
                c10_width + 3
            } else {
                c10_width + 2
            };
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = POW10_I64[delta as usize] as u64;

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
            prev_delta = delta;
            prev_alpha_sign = alpha_sign;
            prev_alpha_scaled = alpha_scaled;
            alpha_valid = true;
            c10_width = L_BAR[delta as usize];
            c10_total_bits = if delta == 0 {
                2
            } else if alpha_sign == 0 {
                c10_width + 3
            } else {
                c10_width + 2
            };
            c10_need_bits = c10_total_bits.max(13);
            c10_limit = POW10_I64[delta as usize] as u64;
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
            last_val = val;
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
            alpha_valid = false;
            c10_need_bits = 13;
            last_val = f64::from_bits(v_bits);
            dst[idx] = last_val;
            idx += 1;
        }
    }

    inp.check_eof()
}

#[cfg(all(feature = "alloc", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn encode_f64_block_avx2<W: BitWriter>(
    state: &mut DeXorValueStateF64,
    slice: &[f64],
    out: &mut W,
) -> Result<(), SeriesError> {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_cmpeq_epi64, _mm256_div_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64, _mm256_sub_pd,
        __m256i, _CMP_LT_OQ,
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
        // Bypass AVX2 decimal pre-conversion immediately during sustained high-precision
        // exception runs so `high_precision_dp16` incurs zero float-scaling overhead.
        if state.ex_run() >= EX_BYPASS_THRESHOLD {
            for &v in &slice[i..i + 4] {
                state.encode_next(v, out)?;
            }
            i += 4;
            continue;
        }

        // SAFETY: `i + 4 <= n == slice.len()` guarantees 4 valid `f64` elements.
        let v = unsafe { _mm256_loadu_pd(slice.as_ptr().add(i)) };
        let prev_v = _mm256_set1_epi64x(state.prev_bits() as i64);
        let eq_prev = _mm256_cmpeq_epi64(_mm256_castpd_si256(v), prev_v);
        if _mm256_movemask_pd(_mm256_castsi256_pd(eq_prev)) == 0xF {
            // All 4 consecutive samples are exact IEEE-754 repeats of prev_bits!
            out.write_bits(0, 4)?;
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

        for (k, &vi_k) in v_ints.iter().enumerate() {
            let val = slice[i + k];
            if state.prev_q() == q_batch && ((valid_mask >> k) & 1) != 0 {
                state.encode_next_precomputed(val, vi_k, out)?;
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

/// Shifts a 32-bit reflected CRC-32C state forward by `N` zero bytes using `pclmulqdq` +
/// `_mm_crc32_u64`, where `k = x^(8*N - 33) mod P_castagnoli(x)` in reflected bit order.
#[cfg(target_arch = "x86_64")]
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
#[cfg(target_arch = "x86_64")]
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
                    p.add(LONG_LANE + off).cast::<u64>().read_unaligned().to_le(),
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
#[target_feature(enable = "avx2,fma")]
unsafe fn convert_i64_scaled_f64_avx2_fma(ints: &[i64], q: i8, dst: &mut [f64]) {
    use core::arch::x86_64::{
        _mm256_add_epi64, _mm256_castsi256_pd, _mm256_fmadd_pd, _mm256_loadu_si256, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_pd, _mm256_sub_pd, __m256i,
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
        convert_i64_scaled_f64_scalar(&ints[i..n], q, &mut dst[i..n]);
    }
}

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn batch_exact_int_at_q_f64_avx2_fma(
    vals: &[f64; 8],
    q: i8,
    out_ints: &mut [i64; 8],
) -> u8 {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_and_pd, _mm256_castpd_si256, _mm256_castsi256_pd, _mm256_cmp_pd,
        _mm256_cmpeq_epi64, _mm256_fmadd_pd, _mm256_loadu_pd, _mm256_movemask_pd, _mm256_mul_pd,
        _mm256_set1_epi64x, _mm256_set1_pd, _mm256_storeu_si256, _mm256_sub_epi64, _mm256_sub_pd,
        __m256i, _CMP_LT_OQ,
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

#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn batch_exact_int_at_q_f64_avx512(vals: &[f64; 8], q: i8, out_ints: &mut [i64; 8]) -> u8 {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_castpd_si512, _mm512_castsi512_pd, _mm512_cmpeq_epi64_mask,
        _mm512_cmp_pd_mask, _mm512_cvtepi64_pd, _mm512_cvtpd_epi64, _mm512_div_pd, _mm512_fmadd_pd,
        _mm512_loadu_pd, _mm512_mul_pd, _mm512_set1_epi64, _mm512_set1_pd, _mm512_storeu_si512,
        _CMP_LT_OQ,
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
