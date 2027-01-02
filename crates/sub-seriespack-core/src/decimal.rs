//! Pure-`core` `#![no_std]` IEEE-754 decimal scaling helpers and exact power-of-10 LUTs.
//!
//! Avoids `std` / `libm` completely so `sub-seriespack-core --no-default-features` compiles
//! cleanly on bare-metal microcontroller targets (`x86_64-unknown-none`, Cortex-M, RISC-V).

/// Minimum supported DeXOR tail coordinate `q` (`10^-20`).
pub const Q_MIN: i8 = -20;
/// Maximum supported DeXOR tail coordinate `q` (`10^11`).
pub const Q_MAX: i8 = 11;
/// Bias added to `q` to encode as a 5-bit unsigned integer (`0..=31`).
pub const Q_BIAS: i8 = 20;

/// Maximum `delta = o - q` in F64 DeXOR mode (`0..=15`, 4-bit field).
pub const MAX_DELTA_F64: u8 = 15;
/// Maximum `delta = o - q` in F32 DeXOR mode (`0..=7`, 4-bit field).
pub const MAX_DELTA_F32: u8 = 7;

/// Fixed suffix bit width `ceil(log2(10^delta))` for `delta in 0..=15` (`arxiv:2601.00695`, Lemma 4).
pub const L_BAR: [u8; 16] = [0, 4, 7, 10, 14, 17, 20, 24, 27, 30, 34, 37, 40, 44, 47, 50];

/// Exact powers of 10 in `i64` for `0..=18`.
pub const POW10_I64: [i64; 19] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
];

/// Exact IEEE-754 `f64` powers of 10 for `10^0..=10^22` (all 23 are exact in `f64`).
pub const POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// High 53-bit IEEE-754 `f64` reciprocals `RN(1 / 10^k)` for `k in 0..=22`.
///
/// Paired with [`RECIP10_LO_F64`] (`106`-bit double-double accuracy), `fma(v, hi[k], v * lo[k])`
/// is 100% bit-exact identical to `v / POW10_F64[k]` for every exact integer `|v| < 2^53` and
/// every `k in 1..=20` (no integer divided by odd `5^k` can land on an IEEE-754 half-ULP
/// midpoint, and `106` bits beats `53 + log2(5^20) < 100` bits with wide margin).
pub const RECIP10_HI_F64: [f64; 23] = [
    f64::from_bits(0x3FF0_0000_0000_0000), // 1e0
    f64::from_bits(0x3FB9_9999_9999_999A), // 1e-1
    f64::from_bits(0x3F84_7AE1_47AE_147B), // 1e-2
    f64::from_bits(0x3F50_624D_D2F1_A9FC), // 1e-3
    f64::from_bits(0x3F1A_36E2_EB1C_432D), // 1e-4
    f64::from_bits(0x3EE4_F8B5_88E3_68F1), // 1e-5
    f64::from_bits(0x3EB0_C6F7_A0B5_ED8D), // 1e-6
    f64::from_bits(0x3E7A_D7F2_9ABC_AF48), // 1e-7
    f64::from_bits(0x3E45_798E_E230_8C3A), // 1e-8
    f64::from_bits(0x3E11_2E0B_E826_D695), // 1e-9
    f64::from_bits(0x3DDB_7CDF_D9D7_BDBB), // 1e-10
    f64::from_bits(0x3DA5_FD7F_E179_6495), // 1e-11
    f64::from_bits(0x3D71_9799_812D_EA11), // 1e-12
    f64::from_bits(0x3D3C_25C2_6849_7682), // 1e-13
    f64::from_bits(0x3D06_849B_86A1_2B9B), // 1e-14
    f64::from_bits(0x3CD2_03AF_9EE7_5616), // 1e-15
    f64::from_bits(0x3C9C_D2B2_97D8_89BC), // 1e-16
    f64::from_bits(0x3C67_0EF5_4646_D497), // 1e-17
    f64::from_bits(0x3C32_725D_D1D2_43AC), // 1e-18
    f64::from_bits(0x3BFD_83C9_4FB6_D2AC), // 1e-19
    f64::from_bits(0x3BC7_9CA1_0C92_4223), // 1e-20
    f64::from_bits(0x3B92_E3B4_0A0E_9B4F), // 1e-21
    f64::from_bits(0x3B5E_3920_1017_5EE6), // 1e-22
];

/// Low 53-bit correction terms `RN((1 - RECIP10_HI_F64[k] * 10^k) / 10^k)` for `k in 0..=22`.
pub const RECIP10_LO_F64: [f64; 23] = [
    f64::from_bits(0x0000_0000_0000_0000), // 1e0
    f64::from_bits(0xBC59_9999_9999_999A), // 1e-1
    f64::from_bits(0xBC0E_B851_EB85_1EB8), // 1e-2
    f64::from_bits(0xBBD8_9374_BC6A_7EFA), // 1e-3
    f64::from_bits(0xBBB6_A161_E4F7_65FE), // 1e-4
    f64::from_bits(0xBB8E_E781_83F9_1E64), // 1e-5
    f64::from_bits(0x3B4B_5A63_F9A4_9C2C), // 1e-6
    f64::from_bits(0x3B15_E1E9_9483_B023), // 1e-7
    f64::from_bits(0xBAD0_3023_DF2D_4C94), // 1e-8
    f64::from_bits(0xBAB3_4674_BFAB_B83B), // 1e-9
    f64::from_bits(0xBA72_0A54_65DF_8D2C), // 1e-10
    f64::from_bits(0x3A47_F7BC_7B4D_28AA), // 1e-11
    f64::from_bits(0x39F9_7F27_F0F6_E886), // 1e-12
    f64::from_bits(0xB9CE_CD79_A5A0_DF95), // 1e-13
    f64::from_bits(0x394E_A709_0983_3DE7), // 1e-14
    f64::from_bits(0xB979_3783_1647_F5A0), // 1e-15
    f64::from_bits(0x3925_B4C2_EBE6_8799), // 1e-16
    f64::from_bits(0xB90D_B7B2_080A_3029), // 1e-17
    f64::from_bits(0xB8D7_C628_066E_8CEE), // 1e-18
    f64::from_bits(0x388A_52B3_1E9E_3D07), // 1e-19
    f64::from_bits(0x3867_5447_A5D8_E536), // 1e-20
    f64::from_bits(0x383F_769F_B7E0_B75E), // 1e-21
    f64::from_bits(0xB7FA_7566_D9CB_A769), // 1e-22
];

/// Exact IEEE-754 `f32` powers of 10 for `10^0..=10^10` (all 11 are exact in `f32`).
pub const POW10_F32: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];

/// Maximum exact integer magnitude in `f64` (`2^53`).
pub const F64_MAX_EXACT_INT: i64 = 1i64 << 53;
/// Maximum exact integer magnitude in `f32` (`2^24`).
pub const F32_MAX_EXACT_INT: i64 = 1i64 << 24;

/// Upper bound (`2^52`) beyond which `round_to_i64_f64` stops searching smaller `q`.
pub(crate) const MAX_SCALED_INT_F64: f64 = 4_503_599_627_370_496.0;

/// Tolerance for near-integer detection during tail coordinate search (`arxiv:2601.00695`).
pub const INT_TOL_F64: f64 = 1e-6;
/// Tolerance for `f32` tail coordinate search.
pub const INT_TOL_F32: f64 = 1e-5;
/// Tight tolerance for `trunc_near` prefix extraction (corrects `0.29 * 100.0 = 28.999999999999996`).
const TRUNC_NEAR_EPS: f64 = 1e-9;

/// Pure-`core` absolute value for `f64`.
#[inline(always)]
pub const fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

/// Pure-`core` absolute value for `f32`.
#[inline(always)]
pub const fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

/// Returns `true` if `x` is a subnormal `f64`.
#[inline(always)]
pub const fn is_subnormal_f64(x: f64) -> bool {
    let b = x.to_bits();
    ((b >> 52) & 0x7FF) == 0 && (b & 0x000F_FFFF_FFFF_FFFF) != 0
}

/// Returns `true` if `x` is a subnormal `f32`.
#[inline(always)]
pub const fn is_subnormal_f32(x: f32) -> bool {
    let b = x.to_bits();
    ((b >> 23) & 0xFF) == 0 && (b & 0x007F_FFFF) != 0
}

/// Pure-`core` IEEE-754 truncation toward zero for `f64`.
#[inline(always)]
pub const fn trunc_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    if exp < 0 {
        return f64::from_bits(bits & 0x8000_0000_0000_0000);
    }
    if exp >= 52 {
        return x;
    }
    let frac_mask = (1u64 << (52 - exp)) - 1;
    f64::from_bits(bits & !frac_mask)
}

/// Exact Granlund-Montgomery `(multiplier, shift)` pairs for `div_pow10_u64(x, exp)`
/// (`(x >> exp) / 5^exp`) for `exp in 0..=15` and all `x < 2^54`.
///
/// Replaces 35–95 cycle runtime `idivq` instructions with a single pipelined `u128` multiply-high.
const POW10_DIV_MAGIC: [(u64, u8); 16] = [
    (0, 0),                      // 10^0
    (0xCCCC_CCCC_CCCC_CCCD, 2),  // 10^1  (5^1 = 5)
    (0xA3D7_0A3D_70A3_D70B, 4),  // 10^2  (5^2 = 25)
    (0x8312_6E97_8D4F_DF3C, 6),  // 10^3  (5^3 = 125)
    (0xD1B7_1758_E219_652C, 9),  // 10^4  (5^4 = 625)
    (0xA7C5_AC47_1B47_8424, 11), // 10^5  (5^5 = 3125)
    (0x8637_BD05_AF6C_69B6, 13), // 10^6  (5^6 = 15625)
    (0xD6BF_94D5_E57A_42BD, 16), // 10^7  (5^7 = 78125)
    (0xABCC_7711_8461_CEFD, 18), // 10^8  (5^8 = 390625)
    (0x8970_5F41_36B4_A598, 20), // 10^9  (5^9 = 1953125)
    (0xDBE6_FECE_BDED_D5BF, 23), // 10^10 (5^10 = 9765625)
    (0xAFEB_FF0B_CB24_AAFF, 25), // 10^11 (5^11 = 48828125)
    (0x8CBC_CC09_6F50_88CC, 27), // 10^12 (5^12 = 244140625)
    (0xE12E_1342_4BB4_0E14, 30), // 10^13 (5^13 = 1220703125)
    (0xB424_DC35_095C_D810, 32), // 10^14 (5^14 = 6103515625)
    (0x901D_7CF7_3AB0_ACDA, 34), // 10^15 (5^15 = 30517578125)
];

/// Exact division `x / 10^exp` for `x < 2^54` and `exp in 0..=15` without hardware `div`.
#[inline(always)]
pub(crate) fn div_pow10_u64(x: u64, exp: usize) -> u64 {
    debug_assert!(exp < POW10_DIV_MAGIC.len());
    debug_assert!(x < (1u64 << 54));
    if exp == 0 {
        return x;
    }
    let (magic, shift) = POW10_DIV_MAGIC[exp];
    let y = x >> exp;
    ((((y as u128) * (magic as u128)) >> 64) as u64) >> shift
}

#[cfg(feature = "simd")]
use crate::simd::scaled_integers;

#[cfg(not(feature = "simd"))]
#[inline(always)]
fn scaled_integers(x: f64) -> Option<(i64, i64)> {
    if abs_f64(x) < MAX_SCALED_INT_F64 {
        Some(((x + 0.5_f64.copysign(x)) as i64, x as i64))
    } else {
        None
    }
}

/// Rounds a finite `f64` with `|x| < 2^52` to the nearest `i64` (half away from zero).
#[inline(always)]
pub fn round_to_i64_f64(x: f64) -> Option<i64> {
    scaled_integers(x).map(|(nearest, _)| nearest)
}

/// Scales `x` by `10^exp10` for `exp10 in -22..=22` using exact `f64` powers of 10.
#[inline(always)]
pub fn scale_f64_pow10(x: f64, exp10: i32) -> Option<f64> {
    if exp10 == 0 {
        Some(x)
    } else if exp10 > 0 && exp10 <= 22 {
        Some(x * POW10_F64[exp10 as usize])
    } else if (-22..0).contains(&exp10) {
        Some(x / POW10_F64[(-exp10) as usize])
    } else {
        None
    }
}

/// Reconstructs an IEEE-754 `f64` from `(v_int, q)` via single-rounding multiply or divide.
///
/// By Clinger's theorem, whenever `|v_int| < 2^53` and `q in -22..=22`, both operands are
/// exact in `f64`, so a single IEEE-754 hardware multiply/divide is 100% correctly rounded.
/// When compiled with hardware FMA (`target_feature = "fma"` + `std`), negative `q in -20..-1`
/// uses the 106-bit double-double reciprocal FMA (`RECIP10_HI_F64` / `RECIP10_LO_F64`), which
/// is 100% `to_bits()` identical to `m / POW10_F64[-q]` without hardware `vdivsd`.
#[inline(always)]
pub fn decimal_to_f64(v_int: i64, q: i8) -> f64 {
    let m = v_int as f64;
    if q == 0 {
        m
    } else if q > 0 {
        m * POW10_F64[q as usize]
    } else {
        let k = (-q) as usize;
        #[cfg(all(feature = "std", target_feature = "fma"))]
        if k <= 20 {
            return m.mul_add(RECIP10_HI_F64[k], m * RECIP10_LO_F64[k]);
        }
        m / POW10_F64[k]
    }
}

/// Reconstructs an IEEE-754 `f32` from `(v_int, q)` deterministically.
#[inline(always)]
pub fn decimal_to_f32(v_int: i64, q: i8) -> f32 {
    if (-10..=10).contains(&q) && v_int.unsigned_abs() < (F32_MAX_EXACT_INT as u64) {
        let m = v_int as f32;
        if q == 0 {
            m
        } else if q > 0 {
            m * POW10_F32[q as usize]
        } else {
            m / POW10_F32[(-q) as usize]
        }
    } else {
        decimal_to_f64(v_int, q) as f32
    }
}

/// Truncates `scaled` toward zero into `i64`, snapping values within `1e-9` of an integer
/// (e.g. `0.29 * 100.0 = 28.999999999999996 -> 29`) so binary representation jitter does
/// not shift decimal prefix boundaries.
#[inline(always)]
fn trunc_near_i64(scaled: f64) -> Option<i64> {
    let (nearest, truncated) = scaled_integers(scaled)?;
    Some(if abs_f64(scaled - nearest as f64) < TRUNC_NEAR_EPS {
        nearest
    } else {
        truncated
    })
}

/// Extracts the 3-way sign (`-1`, `0`, `+1`) of an `i64` prefix.
#[inline(always)]
pub const fn sign_i8(v: i64) -> i8 {
    if v > 0 {
        1
    } else if v < 0 {
        -1
    } else {
        0
    }
}

/// Deterministic prefix computation shared by BOTH F64 encoder and decoder.
///
/// Computes `(alpha_sign, alpha_scaled)` at coordinate `o = q + delta` from `prev_bits`.
/// Returns `(0, 0)` if `prev_bits` is non-finite, out of safe exact integer range, or if
/// `alpha_int * 10^delta` would exceed `F64_MAX_EXACT_INT`.
#[inline]
pub fn compute_alpha_pair_f64(prev_bits: u64, q: i8, delta: u8) -> (i8, i64) {
    let prev = f64::from_bits(prev_bits);
    if !prev.is_finite() || delta > MAX_DELTA_F64 {
        return (0, 0);
    }
    let o = (q as i32) + (delta as i32);
    let Some(scaled) = scale_f64_pow10(prev, -o) else {
        return (0, 0);
    };
    let Some(alpha_int) = trunc_near_i64(scaled) else {
        return (0, 0);
    };
    let Some(alpha_scaled) = alpha_int.checked_mul(POW10_I64[delta as usize]) else {
        return (0, 0);
    };
    if alpha_scaled.unsigned_abs() >= (F64_MAX_EXACT_INT as u64) {
        return (0, 0);
    }
    (sign_i8(alpha_int), alpha_scaled)
}

/// Deterministic prefix computation shared by BOTH F32 encoder and decoder.
#[inline]
pub fn compute_alpha_pair_f32(prev_bits: u32, q: i8, delta: u8) -> (i8, i64) {
    let prev = f32::from_bits(prev_bits) as f64;
    if !prev.is_finite() || delta > MAX_DELTA_F32 {
        return (0, 0);
    }
    let o = (q as i32) + (delta as i32);
    let Some(scaled) = scale_f64_pow10(prev, -o) else {
        return (0, 0);
    };
    let Some(alpha_int) = trunc_near_i64(scaled) else {
        return (0, 0);
    };
    let Some(alpha_scaled) = alpha_int.checked_mul(POW10_I64[delta as usize]) else {
        return (0, 0);
    };
    if alpha_scaled.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
        return (0, 0);
    }
    (sign_i8(alpha_int), alpha_scaled)
}

/// Checks whether `v` is represented bit-exactly at decimal tail coordinate `q` in `f64`,
/// returning its integer mantissa `v_int` (`|v_int| < 2^52`) on exact match.
#[inline(always)]
pub fn exact_int_at_q_f64(v: f64, v_bits: u64, q: i8) -> Option<i64> {
    let scaled = scale_f64_pow10(v, -(q as i32))?;
    let v_int = round_to_i64_f64(scaled)?;
    if decimal_to_f64(v_int, q).to_bits() == v_bits {
        Some(v_int)
    } else {
        None
    }
}

/// Checks whether `v` is represented bit-exactly at decimal tail coordinate `q` in `f32`,
/// returning its integer mantissa `v_int` (`|v_int| < 2^24`) on exact match.
#[inline(always)]
pub fn exact_int_at_q_f32(v: f32, v_bits: u32, q: i8) -> Option<i64> {
    let scaled = scale_f64_pow10(v as f64, -(q as i32))?;
    let v_int = round_to_i64_f64(scaled)?;
    if v_int.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
        return None;
    }
    if decimal_to_f32(v_int, q).to_bits() == v_bits {
        Some(v_int)
    } else {
        None
    }
}

/// Locality-aware tail coordinate search `get_tail(v, q_hint)` for `f64` (`arxiv:2601.00695`)
/// with O(1) exponent-based fast rejection when `|v * 10^-q| >= 2^52`.
#[inline]
pub fn find_tail_f64(v: f64, v_bits: u64, q_hint: i8) -> Option<(i8, i64)> {
    find_tail_f64_inner::<false>(v, v_bits, q_hint)
}

/// Variant of [`find_tail_f64`] when caller already verified `exact_int_at_q_f64(v, v_bits, q_hint)`
/// returned `None`, avoiding a redundant re-check at `q_hint`.
#[inline]
pub(crate) fn find_tail_f64_after_miss(v: f64, v_bits: u64, q_hint: i8) -> Option<(i8, i64)> {
    find_tail_f64_inner::<true>(v, v_bits, q_hint)
}

#[inline]
fn find_tail_f64_inner<const SKIP_HINT: bool>(
    v: f64,
    v_bits: u64,
    q_hint: i8,
) -> Option<(i8, i64)> {
    if v_bits == 0 {
        return Some((0, 0));
    }
    // Conservative lower bound on q from binary exponent so |v * 10^-q| < 2^52:
    // 2^exp2 * 10^-q < 2^52 => q > (exp2 - 52) * log10(2).
    let exp2 = ((v_bits >> 52) & 0x7FF) as i32 - 1023;
    // Fast reject values whose magnitude cannot fit in q in Q_MIN..=Q_MAX (10^-20..10^11 * 2^52).
    if !(-120..=90).contains(&exp2) {
        return None;
    }
    let q_lower =
        (((exp2 - 52) * 301).div_euclid(1000) - 1).clamp(Q_MIN as i32, Q_MAX as i32) as i8;
    let mut q = q_hint.clamp(q_lower, Q_MAX);

    let near_int = |cand_q: i8| -> Option<i64> {
        let scaled = scale_f64_pow10(v, -(cand_q as i32))?;
        let rounded = round_to_i64_f64(scaled)?;
        if abs_f64(scaled - (rounded as f64)) < INT_TOL_F64
            && decimal_to_f64(rounded, cand_q).to_bits() == v_bits
        {
            Some(rounded)
        } else {
            None
        }
    };

    if !(SKIP_HINT && q == q_hint) {
        if let Some(mut best_int) = near_int(q) {
            while q < Q_MAX {
                let next_q = q + 1;
                if best_int % 10 == 0 {
                    let candidate = best_int / 10;
                    if decimal_to_f64(candidate, next_q).to_bits() == v_bits {
                        q = next_q;
                        best_int = candidate;
                        continue;
                    }
                }
                break;
            }
            return Some((q, best_int));
        }
    }

    // Search upward first if `v * 10^-q` already exceeded 2^52 (e.g. jump from small to huge scale).
    let start_abs_scaled = scale_f64_pow10(abs_f64(v), -(q as i32));
    if start_abs_scaled.is_none_or(|s| !s.is_finite() || s >= MAX_SCALED_INT_F64) {
        let mut q_up = q;
        while q_up < Q_MAX {
            q_up += 1;
            if let Some(mut best_int) = near_int(q_up) {
                while q_up < Q_MAX && best_int % 10 == 0 {
                    let candidate = best_int / 10;
                    if decimal_to_f64(candidate, q_up + 1).to_bits() == v_bits {
                        q_up += 1;
                        best_int = candidate;
                    } else {
                        break;
                    }
                }
                return Some((q_up, best_int));
            }
        }
        return None;
    }

    // Search backward (smaller q = more fractional digits), stopping immediately once |scaled| >= 2^52.
    while q > q_lower {
        q -= 1;
        let Some(scaled) = scale_f64_pow10(v, -(q as i32)) else {
            break;
        };
        if !scaled.is_finite() || abs_f64(scaled) >= MAX_SCALED_INT_F64 {
            break;
        }
        let Some(rounded) = round_to_i64_f64(scaled) else {
            break;
        };
        if abs_f64(scaled - (rounded as f64)) < INT_TOL_F64
            && decimal_to_f64(rounded, q).to_bits() == v_bits
        {
            return Some((q, rounded));
        }
    }
    None
}

/// Locality-aware tail coordinate search `get_tail(v, q_hint)` for `f32` with fast reject.
#[inline]
pub fn find_tail_f32(v: f32, v_bits: u32, q_hint: i8) -> Option<(i8, i64)> {
    find_tail_f32_inner::<false>(v, v_bits, q_hint)
}

/// Variant of [`find_tail_f32`] when caller already verified `exact_int_at_q_f32(v, v_bits, q_hint)`
/// returned `None`.
#[inline]
pub(crate) fn find_tail_f32_after_miss(v: f32, v_bits: u32, q_hint: i8) -> Option<(i8, i64)> {
    find_tail_f32_inner::<true>(v, v_bits, q_hint)
}

#[inline]
fn find_tail_f32_inner<const SKIP_HINT: bool>(
    v: f32,
    v_bits: u32,
    q_hint: i8,
) -> Option<(i8, i64)> {
    if v_bits == 0 {
        return Some((0, 0));
    }
    let exp2 = ((v_bits >> 23) & 0xFF) as i32 - 127;
    if !(-90..=62).contains(&exp2) {
        return None;
    }
    let q_lower =
        (((exp2 - 24) * 301).div_euclid(1000) - 1).clamp(Q_MIN as i32, Q_MAX as i32) as i8;
    let mut q = q_hint.clamp(q_lower, Q_MAX);

    let near_int = |cand_q: i8| -> Option<i64> {
        let scaled = scale_f64_pow10(v as f64, -(cand_q as i32))?;
        let rounded = round_to_i64_f64(scaled)?;
        if rounded.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
            return None;
        }
        if abs_f64(scaled - (rounded as f64)) < INT_TOL_F32
            && decimal_to_f32(rounded, cand_q).to_bits() == v_bits
        {
            Some(rounded)
        } else {
            None
        }
    };

    if !(SKIP_HINT && q == q_hint) {
        if let Some(mut best_int) = near_int(q) {
            while q < Q_MAX {
                let next_q = q + 1;
                if best_int % 10 == 0 {
                    let candidate = best_int / 10;
                    if decimal_to_f32(candidate, next_q).to_bits() == v_bits {
                        q = next_q;
                        best_int = candidate;
                        continue;
                    }
                }
                break;
            }
            return Some((q, best_int));
        }
    }

    let start_abs_scaled = scale_f64_pow10(abs_f64(v as f64), -(q as i32));
    if start_abs_scaled.is_none_or(|s| !s.is_finite() || s >= (F32_MAX_EXACT_INT as f64)) {
        let mut q_up = q;
        while q_up < Q_MAX {
            q_up += 1;
            if let Some(mut best_int) = near_int(q_up) {
                while q_up < Q_MAX && best_int % 10 == 0 {
                    let candidate = best_int / 10;
                    if decimal_to_f32(candidate, q_up + 1).to_bits() == v_bits {
                        q_up += 1;
                        best_int = candidate;
                    } else {
                        break;
                    }
                }
                return Some((q_up, best_int));
            }
        }
        return None;
    }

    while q > q_lower {
        q -= 1;
        let Some(scaled) = scale_f64_pow10(v as f64, -(q as i32)) else {
            break;
        };
        if !scaled.is_finite() || abs_f64(scaled) >= (F32_MAX_EXACT_INT as f64) {
            break;
        }
        let Some(rounded) = round_to_i64_f64(scaled) else {
            break;
        };
        if rounded.unsigned_abs() >= (F32_MAX_EXACT_INT as u64) {
            break;
        }
        if abs_f64(scaled - (rounded as f64)) < INT_TOL_F32
            && decimal_to_f32(rounded, q).to_bits() == v_bits
        {
            return Some((q, rounded));
        }
    }
    None
}

/// Returns the smallest `d in 0..=max_d` such that `mag < 10^d` (or `max_d + 1` if
/// `mag >= 10^max_d`) in `O(1)` using `leading_zeros` + 1 lookup compare (zero divisions).
#[inline(always)]
fn decimal_digits_u64(mag: u64, max_d: u8) -> u8 {
    if mag == 0 {
        return 0;
    }
    let bits = 64 - mag.leading_zeros();
    let approx = ((bits * 1233) >> 12) as usize;
    let bump = usize::from(approx < POW10_I64.len() && mag >= (POW10_I64[approx] as u64));
    let d = approx + bump;
    let cap = (max_d as usize) + 1;
    d.min(cap) as u8
}

/// Computes the minimal suffix width `delta in 0..=MAX_DELTA_F64` using an optional cached
/// `prev_v_int` (at the same `q`), `O(1)` `leading_zeros` lower-bound estimation, and
/// magic-multiplier division (zero runtime `idivq`).
#[inline]
pub fn find_min_delta_f64(
    prev_bits: u64,
    prev_v_int_hint: Option<i64>,
    v_int: i64,
    q: i8,
) -> Option<(u8, i8, i64, i64)> {
    let prev_int_opt = match prev_v_int_hint {
        Some(pi) => Some(pi),
        None => {
            let prev = f64::from_bits(prev_bits);
            if prev.is_finite() {
                scale_f64_pow10(prev, -(q as i32)).and_then(trunc_near_i64)
            } else {
                None
            }
        }
    };

    let start_delta: u8 = if let Some(prev_int) = prev_int_opt {
        if (prev_int ^ v_int) >= 0 {
            let diff = prev_int.abs_diff(v_int);
            let mut d = decimal_digits_u64(diff, MAX_DELTA_F64);
            if d < MAX_DELTA_F64 {
                let p_abs = prev_int.unsigned_abs();
                let c_abs = v_int.unsigned_abs();
                if p_abs < (1u64 << 54) && c_abs < (1u64 << 54) {
                    let mut p = div_pow10_u64(p_abs, d as usize);
                    let mut c = div_pow10_u64(c_abs, d as usize);
                    while p != c && d < MAX_DELTA_F64 {
                        p /= 10;
                        c /= 10;
                        d += 1;
                    }
                } else {
                    d = 0;
                }
            }
            d
        } else {
            decimal_digits_u64(v_int.unsigned_abs(), MAX_DELTA_F64)
        }
    } else {
        0
    };

    let mut d = start_delta;
    while d <= MAX_DELTA_F64 {
        let (alpha_sign, alpha_scaled) = compute_alpha_pair_f64(prev_bits, q, d);
        if let Some(beta) = v_int.checked_sub(alpha_scaled) {
            let sign_ok = if alpha_sign > 0 {
                beta >= 0
            } else if alpha_sign < 0 {
                beta <= 0
            } else {
                true
            };
            if sign_ok && beta.unsigned_abs() < (POW10_I64[d as usize] as u64) {
                return Some((d, alpha_sign, alpha_scaled, beta));
            }
        }
        d += 1;
    }
    None
}

/// F32 counterpart of [`find_min_delta_f64`].
#[inline]
pub fn find_min_delta_f32(
    prev_bits: u32,
    prev_v_int_hint: Option<i64>,
    v_int: i64,
    q: i8,
) -> Option<(u8, i8, i64, i64)> {
    let prev_int_opt = match prev_v_int_hint {
        Some(pi) => Some(pi),
        None => {
            let prev = f32::from_bits(prev_bits) as f64;
            if prev.is_finite() {
                scale_f64_pow10(prev, -(q as i32)).and_then(trunc_near_i64)
            } else {
                None
            }
        }
    };

    let start_delta: u8 = if let Some(prev_int) = prev_int_opt {
        if (prev_int ^ v_int) >= 0 {
            let diff = prev_int.abs_diff(v_int);
            let mut d = decimal_digits_u64(diff, MAX_DELTA_F32);
            if d < MAX_DELTA_F32 {
                let p_abs = prev_int.unsigned_abs();
                let c_abs = v_int.unsigned_abs();
                if p_abs < (1u64 << 54) && c_abs < (1u64 << 54) {
                    let mut p = div_pow10_u64(p_abs, d as usize);
                    let mut c = div_pow10_u64(c_abs, d as usize);
                    while p != c && d < MAX_DELTA_F32 {
                        p /= 10;
                        c /= 10;
                        d += 1;
                    }
                } else {
                    d = 0;
                }
            }
            d
        } else {
            decimal_digits_u64(v_int.unsigned_abs(), MAX_DELTA_F32)
        }
    } else {
        0
    };

    let mut d = start_delta;
    while d <= MAX_DELTA_F32 {
        let (alpha_sign, alpha_scaled) = compute_alpha_pair_f32(prev_bits, q, d);
        if let Some(beta) = v_int.checked_sub(alpha_scaled) {
            let sign_ok = if alpha_sign > 0 {
                beta >= 0
            } else if alpha_sign < 0 {
                beta <= 0
            } else {
                true
            };
            if sign_ok && beta.unsigned_abs() < (POW10_I64[d as usize] as u64) {
                return Some((d, alpha_sign, alpha_scaled, beta));
            }
        }
        d += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn div_pow10_and_decimal_digits_match_reference() {
        for (exp, &pow) in POW10_I64.iter().enumerate().take(16) {
            let denom = pow as u64;
            let bases = [0u64, 1, 2, 9, 10, 99, 1000, ((1u64 << 53) - 1) / denom];
            for base in bases {
                for delta in -2i64..=2 {
                    let x_i128 = (base as i128) * (denom as i128) + (delta as i128);
                    if (0..(1i128 << 54)).contains(&x_i128) {
                        let x = x_i128 as u64;
                        assert_eq!(div_pow10_u64(x, exp), x / denom, "x={x} exp={exp}");
                    }
                }
            }
        }

        for max_d in [MAX_DELTA_F32, MAX_DELTA_F64] {
            let mut vals = [0u64; 64];
            vals[0] = 0;
            vals[1] = 1;
            vals[2] = 9;
            vals[3] = 10;
            vals[4] = 99;
            vals[5] = 100;
            let mut n = 6usize;
            for &pow in POW10_I64.iter().take(16).skip(1) {
                let p = pow as u64;
                if n + 3 <= vals.len() {
                    vals[n] = p - 1;
                    vals[n + 1] = p;
                    vals[n + 2] = p + 1;
                    n += 3;
                }
            }
            for &v in &vals[..n] {
                let mut ref_d = 0u8;
                if v != 0 {
                    ref_d = max_d + 1;
                    for d in 1..=max_d {
                        if v < (POW10_I64[d as usize] as u64) {
                            ref_d = d;
                            break;
                        }
                    }
                }
                assert_eq!(decimal_digits_u64(v, max_d), ref_d, "v={v} max_d={max_d}");
            }
        }
    }
}
