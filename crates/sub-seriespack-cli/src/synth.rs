//! Deterministic synthetic environmental telemetry generators and baseline codecs
//! for `sub-seriespack measure` and `sub-seriespack measure --suite`.

use std::f64::consts::TAU;

/// Default 1-year sample count at 1-minute cadence (`365 * 24 * 60`).
pub const ONE_YEAR_SAMPLES: usize = 525_600;

/// Default sample count for stress-suite profiles (`262,144` samples = 256 blocks of 1024).
pub const STRESS_DEFAULT_SAMPLES: usize = 262_144;

/// Default 1-minute cadence in UTC milliseconds.
pub const ONE_MINUTE_MS: i64 = 60_000;

/// Start timestamp: 2025-01-01T00:00:00Z in UTC epoch milliseconds.
pub const DEFAULT_START_MS: i64 = 1_735_689_600_000;

/// Channel descriptor for synthetic SI telemetry.
#[derive(Debug, Clone, Copy)]
pub struct ChannelSpec {
    pub name: &'static str,
    pub unit: &'static str,
}

/// Four-channel smooth decimal environmental sensor specifications (SI/metric units).
pub const SYNTH_CHANNELS: [ChannelSpec; 4] = [
    ChannelSpec {
        name: "air_temperature",
        unit: "°C",
    },
    ChannelSpec {
        name: "relative_humidity",
        unit: "%",
    },
    ChannelSpec {
        name: "ph",
        unit: "pH",
    },
    ChannelSpec {
        name: "electrical_conductivity",
        unit: "mS/cm",
    },
];

/// Four-channel noisy decimal (`dp = 5..7`, `delta = 2..4`) sensor specifications.
pub const NOISY_DP6_CHANNELS: [ChannelSpec; 4] = [
    ChannelSpec {
        name: "barometric_pressure",
        unit: "kPa",
    },
    ChannelSpec {
        name: "solar_irradiance",
        unit: "W/m^2",
    },
    ChannelSpec {
        name: "dissolved_oxygen",
        unit: "mg/L",
    },
    ChannelSpec {
        name: "wind_speed",
        unit: "m/s",
    },
];

/// Four-channel multi-scale variable-`q` (`q` in `-4..=+2`) telemetry specifications.
pub const MULTISCALE_CHANNELS: [ChannelSpec; 4] = [
    ChannelSpec {
        name: "gas_concentration",
        unit: "ppm",
    },
    ChannelSpec {
        name: "active_power",
        unit: "W",
    },
    ChannelSpec {
        name: "volumetric_flow",
        unit: "L/min",
    },
    ChannelSpec {
        name: "spectral_flux",
        unit: "W/m^2",
    },
];

/// Four-channel high-precision (`dp = 15..17`) scientific/geospatial specifications.
pub const HIGH_PREC_CHANNELS: [ChannelSpec; 4] = [
    ChannelSpec {
        name: "gnss_latitude",
        unit: "deg",
    },
    ChannelSpec {
        name: "gnss_longitude",
        unit: "deg",
    },
    ChannelSpec {
        name: "inertial_accel_z",
        unit: "m/s^2",
    },
    ChannelSpec {
        name: "magnetic_flux_b",
        unit: "uT",
    },
];

/// Synthetic multi-channel telemetry dataset with both exact and jittered timestamps.
#[derive(Debug, Clone)]
pub struct SyntheticTrace {
    pub exact_timestamps_ms: Vec<i64>,
    pub jittered_timestamps_ms: Vec<i64>,
    /// Column-major channels: `channels[ch][sample_idx]`.
    pub channels: Vec<Vec<f64>>,
}

/// Deterministic splitmix64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1.0, 1.0]`.
    fn next_signed_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11; // 53-bit precision
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        u * 2.0 - 1.0
    }
}

/// Round `x` to base-10 fractional precision defined by `scale` (`10^d`).
#[inline]
fn quantize_decimal(x: f64, scale: f64) -> f64 {
    (x * scale).round() / scale
}

/// Quantize `x` to base-10 exponent `q` (tail coordinate `q in -4..=+2`).
#[inline]
fn quantize_at_q(x: f64, q: i32) -> f64 {
    match q {
        -4 => (x * 10_000.0).round() / 10_000.0,
        -3 => (x * 1_000.0).round() / 1_000.0,
        -2 => (x * 100.0).round() / 100.0,
        -1 => (x * 10.0).round() / 10.0,
        0 => x.round(),
        1 => (x / 10.0).round() * 10.0,
        2 => (x / 100.0).round() * 100.0,
        _ => x,
    }
}

/// Generate paired exact and jittered 1-minute UTC millisecond timestamp vectors.
fn generate_timestamps(samples: usize, rng: &mut SplitMix64) -> (Vec<i64>, Vec<i64>) {
    let mut exact = Vec::with_capacity(samples);
    let mut jittered = Vec::with_capacity(samples);
    let mut t_jitter = DEFAULT_START_MS;

    for i in 0..samples {
        exact.push(DEFAULT_START_MS + (i as i64) * ONE_MINUTE_MS);
        if i == 0 {
            jittered.push(t_jitter);
        } else {
            let r = rng.next_u64();
            let dt = if i % 131_072 == 0 {
                ONE_MINUTE_MS * 45 + ((r % 25) as i64 - 12)
            } else if (r & 0xFF) < 15 {
                let jitter = ((r >> 8) % 57) as i64 - 28;
                ONE_MINUTE_MS + jitter
            } else {
                ONE_MINUTE_MS
            };
            t_jitter += dt;
            jittered.push(t_jitter);
        }
    }
    (exact, jittered)
}

/// Generate the canonical deterministic 4-channel smooth decimal environmental telemetry trace.
///
/// Kept bit-for-bit identical across releases so Section 5.2 gate continuity and
/// before/after benchmark comparisons stay apples-to-apples.
///
/// Channels:
/// 0. Air temperature (`°C`, 0.01 resolution)
/// 1. Relative humidity (`%`, 0.1 resolution)
/// 2. pH (`pH`, 0.001 resolution)
/// 3. Electrical conductivity (`mS/cm`, 0.01 resolution)
pub fn generate_synthetic_trace(samples: usize) -> SyntheticTrace {
    let mut rng = SplitMix64::new(0x5353_5031_2026_0106);

    let mut exact_timestamps_ms = Vec::with_capacity(samples);
    let mut jittered_timestamps_ms = Vec::with_capacity(samples);
    let mut temp = Vec::with_capacity(samples);
    let mut rh = Vec::with_capacity(samples);
    let mut ph = Vec::with_capacity(samples);
    let mut ec = Vec::with_capacity(samples);

    let mut t_jitter = DEFAULT_START_MS;
    let mut temp_drift = 0.0f64;
    let mut rh_drift = 0.0f64;
    let mut ph_state = 6.200f64;
    let mut ec_state = 1.85f64;

    for i in 0..samples {
        let t_exact = DEFAULT_START_MS + (i as i64) * ONE_MINUTE_MS;
        exact_timestamps_ms.push(t_exact);

        if i == 0 {
            jittered_timestamps_ms.push(t_jitter);
        } else {
            let r = rng.next_u64();
            let dt = if i % 131_072 == 0 {
                ONE_MINUTE_MS * 45 + ((r % 25) as i64 - 12)
            } else if (r & 0xFF) < 15 {
                let jitter = ((r >> 8) % 57) as i64 - 28;
                ONE_MINUTE_MS + jitter
            } else {
                ONE_MINUTE_MS
            };
            t_jitter += dt;
            jittered_timestamps_ms.push(t_jitter);
        }

        let day_phase = ((i % 1440) as f64) / 1440.0;
        let year_phase = (i as f64) / (ONE_YEAR_SAMPLES as f64);

        temp_drift = temp_drift * 0.995 + rng.next_signed_unit() * 0.015;
        rh_drift = rh_drift * 0.995 + rng.next_signed_unit() * 0.08;

        let t_raw = 14.5 - 10.5 * (TAU * year_phase).cos() - 5.2 * (TAU * day_phase).cos()
            + temp_drift
            + rng.next_signed_unit() * 0.025;
        temp.push(quantize_decimal(t_raw.clamp(-15.0, 42.0), 100.0));

        let rh_raw = 64.0
            + 8.0 * (TAU * year_phase).cos()
            + 16.0 * (TAU * day_phase).cos()
            + rh_drift
            + rng.next_signed_unit() * 0.12;
        rh.push(quantize_decimal(rh_raw.clamp(20.0, 99.5), 10.0));

        if i % 720 == 360 {
            ph_state += (6.200 - ph_state) * 0.35;
        }
        ph_state = (ph_state + rng.next_signed_unit() * 0.0025).clamp(5.400, 7.200);
        ph.push(quantize_decimal(ph_state, 1000.0));

        if i % 1440 == 480 {
            ec_state -= 0.08;
        }
        ec_state = (ec_state + 0.000055 + rng.next_signed_unit() * 0.004).clamp(0.80, 3.20);
        ec.push(quantize_decimal(ec_state, 100.0));
    }

    SyntheticTrace {
        exact_timestamps_ms,
        jittered_timestamps_ms,
        channels: vec![temp, rh, ph, ec],
    }
}

/// Stress profile 1: `noisy_decimal_dp6` (`dp = 5..7`, `delta = 2..4` realistic noisy
/// decimal sensor streams that stress DeXOR's `delta >= 2` suffix coding).
pub fn generate_noisy_decimal_dp6_trace(samples: usize) -> SyntheticTrace {
    let mut rng = SplitMix64::new(0x5353_5031_6470_0006);
    let (exact_timestamps_ms, jittered_timestamps_ms) = generate_timestamps(samples, &mut rng);

    let mut pressure = Vec::with_capacity(samples);
    let mut irradiance = Vec::with_capacity(samples);
    let mut dissolved_o2 = Vec::with_capacity(samples);
    let mut wind = Vec::with_capacity(samples);

    let mut p_state = 101.325f64;
    let mut do_state = 8.7500f64;
    let mut w_state = 6.400f64;

    for i in 0..samples {
        let day_phase = ((i % 1440) as f64) / 1440.0;
        let front_phase = (i as f64) / 4320.0;

        // Barometric pressure (kPa, q = -3, dp = 6): ~97.000..104.500 with ±0.085 kPa noise (delta 2..3).
        p_state = (p_state + rng.next_signed_unit() * 0.045 + 0.008 * (TAU * front_phase).sin())
            .clamp(97.000, 104.500);
        let p_val = (p_state + rng.next_signed_unit() * 0.075).clamp(96.500, 105.000);
        pressure.push(quantize_decimal(p_val, 1_000.0));

        // Solar irradiance (W/m^2, q = -2, dp = 5..6): ~105.00..1050.00 with cloud transients (delta 3..4).
        let sun = 520.0 + 380.0 * (TAU * day_phase).sin();
        let cloud = rng.next_signed_unit() * 38.50 + 14.25 * (TAU * (i as f64) / 29.0).cos();
        irradiance.push(quantize_decimal(
            (sun + cloud).clamp(100.00, 1199.99),
            100.0,
        ));

        // Dissolved oxygen (mg/L, q = -4, dp = 5..6): ~6.2000..13.8000 with ±0.0450 mg/L turbulence (delta 3).
        do_state = (do_state + rng.next_signed_unit() * 0.018).clamp(6.5000, 13.5000);
        let do_val = (do_state + rng.next_signed_unit() * 0.0420).clamp(6.0000, 14.0000);
        dissolved_o2.push(quantize_decimal(do_val, 10_000.0));

        // Wind speed (m/s, q = -3, dp = 4..5): ~1.500..28.500 with ±1.350 m/s gusts (delta 3..4).
        w_state =
            (w_state * 0.985 + 6.400 * 0.015 + rng.next_signed_unit() * 0.45).clamp(2.000, 24.000);
        let w_val = (w_state + rng.next_signed_unit() * 1.250).clamp(1.000, 29.999);
        wind.push(quantize_decimal(w_val, 1_000.0));
    }

    SyntheticTrace {
        exact_timestamps_ms,
        jittered_timestamps_ms,
        channels: vec![pressure, irradiance, dissolved_o2, wind],
    }
}

/// Stress profile 2: `multiscale_var_q` (`q` shifting across `-4..=+2` multi-scale telemetry,
/// stressing DeXOR's locality-aware tail-coordinate search and Case `1110` scale transitions).
pub fn generate_multiscale_var_q_trace(samples: usize) -> SyntheticTrace {
    const Q_SCHEDULE: [i32; 7] = [-4, -3, -2, -1, 0, 1, 2];

    let mut rng = SplitMix64::new(0x5353_5031_7661_7271);
    let (exact_timestamps_ms, jittered_timestamps_ms) = generate_timestamps(samples, &mut rng);

    let mut gas = Vec::with_capacity(samples);
    let mut power = Vec::with_capacity(samples);
    let mut flow = Vec::with_capacity(samples);
    let mut flux = Vec::with_capacity(samples);

    let mut gas_q_idx = 0usize;
    let mut power_q_idx = 3usize;

    for i in 0..samples {
        // Channel 0: auto-ranging gas concentration (ppm) switching q every 16 samples.
        if i % 16 == 0 {
            gas_q_idx = (gas_q_idx + 1 + ((rng.next_u64() % 2) as usize)) % Q_SCHEDULE.len();
        }
        let q0 = Q_SCHEDULE[gas_q_idx];
        let base0 = 10.0_f64.powi(q0 + 3);
        let v0 = base0 * (1.25 + 0.65 * rng.next_signed_unit());
        gas.push(quantize_at_q(v0.max(0.0001), q0));

        // Channel 1: active power (W) jumping between standby (q=-3), normal (q=-1), peak (q=+1/+2).
        if i % 11 == 0 {
            power_q_idx = (rng.next_u64() as usize) % Q_SCHEDULE.len();
        }
        let q1 = Q_SCHEDULE[power_q_idx];
        let base1 = 10.0_f64.powi(q1 + 2);
        let v1 = base1 * (3.5 + 2.1 * rng.next_signed_unit());
        power.push(quantize_at_q(v1.max(0.0001), q1));

        // Channel 2: volumetric flow (L/min) ramping smoothly through scales -4..+1 with bursts.
        let q2 = Q_SCHEDULE[(i / 32) % 6];
        let q2_eff = if i % 23 == 0 {
            Q_SCHEDULE[(rng.next_u64() as usize) % 6]
        } else {
            q2
        };
        let base2 = 10.0_f64.powi(q2_eff + 2);
        let v2 =
            base2 * (2.4 + 0.9 * (TAU * (i as f64) / 64.0).sin() + 0.15 * rng.next_signed_unit());
        flow.push(quantize_at_q(v2.max(0.0001), q2_eff));

        // Channel 3: spectral flux (W/m^2) switching q rapidly across -4..+2 every 4 samples.
        let q3 = Q_SCHEDULE[((i / 4) + (i % 3)) % Q_SCHEDULE.len()];
        let base3 = 10.0_f64.powi(q3 + 3);
        let v3 = base3 * (4.0 + 1.8 * rng.next_signed_unit());
        flux.push(quantize_at_q(v3.max(0.0001), q3));
    }

    SyntheticTrace {
        exact_timestamps_ms,
        jittered_timestamps_ms,
        channels: vec![gas, power, flow, flux],
    }
}

/// Stress profile 3: `high_precision_dp16` (`dp = 15..17` high-precision scientific and
/// geospatial streams exercising the DeXOR Exponential Subtraction exception handler).
pub fn generate_high_precision_dp16_trace(samples: usize) -> SyntheticTrace {
    let mut rng = SplitMix64::new(0x5353_5031_6470_0016);
    let (exact_timestamps_ms, jittered_timestamps_ms) = generate_timestamps(samples, &mut rng);

    let mut lat = Vec::with_capacity(samples);
    let mut lon = Vec::with_capacity(samples);
    let mut accel = Vec::with_capacity(samples);
    let mut mag = Vec::with_capacity(samples);

    let mut cur_lat = 45.123_456_789_012_34_f64;
    let mut cur_lon = 10.987_654_321_098_76_f64;

    for i in 0..samples {
        let t = i as f64;
        // Full 53-bit mantissa (~16 decimal digits) continuous trajectories + noise.
        cur_lat += 1.372_918_465_1e-6 * (t * 0.003141592653589793).cos()
            + rng.next_signed_unit() * 2.718_281_828_459e-7;
        cur_lon += 1.918_273_645_5e-6 * (t * 0.002718281828459045).sin()
            + rng.next_signed_unit() * 3.141_592_653_589e-7;
        lat.push(cur_lat);
        lon.push(cur_lon);

        let a = 9.806_650_123_456_789
            + 0.137_291_846_512_345 * (t * 0.113_137_084_989_847).sin()
            + rng.next_signed_unit() * 0.014_142_135_623_730_95;
        accel.push(a);

        let b = 48.271_828_182_845_91
            + 0.414_213_562_373_095 * (t * 0.071_715_728_752_538).cos()
            + rng.next_signed_unit() * 0.086_602_540_378_443_86;
        mag.push(b);
    }

    SyntheticTrace {
        exact_timestamps_ms,
        jittered_timestamps_ms,
        channels: vec![lat, lon, accel, mag],
    }
}

/// Standard Gorilla (Pelkonen et al., VLDB 2015) IEEE-754 binary XOR float coder bit counter.
///
/// Used as an in-process lossless baseline in `sub-seriespack measure` to demonstrate why
/// decimal-space XOR (DeXOR) beats binary XOR on decimal sensor streams.
pub fn gorilla_f64_total_bits(values: &[f64]) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut bits: usize = 64; // First f64 stored uncompressed.
    let mut prev = values[0].to_bits();
    let mut prev_leading: u32 = u32::MAX;
    let mut prev_trailing: u32 = 0;

    for &v in &values[1..] {
        let cur = v.to_bits();
        let xor = cur ^ prev;
        if xor == 0 {
            bits += 1; // control bit '0'
        } else {
            bits += 1; // control bit '1'
            let leading = xor.leading_zeros().min(31);
            let trailing = xor.trailing_zeros();
            if prev_leading != u32::MAX && leading >= prev_leading && trailing >= prev_trailing {
                bits += 1; // control bit '0' (reuse previous window)
                bits += (64 - prev_leading - prev_trailing) as usize;
            } else {
                bits += 1; // control bit '1' (new window)
                let meaningful = 64 - leading - trailing;
                bits += 5 + 6 + meaningful as usize;
                prev_leading = leading;
                prev_trailing = trailing;
            }
        }
        prev = cur;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_trace_is_deterministic_and_in_si_bounds() {
        let a = generate_synthetic_trace(1024);
        let b = generate_synthetic_trace(1024);
        assert_eq!(a.exact_timestamps_ms, b.exact_timestamps_ms);
        assert_eq!(a.jittered_timestamps_ms, b.jittered_timestamps_ms);
        assert_eq!(a.channels.len(), 4);
        for c in 0..4 {
            assert_eq!(a.channels[c].len(), 1024);
            for i in 0..1024 {
                assert_eq!(a.channels[c][i].to_bits(), b.channels[c][i].to_bits());
            }
        }
        assert!(a.channels[0].iter().all(|&v| (-15.0..=42.0).contains(&v)));
        assert!(a.channels[1].iter().all(|&v| (20.0..=99.5).contains(&v)));
        assert!(a.channels[2].iter().all(|&v| (5.4..=7.2).contains(&v)));
        assert!(a.channels[3].iter().all(|&v| (0.8..=3.2).contains(&v)));
    }

    #[test]
    fn stress_traces_are_deterministic_and_finite() {
        for gen in [
            generate_noisy_decimal_dp6_trace,
            generate_multiscale_var_q_trace,
            generate_high_precision_dp16_trace,
        ] {
            let a = gen(512);
            let b = gen(512);
            assert_eq!(a.exact_timestamps_ms, b.exact_timestamps_ms);
            assert_eq!(a.jittered_timestamps_ms, b.jittered_timestamps_ms);
            assert_eq!(a.channels.len(), 4);
            for c in 0..4 {
                assert_eq!(a.channels[c].len(), 512);
                for i in 0..512 {
                    assert!(a.channels[c][i].is_finite());
                    assert_eq!(a.channels[c][i].to_bits(), b.channels[c][i].to_bits());
                }
            }
        }
    }

    #[test]
    fn gorilla_baseline_handles_repeats_and_decimals() {
        let steady = vec![21.4; 100];
        assert_eq!(gorilla_f64_total_bits(&steady), 64 + 99);

        let decimal_ramp: Vec<f64> = (0..100).map(|i| 20.0 + (i as f64) * 0.1).collect();
        let bpv = (gorilla_f64_total_bits(&decimal_ramp) as f64) / (decimal_ramp.len() as f64);
        assert!(bpv > 30.0, "expected Gorilla > 30 bits/value, got {bpv:.2}");
    }
}
