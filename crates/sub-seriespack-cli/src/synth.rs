//! Deterministic synthetic environmental telemetry generator and baseline codecs
//! for `sub-seriespack measure`.

use std::f64::consts::TAU;

/// Default 1-year sample count at 1-minute cadence (`365 * 24 * 60`).
pub const ONE_YEAR_SAMPLES: usize = 525_600;

/// Default 1-minute cadence in UTC milliseconds.
pub const ONE_MINUTE_MS: i64 = 60_000;

/// Start timestamp: 2025-01-01T00:00:00Z in UTC epoch milliseconds.
pub const DEFAULT_START_MS: i64 = 1_735_689_600_000;

/// Channel descriptor for synthetic SI environmental telemetry.
#[derive(Debug, Clone, Copy)]
pub struct ChannelSpec {
    pub name: &'static str,
    pub unit: &'static str,
}

/// Four-channel decimal environmental sensor specifications (SI/metric units).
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

/// Round `x` to `decimals` base-10 fractional digits using exact decimal parsing
/// so the resulting `f64` is the canonical IEEE-754 decimal float (e.g. `21.4`, `6.235`).
#[inline]
fn quantize_decimal(x: f64, scale: f64) -> f64 {
    (x * scale).round() / scale
}

/// Generate a deterministic 4-channel decimal environmental telemetry trace.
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

    // Slow ambient weather perturbation states.
    for i in 0..samples {
        let t_exact = DEFAULT_START_MS + (i as i64) * ONE_MINUTE_MS;
        exact_timestamps_ms.push(t_exact);

        if i == 0 {
            jittered_timestamps_ms.push(t_jitter);
        } else {
            // Realistic RTC-scheduled logger: ~94% exact 60_000 ms ticks,
            // ~6% small wakeup jitter in [-28, +28] ms, plus rare 45-minute
            // telemetry outage gaps (every 131_072 samples).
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

        // Smooth AR(1) sensor micro-fluctuations.
        temp_drift = temp_drift * 0.995 + rng.next_signed_unit() * 0.015;
        rh_drift = rh_drift * 0.995 + rng.next_signed_unit() * 0.08;

        // Air temperature (°C, 0.01 °C): seasonal + diurnal + weather drift + subtle sensor noise.
        let t_raw = 14.5
            - 10.5 * (TAU * year_phase).cos()
            - 5.2 * (TAU * day_phase).cos()
            + temp_drift
            + rng.next_signed_unit() * 0.025;
        temp.push(quantize_decimal(t_raw.clamp(-15.0, 42.0), 100.0));

        // Relative humidity (%, 0.1 %): anti-correlated with diurnal temperature + drift.
        let rh_raw = 64.0
            + 8.0 * (TAU * year_phase).cos()
            + 16.0 * (TAU * day_phase).cos()
            + rh_drift
            + rng.next_signed_unit() * 0.12;
        rh.push(quantize_decimal(rh_raw.clamp(20.0, 99.5), 10.0));

        // pH (0.001 pH): slow drift with occasional small dosing correction steps.
        if i % 720 == 360 {
            ph_state += (6.200 - ph_state) * 0.35;
        }
        ph_state = (ph_state + rng.next_signed_unit() * 0.0025).clamp(5.400, 7.200);
        ph.push(quantize_decimal(ph_state, 1000.0));

        // Electrical conductivity (mS/cm, 0.01 mS/cm): slow evaporation rise + periodic dilution.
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
    fn gorilla_baseline_handles_repeats_and_decimals() {
        let steady = vec![21.4; 100];
        assert_eq!(gorilla_f64_total_bits(&steady), 64 + 99);

        let decimal_ramp: Vec<f64> = (0..100).map(|i| 20.0 + (i as f64) * 0.1).collect();
        let bpv = (gorilla_f64_total_bits(&decimal_ramp) as f64) / (decimal_ramp.len() as f64);
        // Binary XOR suffers on 0.1 decimal steps (repeating mantissa).
        assert!(bpv > 30.0, "expected Gorilla > 30 bits/value, got {bpv:.2}");
    }
}
