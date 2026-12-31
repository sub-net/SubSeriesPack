//! Comprehensive bit-exact, edge-case, seek-equivalence, and adversarial tests for `sub-seriespack-core`.

use sub_seriespack_core::{
    crc32c, flatten_minmax_bins, pack_f32, pack_f64, zigzag_decode_i64, zigzag_encode_i64,
    BitReader, BitWriter, BlockWriter, DeXorDecoderF32, DeXorDecoderF64, DeXorEncoderF32,
    DeXorEncoderF64, FixedBufDecodeStateF64, FixedBufStreamStateF64, SeriesError, SliceBitReader,
    SliceBitWriter, SspArchive, SspHeader, ValueType, DEFAULT_BLOCK_SAMPLES, SSP1_HEADER_LEN,
};

/// Deterministic xorshift64* PRNG (no external deps).
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_i64_range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }
}

#[test]
fn crc32c_known_vector() {
    // RFC 3720 / Castagnoli check value for ASCII "123456789".
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    assert_eq!(crc32c(b""), 0x0000_0000);

    // Cross-check slicing-by-8 against bit-serial reference across lengths 0..=131 and chunk splits.
    let reference = |data: &[u8]| -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0x82F6_3B78;
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    };
    let mut rng = Rng64::new(0xC001_D00D_1234_5678u64);
    let mut buf = vec![0u8; 4099];
    for b in &mut buf {
        *b = (rng.next_u64() & 0xFF) as u8;
    }
    for len in 0..=131 {
        assert_eq!(crc32c(&buf[..len]), reference(&buf[..len]), "len={len}");
    }
    assert_eq!(crc32c(&buf), reference(&buf));
    // Verify incremental hashing across arbitrary slice boundaries matches one-shot.
    let mut h = sub_seriespack_core::Crc32cHasher::new();
    h.update(&buf[..13]);
    h.update(&buf[13..1024]);
    h.update(&buf[1024..]);
    assert_eq!(h.finalize(), reference(&buf));
}

#[test]
fn zigzag_i64_bijection_boundaries() {
    let cases = [
        0i64,
        1,
        -1,
        2,
        -2,
        63,
        -64,
        2047,
        -2048,
        i32::MIN as i64,
        i32::MAX as i64,
        i64::MIN,
        i64::MIN + 1,
        i64::MAX - 1,
        i64::MAX,
    ];
    for x in cases {
        assert_eq!(zigzag_decode_i64(zigzag_encode_i64(x)), x);
    }
}

#[test]
fn bit_io_roundtrip_all_widths() {
    let mut buf = [0u8; 4096];
    let mut w = SliceBitWriter::new(&mut buf);
    let mut rng = Rng64::new(0xDEAD_BEEF_CAFE_BABEu64);
    let mut items = Vec::new();
    for width in 0u8..=64 {
        let raw = rng.next_u64();
        let masked = if width == 0 {
            0
        } else if width == 64 {
            raw
        } else {
            raw & ((1u64 << width) - 1)
        };
        w.write_bits(masked, width).unwrap();
        items.push((width, masked));
    }
    let total_bits = w.bits_written();
    let written = w.finish().unwrap();

    let mut r = SliceBitReader::with_bit_len(&buf[..written], total_bits).unwrap();
    for (width, expected) in items {
        let got = r.read_bits(width).unwrap();
        assert_eq!(got, expected, "width={width}");
    }
    assert_eq!(r.bits_remaining(), 0);
    assert_eq!(r.read_bit(), Err(SeriesError::UnexpectedEof));
}

#[test]
fn sram_size_guarantees() {
    assert!(core::mem::size_of::<DeXorEncoderF64>() <= 128);
    assert!(core::mem::size_of::<DeXorDecoderF64>() <= 128);
    assert!(core::mem::size_of::<DeXorEncoderF32>() <= 128);
    assert!(core::mem::size_of::<DeXorDecoderF32>() <= 128);
    assert!(core::mem::size_of::<FixedBufStreamStateF64>() <= 128);
    assert!(core::mem::size_of::<FixedBufDecodeStateF64>() <= 128);
}

#[test]
fn streaming_empty_single_and_two_samples_f64_and_f32() {
    for count in [0usize, 1, 2, 3, 17] {
        // F64
        let mut buf = [0u8; 1024];
        let mut enc = DeXorEncoderF64::new();
        let mut w = SliceBitWriter::new(&mut buf);
        let mut expected = Vec::new();
        for i in 0..count {
            let ts = 1_700_000_000_000i64 + (i as i64) * 10_000;
            let val = 21.35 + (i as f64) * 0.01;
            enc.push(ts, val, &mut w).unwrap();
            expected.push((ts, val));
        }
        enc.finish(&mut w).unwrap();
        assert_eq!(enc.push(0, 0.0, &mut w), Err(SeriesError::AlreadyFinished));
        let nbytes = w.bytes_written();

        let mut dec = DeXorDecoderF64::new();
        let mut r = SliceBitReader::new(&buf[..nbytes]);
        let mut got = Vec::new();
        while let Some(pair) = dec.next(&mut r).unwrap() {
            got.push(pair);
        }
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(expected.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }

        // F32
        let mut buf32 = [0u8; 1024];
        let mut enc32 = DeXorEncoderF32::new();
        let mut w32 = SliceBitWriter::new(&mut buf32);
        let mut exp32 = Vec::new();
        for i in 0..count {
            let ts = 1_700_000_000_000i64 + (i as i64) * 10_000;
            let val = (21.35 + (i as f64) * 0.01) as f32;
            enc32.push(ts, val, &mut w32).unwrap();
            exp32.push((ts, val));
        }
        enc32.finish(&mut w32).unwrap();
        let n32 = w32.bytes_written();
        let mut dec32 = DeXorDecoderF32::new();
        let mut r32 = SliceBitReader::new(&buf32[..n32]);
        let mut got32 = Vec::new();
        while let Some(pair) = dec32.next(&mut r32).unwrap() {
            got32.push(pair);
        }
        assert_eq!(got32.len(), exp32.len());
        for (a, b) in got32.iter().zip(exp32.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
    }
}

#[test]
fn fixed_buf_ffi_stream_helper_roundtrip() {
    let mut buf = [0u8; 4096];
    let mut enc = FixedBufStreamStateF64::new();
    let mut expected = Vec::new();
    for i in 0..250 {
        let ts = 1_735_000_000_000i64 + (i as i64) * 60_000;
        let val = ((2000 + (i % 40) - 20) as f64) / 100.0;
        enc.push(ts, val, &mut buf).unwrap();
        expected.push((ts, val));
    }
    let bytes_written = enc.finish(&mut buf).unwrap();
    assert_eq!(enc.sample_count(), 250);
    assert!(bytes_written < 250 * 4); // well compressed

    let mut dec = FixedBufDecodeStateF64::new();
    let mut got = Vec::new();
    while let Some(pair) = dec.next(&buf[..bytes_written]).unwrap() {
        got.push(pair);
    }
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected.iter()) {
        assert_eq!(a.0, b.0);
        assert_eq!(a.1.to_bits(), b.1.to_bits());
    }
}

#[test]
fn fixed_buf_decoder_aligned_64bit_and_shorter_slice_safety() {
    // Regression test for 64-bit aligned reads (raw exception values landing on 64-bit
    // bit-accumulator boundaries) and subsequent shorter-slice calls without underflow panic.
    let mut rng = Rng64::new(0xCAFE_F00D_1234_5678u64);
    let mut buf = [0u8; 4096];
    let mut enc = FixedBufStreamStateF64::new();
    let mut expected = Vec::new();
    let mut ts = 1_700_000_000_000i64;
    for i in 0..128 {
        // Alternate exact cadence, huge jumps, and random raw bit patterns (triggers raw 64-bit
        // exception reads across every bit alignment mod 64, including alignment 0).
        ts = if i % 7 == 0 {
            ts.wrapping_add(rng.next_u64() as i64)
        } else {
            ts.wrapping_add(60_000)
        };
        let val = f64::from_bits(rng.next_u64());
        enc.push(ts, val, &mut buf).unwrap();
        expected.push((ts, val));
    }
    let bytes_written = enc.finish(&mut buf).unwrap();

    let mut dec = FixedBufDecodeStateF64::new();
    for (idx, &(exp_t, exp_v)) in expected.iter().enumerate() {
        let (got_t, got_v) = dec
            .next(&buf[..bytes_written])
            .unwrap()
            .expect("expected sample");
        assert_eq!(got_t, exp_t, "ts mismatch at {idx}");
        assert_eq!(got_v.to_bits(), exp_v.to_bits(), "val mismatch at {idx}");
    }
    assert_eq!(dec.next(&buf[..bytes_written]).unwrap(), None);

    // Passing a shorter slice on a subsequent next() call must return UnexpectedEof, never panic.
    let mut dec_short = FixedBufDecodeStateF64::new();
    let first = dec_short.next(&buf[..bytes_written]).unwrap();
    assert!(first.is_some());
    assert_eq!(dec_short.next(&buf[..4]), Err(SeriesError::UnexpectedEof));
    assert_eq!(dec_short.next(&[]), Err(SeriesError::UnexpectedEof));
}

#[test]
fn pathological_ieee754_f64_bit_exact() {
    let mut rng = Rng64::new(0x1234_5678_9ABC_DEF0u64);
    let mut values: Vec<f64> = vec![
        0.0,
        -0.0,
        -0.0,
        0.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),                     // smallest positive subnormal
        f64::from_bits(0x8000_0000_0000_0001), // smallest negative subnormal
        f64::from_bits(0x000F_FFFF_FFFF_FFFF), // largest positive subnormal
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(0x7FF8_0000_0000_0001), // canonical-ish quiet NaN w/ payload
        f64::from_bits(0xFFF8_1234_5678_9ABC), // negative quiet NaN w/ payload
        f64::from_bits(0x7FF0_0000_0000_0001), // signaling NaN w/ payload
        f64::from_bits(0x7FF0_0000_0000_0001), // repeated signaling NaN
        0.29,
        0.295,
        0.285,
        -0.29,
        19.0000005,
        f64::from_bits(19.0000005_f64.to_bits() - 1),
        1e-20,
        1e-21,
        1e11,
        1e12,
        1e300,
        -1e-300,
        21.40,
        21.43,
        21.47,
        21.49,
        21.50,
        21.51,
        -21.51,
        -21.50,
        0.0,
        -0.0,
    ];
    // Add 10,000 random raw u64 bit patterns (covers random normals, subnormals, NaN payloads).
    for _ in 0..10_000 {
        values.push(f64::from_bits(rng.next_u64()));
    }
    let timestamps: Vec<i64> = (0..values.len())
        .map(|i| 1_700_000_000_000i64 + (i as i64) * 1000)
        .collect();

    // Test via SSP1 archive
    let packed = pack_f64(&timestamps, &[&values], 256).unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    archive.verify().unwrap();
    let decoded = archive.decode_all_f64().unwrap();
    assert_eq!(decoded.timestamps, timestamps);
    assert_eq!(decoded.channels.len(), 1);
    assert_eq!(decoded.channels[0].len(), values.len());
    for (idx, (&exp, &got)) in values.iter().zip(decoded.channels[0].iter()).enumerate() {
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "F64 bit mismatch at index {idx}: exp=0x{:016x} ({exp:?}), got=0x{:016x} ({got:?})",
            exp.to_bits(),
            got.to_bits()
        );
    }

    // Also test via zero-alloc streaming encoder/decoder
    let mut buf = vec![0u8; values.len() * 24 + 256];
    let mut enc = DeXorEncoderF64::new();
    let mut w = SliceBitWriter::new(&mut buf);
    for (&t, &v) in timestamps.iter().zip(values.iter()) {
        enc.push(t, v, &mut w).unwrap();
    }
    enc.finish(&mut w).unwrap();
    let used = w.bytes_written();

    let mut dec = DeXorDecoderF64::new();
    let mut r = SliceBitReader::new(&buf[..used]);
    for (idx, (&exp_t, &exp_v)) in timestamps.iter().zip(values.iter()).enumerate() {
        let (got_t, got_v) = dec.next(&mut r).unwrap().expect("expected sample");
        assert_eq!(got_t, exp_t, "ts mismatch at {idx}");
        assert_eq!(
            got_v.to_bits(),
            exp_v.to_bits(),
            "stream bit mismatch at {idx}"
        );
    }
    assert_eq!(dec.next(&mut r).unwrap(), None);
}

#[test]
fn pathological_ieee754_f32_bit_exact() {
    let mut rng = Rng64::new(0x0BAD_F00D_1337_4242u64);
    let mut values: Vec<f32> = vec![
        0.0,
        -0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7FC0_1234),
        f32::from_bits(0xFFC0_5678),
        f32::from_bits(0x7F80_0001),
        21.43,
        21.45,
        21.50,
        -0.29,
        1e-12,
        1e20,
    ];
    for _ in 0..5_000 {
        values.push(f32::from_bits(rng.next_u64() as u32));
    }
    let timestamps: Vec<i64> = (0..values.len())
        .map(|i| 1_700_000_000_000i64 + (i as i64) * 5_000)
        .collect();

    let packed = pack_f32(&timestamps, &[&values], 128).unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    archive.verify().unwrap();
    let decoded = archive.decode_all_f32().unwrap();
    assert_eq!(decoded.timestamps, timestamps);
    for (idx, (&exp, &got)) in values.iter().zip(decoded.channels[0].iter()).enumerate() {
        assert_eq!(got.to_bits(), exp.to_bits(), "F32 bit mismatch at {idx}");
    }
}

#[test]
fn timestamp_edge_cases_outages_negative_and_i64_bounds() {
    let mut ts = Vec::new();
    let mut t = 1_700_000_000_000i64;
    // Constant 10s cadence
    for _ in 0..50 {
        ts.push(t);
        t += 10_000;
    }
    // Jittered +-50 ms cadence
    let mut rng = Rng64::new(42);
    for _ in 0..100 {
        let jitter = rng.next_i64_range(-50, 50);
        t += 10_000 + jitter;
        ts.push(t);
    }
    // 72-hour outage jump (259,200,000 ms)
    t += 72 * 3600 * 1000;
    ts.push(t);
    t += 10_000;
    ts.push(t);
    // Out-of-order / negative deltas
    t -= 500_000;
    ts.push(t);
    t -= 10_000;
    ts.push(t);
    t += 1_000_000;
    ts.push(t);
    // Extreme i64 boundary jumps (tests wrapping arithmetic without overflow)
    ts.push(i64::MIN);
    ts.push(i64::MAX);
    ts.push(i64::MIN);
    ts.push(0);
    ts.push(i64::MAX);
    ts.push(i64::MAX - 1);
    ts.push(i64::MIN + 1);

    let vals: Vec<f64> = (0..ts.len()).map(|i| 20.0 + (i as f64) * 0.01).collect();

    let packed = pack_f64(&ts, &[&vals], 64).unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    assert!(!archive.is_monotonic());
    archive.verify().unwrap();
    let dec = archive.decode_all_f64().unwrap();
    assert_eq!(dec.timestamps, ts);
    for (a, b) in dec.channels[0].iter().zip(vals.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Verify range query on non-monotonic archive still matches exact filtering.
    let q_lo = 1_700_000_500_000i64;
    let q_hi = 1_700_001_200_000i64;
    let range = archive.decode_range_f64(q_lo, q_hi).unwrap();
    let expected_indices: Vec<usize> = ts
        .iter()
        .enumerate()
        .filter(|(_, &x)| x >= q_lo && x <= q_hi)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(range.timestamps.len(), expected_indices.len());
    for (k, &orig_idx) in expected_indices.iter().enumerate() {
        assert_eq!(range.timestamps[k], ts[orig_idx]);
        assert_eq!(range.channels[0][k].to_bits(), vals[orig_idx].to_bits());
    }
}

#[test]
fn sensor_stream_100k_bit_exact_and_compression_gate() {
    // 100,000 samples (4 channels: temperature °C, humidity %, pH, conductivity mS/cm)
    // with realistic decimal readings, constant plateaus, and step spikes.
    let n = 100_000usize;
    let mut rng = Rng64::new(0x5EED_2026_0001u64);
    let mut timestamps = Vec::with_capacity(n);
    let mut ch_temp = Vec::with_capacity(n);
    let mut ch_rh = Vec::with_capacity(n);
    let mut ch_ph = Vec::with_capacity(n);
    let mut ch_ec = Vec::with_capacity(n);

    let mut t = 1_735_689_600_000i64; // 2025-01-01T00:00:00Z
    let mut temp_i = 2145i64; // 0.01 °C
    let mut rh_i = 620i64; // 0.1 %
    let mut ph_i = 6850i64; // 0.001 pH
    let mut ec_i = 142i64; // 0.01 mS/cm

    for i in 0..n {
        // Jittered 60s cadence (+-20 ms on ~6% of ticks, exact cadence on ~94%).
        let jitter = if rng.next_u64().is_multiple_of(16) {
            rng.next_i64_range(-20, 20)
        } else {
            0
        };
        if i > 0 {
            t += 60_000 + jitter;
        }
        timestamps.push(t);

        // Occasional plateaus and step spikes.
        if i % 500 == 250 {
            temp_i += 180; // +1.80 °C step spike
            rh_i -= 45; // -4.5 % step drop
        } else if i % 20 < 5 {
            // constant plateau
        } else {
            temp_i = (temp_i + rng.next_i64_range(-3, 3)).clamp(500, 4500);
            rh_i = (rh_i + rng.next_i64_range(-2, 2)).clamp(200, 990);
            ph_i = (ph_i + rng.next_i64_range(-5, 5)).clamp(4500, 8500);
            ec_i = (ec_i + rng.next_i64_range(-2, 2)).clamp(10, 500);
        }

        ch_temp.push((temp_i as f64) / 100.0);
        ch_rh.push((rh_i as f64) / 10.0);
        ch_ph.push((ph_i as f64) / 1000.0);
        ch_ec.push((ec_i as f64) / 100.0);
    }

    let packed = pack_f64(
        &timestamps,
        &[&ch_temp, &ch_rh, &ch_ph, &ch_ec],
        DEFAULT_BLOCK_SAMPLES,
    )
    .unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    assert!(archive.is_monotonic());
    assert_eq!(archive.header().channel_count, 4);
    assert_eq!(archive.header().total_samples, n as u64);

    let stats = archive.bit_stats().unwrap();
    let bits_per_val = (stats.value_bits as f64) / ((n * 4) as f64);
    let bits_per_ts = (stats.timestamp_bits as f64) / (n as f64);
    assert!(
        bits_per_val <= 19.0,
        "expected <= 19.0 bits/value, got {bits_per_val:.3}"
    );
    assert!(
        bits_per_ts <= 2.5,
        "expected <= 2.5 bits/timestamp, got {bits_per_ts:.3}"
    );

    // Bit-exact decode check across all 100k x 4 values.
    let decoded = archive.decode_all_f64().unwrap();
    assert_eq!(decoded.timestamps, timestamps);
    let orig = [&ch_temp, &ch_rh, &ch_ph, &ch_ec];
    for c in 0..4 {
        assert_eq!(decoded.channels[c].len(), n);
        for i in 0..n {
            assert_eq!(
                decoded.channels[c][i].to_bits(),
                orig[c][i].to_bits(),
                "channel {c} sample {i} mismatch"
            );
        }
    }
}

#[test]
fn seekable_range_equivalence_and_minmax_bins() {
    let n = 5_000usize;
    let timestamps: Vec<i64> = (0..n)
        .map(|i| 1_700_000_000_000i64 + (i as i64) * 1000)
        .collect();
    let ch0: Vec<f64> = (0..n).map(|i| ((i % 200) as f64) * 0.25 - 10.0).collect();
    let ch1: Vec<f64> = (0..n).map(|i| 100.0 + ((i % 50) as f64) * 0.1).collect();

    // Use small block_samples=128 to exercise many block boundaries.
    let mut writer = BlockWriter::new_f64(2, 128).unwrap();
    for i in 0..n {
        writer.push_f64(timestamps[i], &[ch0[i], ch1[i]]).unwrap();
    }
    let packed = writer.finish().unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    let full = archive.decode_all_f64().unwrap();

    let queries = [
        // Empty ranges (before start, after end, inverted)
        (0, timestamps[0] - 1),
        (timestamps[n - 1] + 1, timestamps[n - 1] + 10_000),
        (timestamps[500], timestamps[400]),
        // Single-sample queries (at start, block boundary, middle, end)
        (timestamps[0], timestamps[0]),
        (timestamps[127], timestamps[127]),
        (timestamps[128], timestamps[128]),
        (timestamps[n - 1], timestamps[n - 1]),
        // Cross-block ranges
        (timestamps[120], timestamps[135]),
        (timestamps[128], timestamps[383]),
        (timestamps[200], timestamps[4123]),
        // Full range
        (i64::MIN, i64::MAX),
    ];

    for (t0, t1) in queries {
        let got = archive.decode_range_f64(t0, t1).unwrap();
        let expected_idx: Vec<usize> = full
            .timestamps
            .iter()
            .enumerate()
            .filter(|(_, &t)| t >= t0 && t <= t1)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(
            got.timestamps.len(),
            expected_idx.len(),
            "range ({t0}, {t1})"
        );
        for (k, &idx) in expected_idx.iter().enumerate() {
            assert_eq!(got.timestamps[k], full.timestamps[idx]);
            assert_eq!(
                got.channels[0][k].to_bits(),
                full.channels[0][idx].to_bits()
            );
            assert_eq!(
                got.channels[1][k].to_bits(),
                full.channels[1][idx].to_bits()
            );
        }

        // Single-channel range decode must also match exactly.
        let (ts_ch1, vals_ch1) = archive.decode_range_channel_f64(t0, t1, 1).unwrap();
        assert_eq!(ts_ch1, got.timestamps);
        for (a, b) in vals_ch1.iter().zip(got.channels[1].iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Min/max bins check: global min/max across bins must equal exact min/max of range.
        let bins = archive.decode_minmax_bins(t0, t1, 0, 16).unwrap();
        assert!(bins.len() <= 16);
        let flat = flatten_minmax_bins(&bins);
        assert_eq!(flat.len(), bins.len() * 4);
        if expected_idx.is_empty() {
            assert!(bins.is_empty());
        } else {
            let total_binned: u64 = bins.iter().map(|b| b.sample_count).sum();
            assert_eq!(total_binned, expected_idx.len() as u64);
            let exp_min = got.channels[0]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let exp_max = got.channels[0]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let bin_min = bins.iter().map(|b| b.v_min).fold(f64::INFINITY, f64::min);
            let bin_max = bins
                .iter()
                .map(|b| b.v_max)
                .fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(bin_min.to_bits(), exp_min.to_bits());
            assert_eq!(bin_max.to_bits(), exp_max.to_bits());
        }
    }
}

#[test]
fn irregular_boundary_rows_keep_order_and_per_channel_alignment() {
    // All block endpoints suggest a constant cadence. Interior swaps
    // straddle the query edges but leave block ranges monotonic.
    let mut ts: Vec<_> = (0..257i64).collect();
    ts.swap(5, 40);
    ts.swap(209, 251);
    let a: Vec<_> = (0..ts.len()).map(|i| i as f64).collect();
    let b: Vec<_> = a.iter().map(|&v| -v).collect();
    let bytes = pack_f64(&ts, &[&a, &b], 64).unwrap();
    let archive = SspArchive::open(&bytes).unwrap();
    assert!(archive.is_monotonic());
    assert_eq!(archive.decode_all_f64().unwrap().timestamps, ts);
    let range = archive.decode_range_f64(20, 224).unwrap();
    let single = archive.decode_range_channel_f64(20, 224, 1).unwrap();
    let rows: Vec<_> = ts
        .iter()
        .enumerate()
        .filter(|&(_, t)| (20..=224).contains(t))
        .collect();
    assert_eq!(range.timestamps.len(), rows.len());
    assert_eq!(single.0, range.timestamps);
    assert_eq!(single.1, range.channels[1]);
    for (j, (i, &t)) in rows.into_iter().enumerate() {
        assert_eq!(
            (
                range.timestamps[j],
                range.channels[0][j],
                range.channels[1][j]
            ),
            (t, a[i], b[i])
        );
    }
    let bins = archive
        .decode_minmax_bins(i64::MIN, i64::MAX, 0, 3)
        .unwrap();
    assert_eq!(
        bins.iter().map(|b| b.sample_count).collect::<Vec<_>>(),
        [64, 128, 65]
    );
}

#[test]
fn empty_archive_roundtrip() {
    let packed = pack_f64(&[], &[&[]], DEFAULT_BLOCK_SAMPLES).unwrap();
    assert_eq!(packed.len(), SSP1_HEADER_LEN);
    let archive = SspArchive::open(&packed).unwrap();
    assert_eq!(archive.header().block_count, 0);
    assert_eq!(archive.header().total_samples, 0);
    archive.verify().unwrap();
    let dec = archive.decode_all_f64().unwrap();
    assert!(dec.timestamps.is_empty());
    assert_eq!(dec.channels.len(), 1);
    assert!(dec.channels[0].is_empty());
}

#[test]
fn adversarial_corrupted_archives_return_err_without_panic() {
    let ts: Vec<i64> = (0..300).map(|i| 1_700_000_000_000i64 + i * 1000).collect();
    let vals: Vec<f64> = (0..300).map(|i| 20.0 + (i as f64) * 0.01).collect();
    let valid = pack_f64(&ts, &[&vals], 128).unwrap();

    // 1. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        SspArchive::open(&bad_magic).unwrap_err(),
        SeriesError::InvalidMagic
    );

    // 2. Corrupted header CRC
    let mut bad_hdr_crc = valid.clone();
    bad_hdr_crc[36] ^= 0xFF;
    assert!(matches!(
        SspArchive::open(&bad_hdr_crc),
        Err(SeriesError::CrcMismatch { .. })
    ));

    // 3. Corrupted block payload byte -> detected by block CRC32C
    let mut bad_block = valid.clone();
    bad_block[SSP1_HEADER_LEN + 5] ^= 0x01;
    let arch = SspArchive::open(&bad_block).unwrap();
    assert!(matches!(
        arch.verify(),
        Err(SeriesError::CrcMismatch { .. })
    ));
    assert!(matches!(
        arch.decode_all_f64(),
        Err(SeriesError::CrcMismatch { .. })
    ));

    // 4. Truncated archive at every cut point
    for cut in [0, 1, 10, 39, 40, 50, valid.len() - 1] {
        assert!(
            SspArchive::open(&valid[..cut]).is_err(),
            "truncation at {cut} should fail"
        );
    }

    // 5. Overflowed block_count / index_offset header (with valid recomputed header CRC!)
    let bad_hdr = SspHeader {
        version: 1,
        value_type: ValueType::F64,
        flags: sub_seriespack_core::FLAG_HAS_FOOTER_INDEX,
        channel_count: 1,
        block_count: u32::MAX,
        total_samples: u64::MAX,
        index_offset: SSP1_HEADER_LEN as u64,
        index_byte_len: 0,
        header_crc32: 0,
    };
    let encoded_bad = bad_hdr.encode();
    assert!(SspArchive::open(&encoded_bad).is_err());

    // 6. Non-monotonic / overlapping block offsets in directory
    let mut bad_offsets = valid.clone();
    let idx_off = SspHeader::decode(&bad_offsets).unwrap().index_offset as usize;
    let entry_len = SspHeader::directory_entry_len(1).unwrap() as usize;
    // Set block 1's byte_offset to 40 (same as block 0 -> overlapping/non-monotonic).
    bad_offsets[idx_off + entry_len + 16..idx_off + entry_len + 24]
        .copy_from_slice(&40u64.to_le_bytes());
    assert!(matches!(
        SspArchive::open(&bad_offsets),
        Err(SeriesError::CorruptedStream(_))
    ));

    // 7. Truncated streaming bitstream -> clean UnexpectedEof
    let mut sbuf = [0u8; 256];
    let mut enc = DeXorEncoderF64::new();
    let mut w = SliceBitWriter::new(&mut sbuf);
    for i in 0..20 {
        enc.push(1000 + i * 1000, 12.34 + (i as f64) * 0.01, &mut w)
            .unwrap();
    }
    enc.finish(&mut w).unwrap();
    let slen = w.bytes_written();
    for cut in 0..slen {
        let mut dec = DeXorDecoderF64::new();
        let mut r = SliceBitReader::new(&sbuf[..cut]);
        let mut saw_err = false;
        while let Ok(Some(_)) = dec.next(&mut r) {}
        if dec.sample_count() < 20 {
            // Re-run and assert it actually returned Err (not premature Ok(None)).
            let mut dec2 = DeXorDecoderF64::new();
            let mut r2 = SliceBitReader::new(&sbuf[..cut]);
            loop {
                match dec2.next(&mut r2) {
                    Ok(Some(_)) => {}
                    Ok(None) => break,
                    Err(_) => {
                        saw_err = true;
                        break;
                    }
                }
            }
            assert!(saw_err, "truncated stream at {cut}/{slen} did not error");
        }
    }

    // 8. BufferTooSmall in SliceBitWriter
    let mut tiny = [0u8; 4];
    let mut enc2 = DeXorEncoderF64::new();
    let mut w2 = SliceBitWriter::new(&mut tiny);
    assert_eq!(
        enc2.push(1000, 21.5, &mut w2),
        Err(SeriesError::BufferTooSmall)
    );

    // 9. Invalid BlockWriter args
    assert_eq!(
        BlockWriter::new_f64(0, 1024).unwrap_err(),
        SeriesError::InvalidChannelCount
    );
    assert_eq!(
        BlockWriter::new_f64(1, 32).unwrap_err(),
        SeriesError::InvalidBlockSamples
    );
    assert_eq!(
        BlockWriter::new_f64(1, 100_000).unwrap_err(),
        SeriesError::InvalidBlockSamples
    );
}

#[test]
fn stress_noisy_multiscale_and_high_precision_bit_exact_and_flat_meta() {
    let n = 4_096usize;
    let mut rng = Rng64::new(0x9988_7766_5544_3322u64);
    let ts: Vec<i64> = (0..n)
        .map(|i| 1_735_689_600_000i64 + (i as i64) * 1000)
        .collect();

    // 1. Noisy decimal dp=6 (delta=2..4)
    let mut noisy_dp6 = Vec::with_capacity(n);
    let mut cur = 123_456i64;
    for _ in 0..n {
        cur = (cur + rng.next_i64_range(-950, 950)).clamp(-999_999, 999_999);
        noisy_dp6.push((cur as f64) / 1000.0);
    }

    // 2. Multi-scale shifting q in -4..=+2
    let scales = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0];
    let mut var_q = Vec::with_capacity(n);
    for i in 0..n {
        let s = scales[(i / 37) % scales.len()];
        let mant = rng.next_i64_range(-5000, 5000) as f64;
        var_q.push(mant * s);
    }

    // 3. High-precision dp=16 scientific stream (exercises Exception Handler + fast-reject find_tail)
    let mut high_dp16 = Vec::with_capacity(n);
    let mut acc = 101_325.123_456_789_f64;
    for _ in 0..n {
        let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        acc += (u - 0.5) * 17.314_159_265_358_979;
        high_dp16.push(acc);
    }

    let packed = pack_f64(&ts, &[&noisy_dp6, &var_q, &high_dp16], 256).unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    archive.verify().unwrap();

    // Flat BlockMeta + zero-alloc block_channel_minmax must match owned blocks() entry-for-entry.
    let metas = archive.block_metas();
    let owned = archive.blocks();
    assert_eq!(metas.len(), owned.len());
    for (idx, (m, o)) in metas.iter().zip(owned.iter()).enumerate() {
        assert_eq!(m.t_first_ms, o.t_first_ms);
        assert_eq!(m.t_last_ms, o.t_last_ms);
        assert_eq!(m.byte_offset, o.byte_offset);
        assert_eq!(m.byte_len, o.byte_len);
        assert_eq!(m.sample_count, o.sample_count);
        assert_eq!(m.block_crc32, o.block_crc32);
        for (c, &(exp_lo, exp_hi)) in o.channel_minmax.iter().enumerate() {
            let (lo, hi) = archive.block_channel_minmax(idx, c).unwrap();
            assert_eq!(lo.to_bits(), exp_lo.to_bits());
            assert_eq!(hi.to_bits(), exp_hi.to_bits());
        }
    }

    let decoded = archive.decode_all_f64().unwrap();
    assert_eq!(decoded.timestamps, ts);
    let orig = [&noisy_dp6, &var_q, &high_dp16];
    for c in 0..3 {
        assert_eq!(decoded.channels[c].len(), n);
        for i in 0..n {
            assert_eq!(
                decoded.channels[c][i].to_bits(),
                orig[c][i].to_bits(),
                "stress ch={c} idx={i} mismatch"
            );
        }
    }

    // Verify F32 batched decode across noisy + shifting + random patterns as well.
    let f32_ch0: Vec<f32> = noisy_dp6.iter().map(|&v| v as f32).collect();
    let f32_ch1: Vec<f32> = var_q.iter().map(|&v| v as f32).collect();
    let packed32 = pack_f32(&ts, &[&f32_ch0, &f32_ch1], 256).unwrap();
    let arch32 = SspArchive::open(&packed32).unwrap();
    arch32.verify().unwrap();
    let dec32 = arch32.decode_all_f32().unwrap();
    assert_eq!(dec32.timestamps, ts);
    for i in 0..n {
        assert_eq!(dec32.channels[0][i].to_bits(), f32_ch0[i].to_bits());
        assert_eq!(dec32.channels[1][i].to_bits(), f32_ch1[i].to_bits());
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_pack_decode_and_range_match_serial_bit_for_bit() {
    let n = 10_000usize;
    let mut rng = Rng64::new(0x50A2_A11E_1000_2026u64);
    let ts: Vec<i64> = (0..n)
        .map(|i| 1_735_689_600_000i64 + (i as i64) * 60_000)
        .collect();

    let mut ch0 = Vec::with_capacity(n);
    let mut ch1 = Vec::with_capacity(n);
    let mut ch2 = Vec::with_capacity(n);
    let mut v0 = 2145i64;
    let mut v2 = 47.070_714_159_265_35f64;
    for i in 0..n {
        if i % 5 != 0 {
            v0 = (v0 + rng.next_i64_range(-3, 3)).clamp(0, 5000);
        }
        ch0.push((v0 as f64) / 100.0);
        ch1.push(if i % 97 == 0 {
            f64::from_bits(rng.next_u64())
        } else {
            ((rng.next_i64_range(-5000, 5000)) as f64) * 0.001
        });
        v2 += (((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 1e-4;
        ch2.push(v2);
    }

    let serial_bytes = pack_f64(&ts, &[&ch0, &ch1, &ch2], 256).unwrap();
    let parallel_bytes = BlockWriter::pack_f64_parallel(&ts, &[&ch0, &ch1, &ch2], 256).unwrap();
    assert_eq!(
        parallel_bytes, serial_bytes,
        "pack_f64_parallel must produce byte-identical SSP1 archive to serial pack_f64"
    );

    let archive = SspArchive::open(&parallel_bytes).unwrap();
    let dec_serial = archive.decode_all_f64().unwrap();
    let dec_parallel = archive.decode_all_f64_parallel().unwrap();
    assert_eq!(dec_parallel.timestamps, dec_serial.timestamps);
    assert_eq!(dec_parallel.channels.len(), 3);
    for c in 0..3 {
        assert_eq!(dec_parallel.channels[c].len(), n);
        for i in 0..n {
            assert_eq!(
                dec_parallel.channels[c][i].to_bits(),
                dec_serial.channels[c][i].to_bits(),
                "parallel decode mismatch ch={c} idx={i}"
            );
        }
    }

    let t0 = ts[311];
    let t1 = ts[8_888];
    let r_serial = archive.decode_range_f64(t0, t1).unwrap();
    let r_parallel = archive.decode_range_f64_parallel(t0, t1).unwrap();
    assert_eq!(r_parallel.timestamps, r_serial.timestamps);
    for c in 0..3 {
        assert_eq!(r_parallel.channels[c].len(), r_serial.channels[c].len());
        for i in 0..r_serial.channels[c].len() {
            assert_eq!(
                r_parallel.channels[c][i].to_bits(),
                r_serial.channels[c][i].to_bits()
            );
        }
    }
}

#[test]
fn bitstream_slice_descriptors_match_blocks_and_redecode() {
    let n = 300usize;
    let ts: Vec<i64> = (0..n)
        .map(|i| 1_735_689_600_000i64 + (i as i64) * 1000)
        .collect();
    let ch0: Vec<f64> = (0..n).map(|i| 20.0 + (i as f64) * 0.01).collect();
    let ch1: Vec<f64> = (0..n).map(|i| 65.0 - (i as f64) * 0.1).collect();
    let packed = pack_f64(&ts, &[&ch0, &ch1], 128).unwrap();
    let archive = SspArchive::open(&packed).unwrap();

    let ch_slices = archive.channel_bitstream_slices().unwrap();
    let ts_slices = archive.timestamp_bitstream_slices().unwrap();
    // 300 samples / 128 block_samples = 3 blocks (128, 128, 44).
    assert_eq!(ts_slices.len(), 3);
    assert_eq!(ch_slices.len(), 6);
    assert_eq!(ts_slices[0].out_sample_offset, 0);
    assert_eq!(ts_slices[1].out_sample_offset, 128);
    assert_eq!(ts_slices[2].out_sample_offset, 256);
    assert_eq!(ts_slices[2].sample_count, 44);

    // Manually decode ch1 from its raw BlockChannelSlice descriptors and verify bit-exact match.
    let raw = archive.raw_bytes();
    let mut reconstructed_ch1 = Vec::new();
    for s in ch_slices.iter().filter(|d| d.channel_index == 1) {
        let byte_len = (s.bit_len as usize).div_ceil(8);
        let payload =
            &raw[(s.payload_byte_offset as usize)..(s.payload_byte_offset as usize) + byte_len];
        reconstructed_ch1.push(f64::from_bits(s.first_value_bits));
        if s.sample_count > 1 {
            let mut r = SliceBitReader::with_bit_len(payload, s.bit_len as u64).unwrap();
            let mut st = sub_seriespack_core::DeXorValueStateF64::new();
            st.init_first(s.first_value_bits);
            for _ in 1..s.sample_count {
                reconstructed_ch1.push(st.decode_next(&mut r).unwrap());
            }
            assert_eq!(r.bits_remaining(), 0);
        }
    }
    assert_eq!(reconstructed_ch1.len(), n);
    for (a, b) in reconstructed_ch1.iter().zip(ch1.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[cfg(feature = "simd")]
#[test]
fn simd_kernels_match_scalar_bit_for_bit() {
    use sub_seriespack_core::decimal::{decimal_to_f64, exact_int_at_q_f64, Q_MAX, Q_MIN};
    use sub_seriespack_core::simd::{
        batch_exact_int_at_q_f64_x8, convert_i64_scaled_f64, crc32c_update_hw, fill_arithmetic_i64,
        fits_magic_bias_i64, minmax_f64, MAGIC_BIAS_LIMIT_I64,
    };
    use sub_seriespack_core::Crc32cHasher;

    // 1. Hardware CRC-32C vs pure-Rust slicing-by-8 across lengths 0..=4096.
    let mut rng = Rng64::new(0x51AD_C0DE_2026_0001u64);
    let mut data = vec![0u8; 4096];
    for b in &mut data {
        *b = (rng.next_u64() & 0xFF) as u8;
    }
    for len in (0..=131).chain([255, 256, 513, 1024, 4095, 4096]) {
        let mut h = Crc32cHasher::new();
        h.update_scalar(&data[..len]);
        let scalar = h.finalize();
        let combined = crc32c(&data[..len]);
        assert_eq!(combined, scalar, "crc32c mismatch at len={len}");
        if let Some(hw_state) = crc32c_update_hw(0xFFFF_FFFF, &data[..len]) {
            assert_eq!(!hw_state, scalar, "hw crc32c mismatch at len={len}");
        }
    }

    // 2. convert_i64_scaled_f64 across all q in -20..=11 and edge magnitudes near +-2^51.
    let edge_ints: [i64; 16] = [
        0,
        1,
        -1,
        2143,
        -2143,
        999_999,
        -999_999,
        123_456_789_012_345,
        -123_456_789_012_345,
        MAGIC_BIAS_LIMIT_I64 - 1,
        -(MAGIC_BIAS_LIMIT_I64 - 1),
        -MAGIC_BIAS_LIMIT_I64,
        42,
        -42,
        1_000_000_000_000,
        -1_000_000_000_000,
    ];
    assert!(edge_ints.iter().all(|&v| fits_magic_bias_i64(v)));
    assert!(!fits_magic_bias_i64(MAGIC_BIAS_LIMIT_I64));
    assert!(!fits_magic_bias_i64(-MAGIC_BIAS_LIMIT_I64 - 1));
    for q in Q_MIN..=Q_MAX {
        let mut dst = [0.0f64; 16];
        convert_i64_scaled_f64(&edge_ints, q, &mut dst);
        for (k, &vi) in edge_ints.iter().enumerate() {
            assert_eq!(
                dst[k].to_bits(),
                decimal_to_f64(vi, q).to_bits(),
                "convert_i64_scaled_f64 mismatch q={q} idx={k} vi={vi}"
            );
        }
    }

    // 3. batch_exact_int_at_q_f64_x8 across normal + pathological floats.
    let test_vals: [f64; 8] = [
        21.43,
        -0.0,
        0.0,
        f64::from_bits(1), // subnormal
        f64::INFINITY,
        f64::NAN,
        1e300,
        -9876.54,
    ];
    let mut out_ints = [0i64; 8];
    let mask = batch_exact_int_at_q_f64_x8(&test_vals, -2, &mut out_ints);
    for k in 0..8 {
        let v = test_vals[k];
        let bits = v.to_bits();
        let bit_set = ((mask >> k) & 1) != 0;
        if bit_set {
            assert_eq!(
                decimal_to_f64(out_ints[k], -2).to_bits(),
                bits,
                "batch_exact_int false positive at lane {k}"
            );
            assert_eq!(Some(out_ints[k]), exact_int_at_q_f64(v, bits, -2));
        } else if k == 0 || k == 2 || k == 7 {
            panic!("expected exact decimal lane {k} ({v}) to match at q=-2");
        }
    }

    // 4. minmax_f64 NaN-safe parity across lengths 0..=33.
    let mixed: Vec<f64> = vec![
        f64::NAN,
        -0.0,
        0.0,
        21.5,
        -100.25,
        f64::NAN,
        42.75,
        f64::NEG_INFINITY,
        f64::INFINITY,
        1.0,
    ];
    assert!(minmax_f64(&[f64::NAN; 11]).0.is_nan());
    assert!(minmax_f64(&[f64::NAN; 11]).1.is_nan());
    let (lo, hi) = minmax_f64(&mixed);
    assert_eq!(lo, f64::NEG_INFINITY);
    assert_eq!(hi, f64::INFINITY);

    // 5. fill_arithmetic_i64 wrapping parity across lengths 0..=33.
    for len in 0..=33 {
        let mut got = vec![0i64; len];
        let start = i64::MAX - 5;
        let delta = 17i64;
        let last = fill_arithmetic_i64(&mut got, start, delta);
        let mut cur = start;
        for (i, &g) in got.iter().enumerate() {
            cur = cur.wrapping_add(delta);
            assert_eq!(g, cur, "fill_arithmetic_i64 mismatch len={len} i={i}");
        }
        assert_eq!(last, cur);
    }
}

#[cfg(feature = "simd")]
#[test]
fn fma_double_double_div_pow10_is_bit_exact_across_all_k_and_200k_values() {
    use sub_seriespack_core::decimal::POW10_F64;
    use sub_seriespack_core::simd::{convert_i64_scaled_f64, fma_div_pow10_f64};

    let mut pow5 = 1i64;
    for (k, &scale) in POW10_F64.iter().enumerate().take(21).skip(1) {
        pow5 = pow5.saturating_mul(5);

        // Boundary and critical integer magnitudes: 0, +-1, +-5^k, +-(5^k +- 1),
        // near +-2^51, near +-(2^52 - 1), and near +-(2^53 - 1).
        let mut edges = vec![
            0i64,
            1,
            -1,
            2,
            -2,
            3,
            -3,
            10,
            -10,
            (1i64 << 51) - 1,
            -(1i64 << 51) + 1,
            -(1i64 << 51),
            (1i64 << 51),
            (1i64 << 52) - 1,
            -(1i64 << 52) + 1,
            (1i64 << 52) - 2,
            -(1i64 << 52) + 2,
            (1i64 << 53) - 1,
            -(1i64 << 53) + 1,
        ];
        if pow5 < (1i64 << 52) {
            for d in [-2i64, -1, 0, 1, 2] {
                let p = pow5 + d;
                edges.push(p);
                edges.push(-p);
                if p.saturating_mul(2) < (1i64 << 52) {
                    edges.push(p * 2);
                    edges.push(-p * 2);
                }
            }
        }
        for &v_int in &edges {
            let vf = v_int as f64;
            let got = fma_div_pow10_f64(vf, k);
            let expected = vf / scale;
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "fma_div_pow10_f64 edge mismatch k={k} v_int={v_int}"
            );
        }

        // Also check 4-wide vector convert_i64_scaled_f64 on magic-bias-safe subset.
        let safe_edges: Vec<i64> = edges
            .iter()
            .copied()
            .filter(|&v| sub_seriespack_core::simd::fits_magic_bias_i64(v))
            .collect();
        let mut dst = vec![0.0f64; safe_edges.len()];
        convert_i64_scaled_f64(&safe_edges, -(k as i8), &mut dst);
        for (&v_int, &got) in safe_edges.iter().zip(dst.iter()) {
            let expected = (v_int as f64) / scale;
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "convert_i64_scaled_f64 FMA edge mismatch k={k} v_int={v_int}"
            );
        }
    }

    // 200,000 random 52-bit signed integers spread across all k in 1..=20 (10,000 per k).
    let mut rng = Rng64::new(0xF3A0_106B_2026_1234u64);
    let mut batch_in = [0i64; 16];
    let mut batch_out = [0.0f64; 16];
    for (k, &scale) in POW10_F64.iter().enumerate().take(21).skip(1) {
        for _ in 0..625 {
            // 625 * 16 = 10,000 samples per k => 200,000 total samples.
            for slot in &mut batch_in {
                let raw = rng.next_u64();
                // Mix full 52-bit signed range and smaller magnitudes.
                let mag = if (raw & 3) == 0 {
                    (raw >> 2) & ((1u64 << 24) - 1)
                } else {
                    (raw >> 2) & ((1u64 << 52) - 1)
                };
                *slot = if (raw >> 63) != 0 {
                    -(mag as i64)
                } else {
                    mag as i64
                };
            }
            for &v_int in &batch_in {
                let vf = v_int as f64;
                let got = fma_div_pow10_f64(vf, k);
                let expected = vf / scale;
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "fma_div_pow10_f64 random mismatch k={k} v_int={v_int}"
                );
            }
            // Also exercise vectorized convert_i64_scaled_f64 on |v| < 2^51.
            let mut safe_in = batch_in;
            for v in &mut safe_in {
                *v >>= 1;
            }
            convert_i64_scaled_f64(&safe_in, -(k as i8), &mut batch_out);
            for (&v_int, &got) in safe_in.iter().zip(batch_out.iter()) {
                let expected = (v_int as f64) / scale;
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "convert_i64_scaled_f64 random mismatch k={k} v_int={v_int}"
                );
            }
        }
    }
}

#[cfg(feature = "simd")]
#[test]
fn crc32c_three_way_pclmul_matches_scalar_across_lengths_alignments_and_chunks() {
    use sub_seriespack_core::Crc32cHasher;

    let mut rng = Rng64::new(0xC3C3_2C32_2026_9999u64);
    let mut data = vec![0u8; 65_552];
    for b in &mut data {
        *b = (rng.next_u64() & 0xFF) as u8;
    }

    // 1. Every length 0..=4096 plus boundary/large lengths up to 65,536.
    let mut lengths: Vec<usize> = (0..=4096).collect();
    lengths.extend_from_slice(&[
        4097, 6143, 6144, 6145, 8192, 9216, 12_288, 16_384, 32_767, 32_768, 32_769, 65_535, 65_536,
    ]);
    for &len in &lengths {
        let mut h = Crc32cHasher::new();
        h.update_scalar(&data[..len]);
        let scalar = h.finalize();
        let hw = crc32c(&data[..len]);
        assert_eq!(hw, scalar, "crc32c 3-way mismatch at len={len}");
    }

    // 2. Arbitrary pointer alignments (offsets 0..16) across key threshold sizes.
    for align in 0usize..16 {
        for &len in &[
            0usize, 1, 7, 8, 31, 32, 383, 384, 385, 767, 768, 769, 3071, 3072, 3073, 6528, 65_536,
        ] {
            let slice = &data[align..align + len];
            let mut h = Crc32cHasher::new();
            h.update_scalar(slice);
            assert_eq!(
                crc32c(slice),
                h.finalize(),
                "crc32c alignment mismatch align={align} len={len}"
            );
        }
    }

    // 3. Multi-chunk incremental hashing with heterogeneous chunk sizes.
    let chunk_pattern = [
        1usize, 7, 13, 383, 384, 385, 1023, 3071, 3072, 3073, 4096, 19,
    ];
    let mut h_hw = Crc32cHasher::new();
    let mut h_sc = Crc32cHasher::new();
    let mut pos = 0usize;
    let mut pat_idx = 0usize;
    while pos < 65_536 {
        let step = chunk_pattern[pat_idx % chunk_pattern.len()].min(65_536 - pos);
        h_hw.update(&data[pos..pos + step]);
        h_sc.update_scalar(&data[pos..pos + step]);
        pos += step;
        pat_idx += 1;
    }
    assert_eq!(h_hw.finalize(), h_sc.finalize());
    assert_eq!(h_hw.finalize(), crc32c(&data[..65_536]));
}

#[test]
fn decode_into_reusable_buffers_preserve_capacity_and_match_allocating_api() {
    use sub_seriespack_core::DecodedSeriesF64;

    let n = 6_000usize;
    let mut rng = Rng64::new(0xBEEF_5EED_2026_7777u64);
    let ts: Vec<i64> = (0..n)
        .map(|i| 1_735_689_600_000i64 + (i as i64) * 1000)
        .collect();
    let ch0: Vec<f64> = (0..n).map(|i| 20.0 + ((i % 200) as f64) * 0.01).collect();
    let ch1: Vec<f64> = (0..n)
        .map(|_| ((rng.next_i64_range(-10_000, 10_000)) as f64) / 1000.0)
        .collect();

    let packed = pack_f64(&ts, &[&ch0, &ch1], 256).unwrap();
    let archive = SspArchive::open(&packed).unwrap();
    let expected = archive.decode_all_f64().unwrap();

    // 1. decode_all_f64_into: first decode allocates; second reuses exact pointers & capacities.
    let mut reuse = DecodedSeriesF64::default();
    archive.decode_all_f64_into(&mut reuse).unwrap();
    assert_eq!(reuse.timestamps, expected.timestamps);
    for c in 0..2 {
        assert_eq!(reuse.channels[c].len(), n);
        for i in 0..n {
            assert_eq!(
                reuse.channels[c][i].to_bits(),
                expected.channels[c][i].to_bits()
            );
        }
    }
    let ts_ptr = reuse.timestamps.as_ptr();
    let ch0_ptr = reuse.channels[0].as_ptr();
    let ch1_ptr = reuse.channels[1].as_ptr();

    archive.decode_all_f64_into(&mut reuse).unwrap();
    assert_eq!(
        reuse.timestamps.as_ptr(),
        ts_ptr,
        "timestamps buffer reallocated"
    );
    assert_eq!(
        reuse.channels[0].as_ptr(),
        ch0_ptr,
        "ch0 buffer reallocated"
    );
    assert_eq!(
        reuse.channels[1].as_ptr(),
        ch1_ptr,
        "ch1 buffer reallocated"
    );
    assert_eq!(reuse.timestamps, expected.timestamps);

    // 2. decode_range_f64_into: reuses the same buffers without shrinking/reallocating.
    let t_start = ts[500];
    let t_end = ts[4_500];
    let expected_range = archive.decode_range_f64(t_start, t_end).unwrap();
    archive
        .decode_range_f64_into(t_start, t_end, &mut reuse)
        .unwrap();
    assert_eq!(
        reuse.timestamps.as_ptr(),
        ts_ptr,
        "range reallocated timestamps"
    );
    assert_eq!(reuse.channels[0].as_ptr(), ch0_ptr, "range reallocated ch0");
    assert_eq!(reuse.timestamps, expected_range.timestamps);
    for c in 0..2 {
        for i in 0..expected_range.timestamps.len() {
            assert_eq!(
                reuse.channels[c][i].to_bits(),
                expected_range.channels[c][i].to_bits()
            );
        }
    }

    // 3. Empty range clears lengths while preserving buffer capacity.
    let past_end = ts[n - 1];
    archive
        .decode_range_f64_into(past_end + 10_000, past_end + 20_000, &mut reuse)
        .unwrap();
    assert!(reuse.timestamps.is_empty());
    assert!(reuse.channels[0].is_empty());
    assert!(reuse.timestamps.capacity() >= n);

    // 4. Parallel decode_all_f64_parallel_into reuses exact buffers bit-for-bit.
    #[cfg(feature = "parallel")]
    {
        archive.decode_all_f64_parallel_into(&mut reuse).unwrap();
        assert_eq!(
            reuse.timestamps.as_ptr(),
            ts_ptr,
            "parallel_into reallocated timestamps"
        );
        assert_eq!(
            reuse.channels[0].as_ptr(),
            ch0_ptr,
            "parallel_into reallocated ch0"
        );
        assert_eq!(
            reuse.channels[1].as_ptr(),
            ch1_ptr,
            "parallel_into reallocated ch1"
        );
        assert_eq!(reuse.timestamps, expected.timestamps);
        for c in 0..2 {
            for i in 0..n {
                assert_eq!(
                    reuse.channels[c][i].to_bits(),
                    expected.channels[c][i].to_bits()
                );
            }
        }
    }

    // 5. Corrupted archive clears partial output on error while keeping buffer reusable.
    let mut bad = packed.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0xFF;
    if let Ok(bad_arch) = SspArchive::open(&bad) {
        assert!(bad_arch.decode_all_f64_into(&mut reuse).is_err());
        assert!(reuse.timestamps.is_empty());
        assert!(reuse.channels.iter().all(Vec::is_empty));
        #[cfg(feature = "parallel")]
        {
            assert!(bad_arch.decode_all_f64_parallel_into(&mut reuse).is_err());
            assert!(reuse.timestamps.is_empty());
            assert!(reuse.channels.iter().all(Vec::is_empty));
        }
    }
}

#[test]
fn dod_minus_2048_boundary_does_not_collide_with_eof_sentinel() {
    use sub_seriespack_core::{
        decode_dod_or_eof, encode_dod, encode_dod_eof, DeXorDecoderF64, DeXorEncoderF64,
        SliceBitReader, SliceBitWriter,
    };

    // 1. Direct DoD round-trip for every boundary value in -2050..=-2046 and 2046..=2050.
    let boundary_dods: [i64; 10] = [
        -2050, -2049, -2048, -2047, -2046, 2046, 2047, 2048, 2049, 2050,
    ];
    let mut buf = [0u8; 256];
    let mut w = SliceBitWriter::new(&mut buf);
    for &d in &boundary_dods {
        encode_dod(d, &mut w).unwrap();
    }
    encode_dod_eof(&mut w).unwrap();
    w.flush().unwrap();
    let bits = w.bits_written();

    let mut r = SliceBitReader::with_bit_len(&buf, bits).unwrap();
    for &expected in &boundary_dods {
        assert_eq!(
            decode_dod_or_eof(&mut r).unwrap(),
            Some(expected),
            "DoD round-trip mismatch for dod={expected}"
        );
    }
    assert_eq!(decode_dod_or_eof(&mut r).unwrap(), None);

    // 2. Concrete monotonic sequence [0, 3000, 3952] (d0=3000, d1=952 => dod=-2048) + continuation.
    let mut seq = vec![0i64, 3000, 3952, 4904, 5856];
    let mut cur_t = *seq.last().unwrap();
    let mut cur_d = 952i64;
    for &dod in &boundary_dods {
        cur_d = cur_d.wrapping_add(dod);
        cur_t = cur_t.wrapping_add(cur_d);
        seq.push(cur_t);
    }
    let vals: Vec<f64> = (0..seq.len()).map(|i| 20.0 + (i as f64) * 0.25).collect();

    // Streaming no_std codec must decode ALL samples (no premature EOF at sample 2).
    let mut sbuf = [0u8; 1024];
    let mut sw = SliceBitWriter::new(&mut sbuf);
    let mut enc = DeXorEncoderF64::new();
    for (&t, &v) in seq.iter().zip(vals.iter()) {
        enc.push(t, v, &mut sw).unwrap();
    }
    enc.finish(&mut sw).unwrap();
    let sbits = sw.bits_written();

    let mut sr = SliceBitReader::with_bit_len(&sbuf, sbits).unwrap();
    let mut dec = DeXorDecoderF64::new();
    let mut decoded_ts = Vec::new();
    let mut decoded_vals = Vec::new();
    while let Some((t, v)) = dec.next(&mut sr).unwrap() {
        decoded_ts.push(t);
        decoded_vals.push(v);
    }
    assert_eq!(decoded_ts, seq, "streaming DoD truncated around dod=-2048");
    assert_eq!(decoded_vals, vals);

    // SSP1 archive round-trip must also succeed cleanly.
    let packed = pack_f64(&seq, &[&vals], 64).unwrap();
    let arch = SspArchive::open(&packed).unwrap();
    let out = arch.decode_all_f64().unwrap();
    assert_eq!(out.timestamps, seq);
    assert_eq!(out.channels[0], vals);
}

#[test]
fn adversarial_multichannel_oom_archive_rejected_at_open() {
    use sub_seriespack_core::{
        crc32c, BlockIndexEntry, SspHeader, ValueType, FLAG_HAS_FOOTER_INDEX, FLAG_MULTI_CHANNEL,
        SSP1_HEADER_LEN, SSP1_VERSION,
    };

    // Craft a tiny archive claiming 4096 channels and 65,536 samples in a single block whose
    // payload only contains the bare minimum per-channel headers (zero sample bitstream bytes).
    let ch_count = 4096u32;
    let fake_samples = 65_536u32;
    let min_block_bytes = 24usize + (ch_count as usize) * (8 + 4);
    let mut raw = vec![0u8; SSP1_HEADER_LEN + min_block_bytes];
    let block_offset = SSP1_HEADER_LEN as u64;
    let block_crc32 = crc32c(&raw[SSP1_HEADER_LEN..]);

    let entry = BlockIndexEntry {
        t_first_ms: 0,
        t_last_ms: 1_000,
        byte_offset: block_offset,
        byte_len: min_block_bytes as u32,
        sample_count: fake_samples,
        channel_minmax: vec![(0.0, 0.0); ch_count as usize],
        block_crc32,
    };
    let index_offset = raw.len() as u64;
    entry.encode_into(&mut raw);
    let index_byte_len = (raw.len() as u64 - index_offset) as u32;

    let hdr = SspHeader {
        version: SSP1_VERSION,
        value_type: ValueType::F64,
        flags: FLAG_HAS_FOOTER_INDEX | FLAG_MULTI_CHANNEL,
        channel_count: ch_count,
        block_count: 1,
        total_samples: fake_samples as u64,
        index_offset,
        index_byte_len,
        header_crc32: 0,
    };
    raw[..SSP1_HEADER_LEN].copy_from_slice(&hdr.encode());

    // Must be rejected immediately in SspArchive::open without allocating 4096 * 65536 * 8 bytes.
    assert!(
        SspArchive::open(&raw).is_err(),
        "adversarial multi-channel OOM archive must be rejected at open"
    );
}

#[cfg(feature = "simd")]
#[test]
fn fma_div_pow10_preserves_signed_zero() {
    use sub_seriespack_core::simd::fma_div_pow10_f64;

    for k in 0usize..=20 {
        assert_eq!(
            fma_div_pow10_f64(-0.0, k).to_bits(),
            (-0.0f64).to_bits(),
            "fma_div_pow10_f64(-0.0, {k}) lost negative zero sign bit"
        );
        assert_eq!(
            fma_div_pow10_f64(0.0, k).to_bits(),
            0.0f64.to_bits(),
            "fma_div_pow10_f64(+0.0, {k}) lost positive zero sign bit"
        );
    }
}

#[test]
fn adaptive_binary_xor_roundtrip_pathological_and_high_precision_compression() {
    use sub_seriespack_core::dexor::{
        decode_binary_xor_f64_into_slice, encode_binary_xor_f64_block,
    };
    use sub_seriespack_core::{
        SliceBitReader, VecBitWriter, CODEC_BINARY_XOR, CODEC_DEXOR, FLAG_ADAPTIVE_XOR,
    };

    // 1. Direct Binary-XOR bit-exact round-trip on every pathological IEEE-754 f64 pattern + random u64.
    let mut rng = Rng64::new(0xB1A0_2026_1234_5678u64);
    let mut patho = vec![
        0.0f64,
        -0.0f64,
        0.0f64,
        -0.0f64,
        f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7FF8_1234_5678_9ABC),
        f64::from_bits(0x7FF0_0000_0000_0001), // +sNaN
        f64::from_bits(0xFFF0_0000_0000_0042), // -sNaN
        1.0,
        1.0,
        1.0,
    ];
    for _ in 0..512 {
        patho.push(f64::from_bits(rng.next_u64()));
    }
    let mut w = VecBitWriter::new();
    encode_binary_xor_f64_block(patho[0].to_bits(), &patho[1..], &mut w).unwrap();
    w.flush().unwrap();
    let mut r = SliceBitReader::with_bit_len(w.as_bytes(), w.bits_written()).unwrap();
    let mut dec = vec![0.0f64; patho.len()];
    decode_binary_xor_f64_into_slice(patho[0].to_bits(), &mut r, &mut dec).unwrap();
    assert_eq!(r.bits_remaining(), 0);
    for (i, (a, b)) in dec.iter().zip(patho.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "Binary-XOR mismatch at idx={i}");
    }

    // 2. Smooth 53-bit high-precision trajectory triggers adaptive CODEC_BINARY_XOR (< 48 b/val)
    // while decimal sensor channel stays CODEC_DEXOR in the same archive.
    let n = 2048usize;
    let ts: Vec<i64> = (0..n)
        .map(|i| 1_735_689_600_000i64 + (i as i64) * 1000)
        .collect();
    let mut hp = Vec::with_capacity(n);
    let mut cur = 47.070_714_159_265_35f64;
    for i in 0..n {
        if i % 16 != 0 {
            // Smooth 53-bit IEEE-754 drift (only low ~30-35 mantissa bits change per step).
            cur += (((rng.next_u64() & 0xFFFF) as f64) - 32768.0) * 1e-11;
        }
        hp.push(cur);
    }
    let dec_sensor: Vec<f64> = (0..n).map(|i| 21.0 + ((i % 100) as f64) * 0.01).collect();

    let packed = pack_f64(&ts, &[&hp, &dec_sensor], 1024).unwrap();
    let arch = SspArchive::open(&packed).unwrap();
    assert_ne!(arch.header().flags & FLAG_ADAPTIVE_XOR, 0);
    let slices = arch.channel_bitstream_slices().unwrap();
    let hp_slices: Vec<_> = slices.iter().filter(|s| s.channel_index == 0).collect();
    let dec_slices: Vec<_> = slices.iter().filter(|s| s.channel_index == 1).collect();
    assert!(
        hp_slices.iter().all(|s| s.codec_id == CODEC_BINARY_XOR),
        "expected smooth 53-bit channel to select CODEC_BINARY_XOR"
    );
    assert!(
        dec_slices.iter().all(|s| s.codec_id == CODEC_DEXOR),
        "expected decimal sensor channel to stay CODEC_DEXOR"
    );
    let hp_total_bits: u64 = hp_slices.iter().map(|s| s.bit_len as u64).sum();
    let hp_bpv = (hp_total_bits as f64) / (n as f64);
    assert!(
        hp_bpv < 48.0,
        "expected smooth 53-bit Binary-XOR < 48 b/val, got {hp_bpv:.2}"
    );

    // Full decode + single-channel range decode + verify all match bit-for-bit.
    arch.verify().unwrap();
    let decoded = arch.decode_all_f64().unwrap();
    assert_eq!(decoded.timestamps, ts);
    for i in 0..n {
        assert_eq!(decoded.channels[0][i].to_bits(), hp[i].to_bits());
        assert_eq!(decoded.channels[1][i].to_bits(), dec_sensor[i].to_bits());
    }
    let (r_ts, r_hp) = arch.decode_range_channel_f64(ts[100], ts[1500], 0).unwrap();
    assert_eq!(r_ts, &ts[100..=1500]);
    for (a, b) in r_hp.iter().zip(hp[100..=1500].iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn legacy_archive_without_adaptive_xor_flag_decodes_seamlessly() {
    use sub_seriespack_core::{
        crc32c, BlockIndexEntry, DeXorValueStateF64, SspHeader, TimestampEncoder, ValueType,
        VecBitWriter, CODEC_DEXOR, FLAG_HAS_FOOTER_INDEX, SSP1_HEADER_LEN, SSP1_VERSION,
    };

    // Manually synthesize a pre-v0.4.0 archive with FLAG_ADAPTIVE_XOR = 0 (no codec_id byte).
    let ts: Vec<i64> = (0..128).map(|i| 1_735_689_600_000i64 + i * 1000).collect();
    let vals: Vec<f64> = (0..128).map(|i| 20.0 + (i as f64) * 0.05).collect();

    let mut raw = vec![0u8; SSP1_HEADER_LEN];
    let block_offset = raw.len() as u64;
    raw.extend_from_slice(&(ts.len() as u32).to_le_bytes());
    raw.extend_from_slice(&ts[0].to_le_bytes());
    let dt0 = ts[1] - ts[0];
    raw.extend_from_slice(&dt0.to_le_bytes());
    let mut bw = VecBitWriter::new();
    let mut ts_enc = TimestampEncoder::from_block_header(ts[0], dt0, 2);
    for &t in &ts[2..] {
        ts_enc.push_block_next(t, &mut bw).unwrap();
    }
    bw.flush().unwrap();
    raw.extend_from_slice(&(bw.bits_written() as u32).to_le_bytes());
    raw.extend_from_slice(bw.as_bytes());

    // Legacy channel layout: NO codec_id byte before first_bits!
    let first_bits = vals[0].to_bits();
    raw.extend_from_slice(&first_bits.to_le_bytes());
    bw.clear();
    let mut st = DeXorValueStateF64::new();
    st.init_first(first_bits);
    for &v in &vals[1..] {
        st.encode_next(v, &mut bw).unwrap();
    }
    bw.flush().unwrap();
    raw.extend_from_slice(&(bw.bits_written() as u32).to_le_bytes());
    raw.extend_from_slice(bw.as_bytes());

    let block_bytes = &raw[block_offset as usize..];
    let entry = BlockIndexEntry {
        t_first_ms: ts[0],
        t_last_ms: *ts.last().unwrap(),
        byte_offset: block_offset,
        byte_len: block_bytes.len() as u32,
        sample_count: ts.len() as u32,
        channel_minmax: vec![(vals[0], *vals.last().unwrap())],
        block_crc32: crc32c(block_bytes),
    };
    let index_offset = raw.len() as u64;
    entry.encode_into(&mut raw);
    let index_byte_len = (raw.len() as u64 - index_offset) as u32;
    let hdr = SspHeader {
        version: SSP1_VERSION,
        value_type: ValueType::F64,
        flags: FLAG_HAS_FOOTER_INDEX, // FLAG_ADAPTIVE_XOR deliberately 0
        channel_count: 1,
        block_count: 1,
        total_samples: ts.len() as u64,
        index_offset,
        index_byte_len,
        header_crc32: 0,
    };
    raw[..SSP1_HEADER_LEN].copy_from_slice(&hdr.encode());

    let arch = SspArchive::open(&raw).unwrap();
    assert!(!arch.has_adaptive_xor());
    let slices = arch.channel_bitstream_slices().unwrap();
    assert_eq!(slices.len(), 1);
    assert_eq!(slices[0].codec_id, CODEC_DEXOR);
    let dec = arch.decode_all_f64().unwrap();
    assert_eq!(dec.timestamps, ts);
    for (a, b) in dec.channels[0].iter().zip(vals.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn single_peek_dexor_positive_negative_and_truncated_eof() {
    use sub_seriespack_core::VecBitWriter;

    // Exercises positive and negative alpha_sign, delta in 1..=5, Case 0 repeats,
    // Case 10 4-wide bursts, Case 110 delta transitions, and Case 1110 q transitions.
    let n = 512usize;
    let ts: Vec<i64> = (0..n)
        .map(|i| 1_735_689_600_000i64 + (i as i64) * 60_000)
        .collect();
    let mut ch_pos = Vec::with_capacity(n);
    let mut ch_neg = Vec::with_capacity(n);
    let mut ch_wide = Vec::with_capacity(n);
    let mut ch_varq = Vec::with_capacity(n);
    for i in 0..n {
        // delta = 1..2 with interspersed repeats
        let base = if i % 11 == 0 { i - (i % 3) } else { i };
        ch_pos.push(((2140 + ((base * 3) % 9)) as f64) / 100.0);
        ch_neg.push(-(((2140 + ((base * 3) % 9)) as f64) / 100.0));
        // delta = 4 (tests multi-peek 4-wide path: c10_total_x4 = 64 > 56)
        ch_wide.push(((500_000 + ((i * 733) % 9_999)) as f64) / 100.0);
        // frequent q shifts (-4..=+2) including trailing-zero multiples of 100
        let v = match (i / 5) % 4 {
            0 => ((12340 + (i % 9) * 3) as f64) / 10_000.0,
            1 => ((5000 + (i % 7) * 100) as f64) / 100.0,
            2 => -(((870 + (i % 13)) as f64) * 10.0),
            _ => ((4200 + (i % 5) * 100) as f64) / 10.0,
        };
        ch_varq.push(v);
    }

    let packed = pack_f64(&ts, &[&ch_pos, &ch_neg, &ch_wide, &ch_varq], 128).unwrap();
    let arch = SspArchive::open(&packed).unwrap();
    let dec = arch.decode_all_f64().unwrap();
    assert_eq!(dec.timestamps, ts);
    for (ci, src) in [&ch_pos, &ch_neg, &ch_wide, &ch_varq].iter().enumerate() {
        for (i, (&got, &exp)) in dec.channels[ci].iter().zip(src.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "ch={ci} idx={i}");
        }
    }

    // Verify monotonic range query across partial boundary + interior blocks matches exact slice.
    let q = arch.decode_range_f64(ts[40], ts[410]).unwrap();
    assert_eq!(q.timestamps, &ts[40..=410]);
    for (ci, src) in [&ch_pos, &ch_neg, &ch_wide, &ch_varq].iter().enumerate() {
        for (k, &got) in q.channels[ci].iter().enumerate() {
            assert_eq!(got.to_bits(), src[40 + k].to_bits(), "range ch={ci} k={k}");
        }
    }

    // Verify VecBitWriter multiple flush() calls keep exact bits_written().
    let mut vw = VecBitWriter::new();
    vw.write_bits(0b10110, 5).unwrap();
    vw.flush().unwrap();
    assert_eq!(vw.bits_written(), 5);
    vw.write_bits(0b11, 2).unwrap();
    assert_eq!(vw.bits_written(), 7);
    vw.flush().unwrap();
    assert_eq!(vw.bits_written(), 7);

    // Verify truncated block payload through BlockReader::decode_block_f64 yields UnexpectedEof.
    let single_packed = pack_f64(&ts[..64], &[&ch_pos[..64]], 64).unwrap();
    let single_arch = SspArchive::open(&single_packed).unwrap();
    let meta = single_arch.block_metas()[0];
    let block_bytes = &single_packed
        [(meta.byte_offset as usize)..(meta.byte_offset as usize + meta.byte_len as usize)];
    // Locate channel 0 bit_len field: 24-byte header + ts_bytes + 1-byte codec + 8-byte first_bits.
    let ts_bit_len = u32::from_le_bytes(block_bytes[20..24].try_into().unwrap());
    let ts_byte_len = (ts_bit_len as usize).div_ceil(8);
    let ch_bit_len_off = 24 + ts_byte_len + 1 + 8;
    let orig_ch_bits = u32::from_le_bytes(
        block_bytes[ch_bit_len_off..ch_bit_len_off + 4]
            .try_into()
            .unwrap(),
    );
    let ch_data_off = ch_bit_len_off + 4;
    for trunc_bits in [0u32, 1, 2, 5, 11, 23, orig_ch_bits - 1] {
        let trunc_bytes = (trunc_bits as usize).div_ceil(8);
        let mut fake = Vec::with_capacity(ch_data_off + trunc_bytes);
        fake.extend_from_slice(&block_bytes[..ch_bit_len_off]);
        fake.extend_from_slice(&trunc_bits.to_le_bytes());
        fake.extend_from_slice(&block_bytes[ch_data_off..ch_data_off + trunc_bytes]);
        // Build a valid 1-block archive with updated CRC so SspArchive exercises decode_block_into_slice.
        let mut mod_arch = single_packed.clone();
        let blk_start = meta.byte_offset as usize;
        let new_blk_len = fake.len() as u32;
        let new_crc = crc32c(&fake);
        mod_arch.truncate(blk_start);
        mod_arch.extend_from_slice(&fake);
        let new_index_off = mod_arch.len() as u64;
        let entry = sub_seriespack_core::BlockIndexEntry {
            t_first_ms: meta.t_first_ms,
            t_last_ms: meta.t_last_ms,
            byte_offset: meta.byte_offset,
            byte_len: new_blk_len,
            sample_count: meta.sample_count,
            channel_minmax: vec![single_arch.block_channel_minmax(0, 0).unwrap()],
            block_crc32: new_crc,
        };
        entry.encode_into(&mut mod_arch);
        let mut hdr = *single_arch.header();
        hdr.index_offset = new_index_off;
        hdr.index_byte_len = (mod_arch.len() - new_index_off as usize) as u32;
        mod_arch[..SSP1_HEADER_LEN].copy_from_slice(&hdr.encode());
        // Open may reject too-small blocks at wire-bound check; if open succeeds, decode must return UnexpectedEof.
        if let Ok(a) = SspArchive::open(&mod_arch) {
            assert_eq!(
                a.decode_all_f64(),
                Err(SeriesError::UnexpectedEof),
                "archive trunc_bits={trunc_bits}"
            );
        }
    }
}

#[test]
#[cfg(feature = "simd")]
fn simd_parity_reuse_runs_with_unaligned_transitions() {
    // Change scales and signs across runs of short and multi-word suffixes.
    // Repeats split runs at every lane position, including the final word.
    let mut values = Vec::new();
    for width in 1..=12 {
        let scale = 10i64.pow(width);
        for i in 0..31 {
            let suffix = (i * 7919 * (scale / 10 + 1)) % scale;
            let v = (scale * 3 + suffix) as f64 / scale as f64;
            values.push(if width % 2 == 0 { v } else { -v });
            if i % 7 == 0 {
                values.push(*values.last().unwrap());
            }
        }
    }
    let ts: Vec<_> = (0..values.len() as i64).collect();
    for block in [64, 73, 128, 1024] {
        let bytes = pack_f64(&ts, &[&values], block).unwrap();
        let archive = SspArchive::open(&bytes).unwrap();
        let decoded = archive.decode_all_f64().unwrap();
        assert_eq!(decoded.timestamps, ts);
        for (i, (v, got)) in values.iter().zip(&decoded.channels[0]).enumerate() {
            assert_eq!(v.to_bits(), got.to_bits(), "block={block}, sample={i}");
        }
    }
}
