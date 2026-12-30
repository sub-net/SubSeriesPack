//! Head-to-head lossless float compression and random-seek benchmark harness
//! comparing `SubSeriesPack` (`SSP1` + `#![no_std]` streaming DeXOR) against
//! `pco`, `alp+for`, `chimp128`, `gorilla`, `zstd`, `shuffle+zstd`, `lz4`,
//! `shuffle+lz4`, and `snappy`.

#![forbid(unsafe_code)]

mod codecs;

#[allow(dead_code)]
#[path = "../../sub-seriespack-cli/src/synth.rs"]
mod synth;

use std::env;
use std::hint::black_box;
use std::io::{self, Write};
use std::process;
use std::time::Instant;

use sub_seriespack_core::{
    pack_f64, pack_f64_parallel, DecodedSeriesF64, SspArchive, DEFAULT_BLOCK_SAMPLES,
};

use codecs::{all_column_codecs, ValueCodec};
use synth::{
    generate_high_precision_dp16_trace, generate_multiscale_var_q_trace,
    generate_noisy_decimal_dp6_trace, generate_synthetic_trace, SyntheticTrace, ONE_YEAR_SAMPLES,
    STRESS_DEFAULT_SAMPLES,
};

struct ProfileSpec {
    name: &'static str,
    default_samples: usize,
    generator: fn(usize) -> SyntheticTrace,
}

const PROFILES: [ProfileSpec; 4] = [
    ProfileSpec {
        name: "synthetic_1y_env_4ch",
        default_samples: ONE_YEAR_SAMPLES,
        generator: generate_synthetic_trace,
    },
    ProfileSpec {
        name: "noisy_decimal_dp6",
        default_samples: STRESS_DEFAULT_SAMPLES,
        generator: generate_noisy_decimal_dp6_trace,
    },
    ProfileSpec {
        name: "multiscale_var_q",
        default_samples: STRESS_DEFAULT_SAMPLES,
        generator: generate_multiscale_var_q_trace,
    },
    ProfileSpec {
        name: "high_precision_dp16",
        default_samples: STRESS_DEFAULT_SAMPLES,
        generator: generate_high_precision_dp16_trace,
    },
];

struct RowResult {
    codec: &'static str,
    bpv_geomean: f64,
    bpv_combined: f64,
    ratio: f64,
    encode_mb_s: f64,
    decode_mb_s: f64,
    bit_exact: bool,
}

struct SeekRow {
    codec: &'static str,
    query_7d_ms: f64,
    mode: &'static str,
    no_std: &'static str,
    o1_sram: &'static str,
    streaming: &'static str,
    seekable: &'static str,
}

struct ProfileReport {
    name: &'static str,
    samples: usize,
    channels: usize,
    rows: Vec<RowResult>,
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        let _ = writeln!(io::stderr(), "sub-seriespack-bench: {e}");
        process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut samples_override: Option<usize> = None;
    let mut rounds_override: Option<usize> = None;
    let mut only_profile: Option<String> = None;
    let mut json_output = false;
    let mut block_samples: u32 = DEFAULT_BLOCK_SAMPLES;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--samples" | "-n" => {
                i += 1;
                let v = args.get(i).ok_or("--samples requires an argument")?;
                let n: usize = v.parse().map_err(|_| format!("invalid --samples '{v}'"))?;
                if n == 0 {
                    return Err("--samples must be >= 1".into());
                }
                samples_override = Some(n);
            }
            "--rounds" | "-r" => {
                i += 1;
                let v = args.get(i).ok_or("--rounds requires an argument")?;
                let r: usize = v.parse().map_err(|_| format!("invalid --rounds '{v}'"))?;
                if r == 0 {
                    return Err("--rounds must be >= 1".into());
                }
                rounds_override = Some(r);
            }
            "--block-samples" | "-b" => {
                i += 1;
                let v = args.get(i).ok_or("--block-samples requires an argument")?;
                block_samples = v
                    .parse()
                    .map_err(|_| format!("invalid --block-samples '{v}'"))?;
            }
            "--only" => {
                i += 1;
                let v = args.get(i).ok_or("--only requires a profile name")?;
                only_profile = Some(v.clone());
            }
            "--json" => json_output = true,
            "-h" | "--help" => {
                println!(
                    "sub-seriespack-bench — head-to-head lossless float codec benchmark

USAGE:
  sub-seriespack-bench [--samples N] [--rounds R] [--block-samples B] [--only <profile>] [--json]"
                );
                return Ok(());
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    let codecs = all_column_codecs();
    let mut reports = Vec::new();
    let mut seek_rows = Vec::new();

    for spec in &PROFILES {
        if let Some(ref filter) = only_profile {
            if filter != spec.name {
                continue;
            }
        }
        let samples = samples_override.unwrap_or(spec.default_samples);
        let trace = (spec.generator)(samples);
        let (warmup, rounds) = match rounds_override {
            Some(r) => (r.min(2), r),
            None if samples >= 100_000 => (1, 5),
            None => (2, 7),
        };

        let rows = bench_profile(&trace, &codecs, block_samples, warmup, rounds)?;
        reports.push(ProfileReport {
            name: spec.name,
            samples,
            channels: trace.channels.len(),
            rows,
        });

        if spec.name == "synthetic_1y_env_4ch" {
            seek_rows = bench_random_seek(&trace, &codecs, block_samples, rounds_override)?;
        }
    }

    if reports.is_empty() {
        return Err("no benchmark profiles matched --only filter".into());
    }

    if json_output {
        print_json(&reports, &seek_rows);
    } else {
        print_markdown(&reports, &seek_rows);
    }
    Ok(())
}

fn bench_profile(
    trace: &SyntheticTrace,
    codecs: &[Box<dyn ValueCodec>],
    block_samples: u32,
    warmup: usize,
    rounds: usize,
) -> Result<Vec<RowResult>, String> {
    let samples = trace.exact_timestamps_ms.len();
    let n_ch = trace.channels.len();
    let total_values = samples * n_ch;
    let raw_value_bytes = total_values * 8;
    let ch_slices: Vec<&[f64]> = trace.channels.iter().map(Vec::as_slice).collect();

    let mut rows = Vec::with_capacity(codecs.len() + 5);

    // 1. SubSeriesPack SSP1 (single-core warm/full + zero-dep multi-core parallel + reuse).
    let ssp_bytes =
        pack_f64(&trace.exact_timestamps_ms, &ch_slices, block_samples).map_err(|e| e.to_string())?;
    let ssp_par_bytes = pack_f64_parallel(&trace.exact_timestamps_ms, &ch_slices, block_samples)
        .map_err(|e| e.to_string())?;
    if ssp_par_bytes != ssp_bytes {
        return Err("SubSeriesPack (SSP1 parallel): packed bytes differ from serial pack_f64".into());
    }
    let ssp_arch = SspArchive::open(&ssp_bytes).map_err(|e| e.to_string())?;
    ssp_arch.verify().map_err(|e| e.to_string())?;
    let ssp_decoded = ssp_arch.decode_all_f64().map_err(|e| e.to_string())?;
    verify_channels_bit_exact("SubSeriesPack (SSP1)", &trace.channels, &ssp_decoded.channels)?;
    let ssp_par_decoded = ssp_arch
        .decode_all_f64_parallel()
        .map_err(|e| e.to_string())?;
    verify_channels_bit_exact(
        "SubSeriesPack (SSP1 parallel)",
        &trace.channels,
        &ssp_par_decoded.channels,
    )?;

    // Pre-allocate reusable output buffers for zero-page-fault steady-state decode timing.
    let mut reuse_serial = DecodedSeriesF64::default();
    ssp_arch
        .decode_all_f64_into(&mut reuse_serial)
        .map_err(|e| e.to_string())?;
    verify_channels_bit_exact(
        "SubSeriesPack (SSP1 warm, reuse)",
        &trace.channels,
        &reuse_serial.channels,
    )?;

    let mut reuse_parallel = DecodedSeriesF64::default();
    ssp_arch
        .decode_all_f64_parallel_into(&mut reuse_parallel)
        .map_err(|e| e.to_string())?;
    verify_channels_bit_exact(
        "SubSeriesPack (SSP1 parallel, reuse)",
        &trace.channels,
        &reuse_parallel.channels,
    )?;

    // Exact per-channel value bits/value via single-channel SSP1 bit_stats.
    let mut ssp_ch_bpv = Vec::with_capacity(n_ch);
    for ch in &trace.channels {
        let single = pack_f64(&trace.exact_timestamps_ms, &[ch.as_slice()], block_samples)
            .map_err(|e| e.to_string())?;
        let a = SspArchive::open(&single).map_err(|e| e.to_string())?;
        let st = a.bit_stats().map_err(|e| e.to_string())?;
        ssp_ch_bpv.push((st.value_bits as f64) / (samples as f64));
    }
    let ssp_stats = ssp_arch.bit_stats().map_err(|e| e.to_string())?;
    let ssp_bpv_geo = geometric_mean(&ssp_ch_bpv);
    let ssp_bpv_comb = (ssp_stats.value_bits as f64) / (total_values as f64);

    let ssp_enc_ms = median_ms(warmup, rounds, || {
        let b = pack_f64(&trace.exact_timestamps_ms, &ch_slices, block_samples).expect("ssp pack");
        black_box(b.len());
    });
    let ssp_dec_full_ms = median_ms(warmup, rounds, || {
        let a = SspArchive::open(&ssp_bytes).expect("ssp open");
        let d = a.decode_all_f64().expect("ssp decode");
        black_box(d.timestamps.len());
    });
    let ssp_dec_warm_ms = median_ms(warmup, rounds, || {
        let d = ssp_arch.decode_all_f64().expect("ssp warm decode");
        black_box(d.timestamps.len());
    });
    let ssp_dec_warm_reuse_ms = median_ms(warmup, rounds, || {
        ssp_arch
            .decode_all_f64_into(&mut reuse_serial)
            .expect("ssp warm reuse decode");
        black_box(reuse_serial.timestamps.len());
    });
    let ssp_par_enc_ms = median_ms(warmup, rounds, || {
        let b = pack_f64_parallel(&trace.exact_timestamps_ms, &ch_slices, block_samples)
            .expect("ssp parallel pack");
        black_box(b.len());
    });
    let ssp_par_dec_ms = median_ms(warmup, rounds, || {
        let d = ssp_arch
            .decode_all_f64_parallel()
            .expect("ssp parallel decode");
        black_box(d.timestamps.len());
    });
    let ssp_par_dec_reuse_ms = median_ms(warmup, rounds, || {
        ssp_arch
            .decode_all_f64_parallel_into(&mut reuse_parallel)
            .expect("ssp parallel reuse decode");
        black_box(reuse_parallel.timestamps.len());
    });

    rows.push(RowResult {
        codec: "SubSeriesPack (SSP1 parallel, reuse)",
        bpv_geomean: ssp_bpv_geo,
        bpv_combined: ssp_bpv_comb,
        ratio: 64.0 / ssp_bpv_comb,
        encode_mb_s: (raw_value_bytes as f64) / (ssp_par_enc_ms * 1_000.0),
        decode_mb_s: (raw_value_bytes as f64) / (ssp_par_dec_reuse_ms * 1_000.0),
        bit_exact: true,
    });
    rows.push(RowResult {
        codec: "SubSeriesPack (SSP1 parallel)",
        bpv_geomean: ssp_bpv_geo,
        bpv_combined: ssp_bpv_comb,
        ratio: 64.0 / ssp_bpv_comb,
        encode_mb_s: (raw_value_bytes as f64) / (ssp_par_enc_ms * 1_000.0),
        decode_mb_s: (raw_value_bytes as f64) / (ssp_par_dec_ms * 1_000.0),
        bit_exact: true,
    });
    rows.push(RowResult {
        codec: "SubSeriesPack (SSP1 warm, reuse)",
        bpv_geomean: ssp_bpv_geo,
        bpv_combined: ssp_bpv_comb,
        ratio: 64.0 / ssp_bpv_comb,
        encode_mb_s: (raw_value_bytes as f64) / (ssp_enc_ms * 1_000.0),
        decode_mb_s: (raw_value_bytes as f64) / (ssp_dec_warm_reuse_ms * 1_000.0),
        bit_exact: true,
    });
    rows.push(RowResult {
        codec: "SubSeriesPack (SSP1 values, warm)",
        bpv_geomean: ssp_bpv_geo,
        bpv_combined: ssp_bpv_comb,
        ratio: 64.0 / ssp_bpv_comb,
        encode_mb_s: (raw_value_bytes as f64) / (ssp_enc_ms * 1_000.0),
        decode_mb_s: (raw_value_bytes as f64) / (ssp_dec_warm_ms * 1_000.0),
        bit_exact: true,
    });
    rows.push(RowResult {
        codec: "SubSeriesPack (SSP1 values, full)",
        bpv_geomean: ssp_bpv_geo,
        bpv_combined: ssp_bpv_comb,
        ratio: 64.0 / ssp_bpv_comb,
        encode_mb_s: (raw_value_bytes as f64) / (ssp_enc_ms * 1_000.0),
        decode_mb_s: (raw_value_bytes as f64) / (ssp_dec_full_ms * 1_000.0),
        bit_exact: true,
    });

    // 2. Column-wise codecs (stream DeXOR + all competitors).
    for codec in codecs {
        let mut encoded_cols: Vec<Vec<u8>> = Vec::with_capacity(n_ch);
        let mut decoded_cols: Vec<Vec<f64>> = Vec::with_capacity(n_ch);
        let mut ch_bpv = Vec::with_capacity(n_ch);

        for ch in &trace.channels {
            let enc = codec.encode(ch)?;
            let dec = codec.decode(&enc, ch.len())?;
            ch_bpv.push((enc.len() as f64 * 8.0) / (ch.len() as f64));
            encoded_cols.push(enc);
            decoded_cols.push(dec);
        }
        verify_channels_bit_exact(codec.name(), &trace.channels, &decoded_cols)?;

        let total_enc_bytes: usize = encoded_cols.iter().map(Vec::len).sum();
        let bpv_geo = geometric_mean(&ch_bpv);
        let bpv_comb = (total_enc_bytes as f64 * 8.0) / (total_values as f64);

        // Keep zstd-19 slow encode bounded to <= 3 timed rounds on large traces.
        let enc_rounds = if codec.name() == "zstd-19" && samples >= 100_000 {
            rounds.min(3)
        } else {
            rounds
        };
        let enc_warmup = if codec.name() == "zstd-19" && samples >= 100_000 {
            1
        } else {
            warmup
        };

        let enc_ms = median_ms(enc_warmup, enc_rounds, || {
            let mut sum = 0usize;
            for ch in &trace.channels {
                let b = codec.encode(ch).expect("codec encode");
                sum += b.len();
            }
            black_box(sum);
        });
        let dec_ms = median_ms(warmup, rounds, || {
            let mut sum = 0usize;
            for enc in &encoded_cols {
                let d = codec.decode(enc, samples).expect("codec decode");
                sum += d.len();
            }
            black_box(sum);
        });

        rows.push(RowResult {
            codec: codec.name(),
            bpv_geomean: bpv_geo,
            bpv_combined: bpv_comb,
            ratio: 64.0 / bpv_comb,
            encode_mb_s: (raw_value_bytes as f64) / (enc_ms * 1_000.0),
            decode_mb_s: (raw_value_bytes as f64) / (dec_ms * 1_000.0),
            bit_exact: true,
        });
    }

    Ok(rows)
}

fn bench_random_seek(
    trace: &SyntheticTrace,
    codecs: &[Box<dyn ValueCodec>],
    block_samples: u32,
    rounds_override: Option<usize>,
) -> Result<Vec<SeekRow>, String> {
    let samples = trace.exact_timestamps_ms.len();
    let win_len = 10_080usize.min(samples);
    let q_idx0 = samples.saturating_sub(win_len) / 2;
    let q_idx1 = (q_idx0 + win_len).saturating_sub(1);
    let q_t0 = trace.exact_timestamps_ms[q_idx0];
    let q_t1 = trace.exact_timestamps_ms[q_idx1];
    let expected_slice = &trace.channels[0][q_idx0..=q_idx1];

    let q_warmup = rounds_override.map_or(3, |r| r.min(2));
    let q_rounds = rounds_override.unwrap_or(11);

    let ch_slices: Vec<&[f64]> = trace.channels.iter().map(Vec::as_slice).collect();
    let ssp_bytes =
        pack_f64(&trace.exact_timestamps_ms, &ch_slices, block_samples).map_err(|e| e.to_string())?;
    let ssp_arch = SspArchive::open(&ssp_bytes).map_err(|e| e.to_string())?;

    // Verify SSP1 7-day ch0 range query is bit-exact.
    let (_q_ts, q_vals) = ssp_arch
        .decode_range_channel_f64(q_t0, q_t1, 0)
        .map_err(|e| e.to_string())?;
    verify_slice_bit_exact("SSP1 7-day query", expected_slice, &q_vals)?;

    let ssp_7d_warm_ms = median_ms(q_warmup, q_rounds, || {
        let (ts, vals) = ssp_arch
            .decode_range_channel_f64(q_t0, q_t1, 0)
            .expect("ssp 7d");
        black_box((ts.len(), vals.len()));
    });
    let ssp_7d_full_ms = median_ms(q_warmup, q_rounds, || {
        let a = SspArchive::open(&ssp_bytes).expect("ssp open");
        let (ts, vals) = a.decode_range_channel_f64(q_t0, q_t1, 0).expect("ssp 7d");
        black_box((ts.len(), vals.len()));
    });
    let full_t0 = trace.exact_timestamps_ms[0];
    let full_t1 = trace.exact_timestamps_ms[samples - 1];
    let ssp_bins_ms = median_ms(q_warmup, q_rounds, || {
        let bins = ssp_arch
            .decode_minmax_bins(full_t0, full_t1, 0, 512)
            .expect("ssp bins");
        black_box(bins.len());
    });

    let mut out = vec![
        SeekRow {
            codec: "SubSeriesPack (SSP1 512-bin overview)",
            query_7d_ms: ssp_bins_ms,
            mode: "zero-decode index",
            no_std: "yes (alloc)",
            o1_sram: "O(B) index",
            streaming: "block-stream",
            seekable: "O(log B)",
        },
        SeekRow {
            codec: "SubSeriesPack (SSP1 7d ch0, warm)",
            query_7d_ms: ssp_7d_warm_ms,
            mode: "O(log B) block seek",
            no_std: "yes (alloc)",
            o1_sram: "O(1) per blk",
            streaming: "block-stream",
            seekable: "O(log B)",
        },
        SeekRow {
            codec: "SubSeriesPack (SSP1 7d ch0, open+seek)",
            query_7d_ms: ssp_7d_full_ms,
            mode: "open + O(log B) seek",
            no_std: "yes (alloc)",
            o1_sram: "O(1) per blk",
            streaming: "block-stream",
            seekable: "O(log B)",
        },
    ];

    let ch0 = &trace.channels[0];
    for codec in codecs {
        let enc = codec.encode(ch0)?;
        let decoded = codec.decode(&enc, samples)?;
        verify_slice_bit_exact(codec.name(), expected_slice, &decoded[q_idx0..=q_idx1])?;

        let ms = median_ms(q_warmup, q_rounds, || {
            let d = codec.decode(&enc, samples).expect("full decode");
            let slice = &d[q_idx0..=q_idx1];
            black_box((slice.len(), slice.first().copied()));
        });

        out.push(SeekRow {
            codec: codec.name(),
            query_7d_ms: ms,
            mode: "full-stream decode",
            no_std: codec.is_no_std(),
            o1_sram: codec.is_o1_sram(),
            streaming: codec.is_streaming(),
            seekable: codec.is_seekable(),
        });
    }

    Ok(out)
}

fn verify_channels_bit_exact(
    codec_name: &str,
    expected: &[Vec<f64>],
    actual: &[Vec<f64>],
) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err(format!(
            "{codec_name}: channel count mismatch ({} vs {})",
            expected.len(),
            actual.len()
        ));
    }
    for (ci, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
        verify_slice_bit_exact(&format!("{codec_name} ch{ci}"), e, a)?;
    }
    Ok(())
}

fn verify_slice_bit_exact(label: &str, expected: &[f64], actual: &[f64]) -> Result<(), String> {
    if expected.len() != actual.len() {
        return Err(format!(
            "{label}: length mismatch ({} vs {})",
            expected.len(),
            actual.len()
        ));
    }
    for (i, (&a, &b)) in expected.iter().zip(actual.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            return Err(format!(
                "{label}: bit mismatch at index {i}: 0x{:016x} ({a}) != 0x{:016x} ({b})",
                a.to_bits(),
                b.to_bits()
            ));
        }
    }
    Ok(())
}

fn geometric_mean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = vals.iter().map(|&v| v.max(1e-12).ln()).sum();
    (sum_ln / (vals.len() as f64)).exp()
}

fn median_ms(warmup: usize, rounds: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut ts = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    ts[rounds / 2]
}

fn print_markdown(reports: &[ProfileReport], seek_rows: &[SeekRow]) {
    println!("# SubSeriesPack Head-to-Head Codec Benchmark");
    println!();
    println!("All codecs verified 100% IEEE-754 `to_bits()` lossless on identical column-major `f64` arrays.");
    println!("Throughput (`MB/s`) is computed on raw `f64` value bytes (`samples * channels * 8`).");
    println!();

    for rep in reports {
        println!(
            "## Values-Only: `{}` ({} samples × {} ch, {:.2} MB raw values)",
            rep.name,
            rep.samples,
            rep.channels,
            (rep.samples * rep.channels * 8) as f64 / 1_000_000.0
        );
        println!();
        println!("| Codec | b/val (geomean) | b/val (combined) | Ratio | Encode MB/s | Decode MB/s | Bit-exact |");
        println!("|---|---:|---:|---:|---:|---:|:---:|");
        for r in &rep.rows {
            println!(
                "| {} | {:.2} | {:.2} | {:.2}× | {:.1} | {:.1} | {} |",
                r.codec,
                r.bpv_geomean,
                r.bpv_combined,
                r.ratio,
                r.encode_mb_s,
                r.decode_mb_s,
                if r.bit_exact { "yes" } else { "NO" }
            );
        }
        println!();
    }

    if !seek_rows.is_empty() {
        println!("## Random-Seek (7-Day / 10,080-pt ch0 Query on `synthetic_1y_env_4ch`) & Capabilities");
        println!();
        println!("| Codec | Query Latency (ms) | Access Mode | `no_std` | `O(1)` SRAM | Streaming | Seekable |");
        println!("|---|---:|---|---|---|---|---|");
        for s in seek_rows {
            println!(
                "| {} | {:.4} | {} | {} | {} | {} | {} |",
                s.codec,
                s.query_7d_ms,
                s.mode,
                s.no_std,
                s.o1_sram,
                s.streaming,
                s.seekable
            );
        }
        println!();
    }
}

fn print_json(reports: &[ProfileReport], seek_rows: &[SeekRow]) {
    println!("{{");
    println!("  \"profiles\": [");
    for (pi, rep) in reports.iter().enumerate() {
        let comma_p = if pi + 1 < reports.len() { "," } else { "" };
        println!("    {{");
        println!("      \"name\": \"{}\",", rep.name);
        println!("      \"samples\": {},", rep.samples);
        println!("      \"channels\": {},", rep.channels);
        println!("      \"rows\": [");
        for (ri, r) in rep.rows.iter().enumerate() {
            let comma_r = if ri + 1 < rep.rows.len() { "," } else { "" };
            println!(
                "        {{\"codec\":\"{}\",\"bpv_geomean\":{:.4},\"bpv_combined\":{:.4},\"ratio\":{:.4},\"encode_mb_s\":{:.2},\"decode_mb_s\":{:.2},\"bit_exact\":{}}}{comma_r}",
                r.codec,
                r.bpv_geomean,
                r.bpv_combined,
                r.ratio,
                r.encode_mb_s,
                r.decode_mb_s,
                r.bit_exact
            );
        }
        println!("      ]");
        println!("    }}{comma_p}");
    }
    println!("  ],");
    println!("  \"random_seek\": [");
    for (si, s) in seek_rows.iter().enumerate() {
        let comma_s = if si + 1 < seek_rows.len() { "," } else { "" };
        println!(
            "    {{\"codec\":\"{}\",\"query_7d_ms\":{:.4},\"mode\":\"{}\",\"no_std\":\"{}\",\"o1_sram\":\"{}\",\"streaming\":\"{}\",\"seekable\":\"{}\"}}{comma_s}",
            s.codec, s.query_7d_ms, s.mode, s.no_std, s.o1_sram, s.streaming, s.seekable
        );
    }
    println!("  ]");
    println!("}}");
}
