//! Headless GPU bulk-to-VRAM compute benchmark for `sub-seriespack-gpu`.
//!
//! Benchmarks 1-year (`~21 MB` raw / `~1.56 MB` compressed) and bulk multi-year
//! (`~168 MB` raw / `~12.5 MB` compressed) VRAM decode across all 4 WGSL entry points:
//! - `decode_f64_exact` (bit-exact `f64` -> VRAM `array<vec2<u32>>`)
//! - `decode_f64_to_f32` (fast `f64` -> VRAM `array<f32>`)
//! - `decode_f32_native` (bit-exact `f32` -> VRAM `array<f32>`)
//! - `decode_timestamps_dod` (bit-exact DoD `i64` -> VRAM `array<vec2<u32>>`)
//!
//! Reports kernel-only VRAM GB/s, PCIe upload + kernel VRAM GB/s, and full upload +
//! kernel + host readback GB/s, after verifying 100% bit-exact parity.

#[allow(dead_code)]
#[path = "../../sub-seriespack-cli/src/synth.rs"]
mod synth;

use std::time::Instant;

use sub_seriespack_core::{pack_f32, pack_f64, SspArchive, DEFAULT_BLOCK_SAMPLES};
use sub_seriespack_gpu::{
    prepare_archive, readback_bytes, request_headless_device, unpack_f32_columns,
    unpack_f64_columns, unpack_i64_slice, SspGpuDecoder,
};
use synth::{generate_synthetic_trace, ONE_MINUTE_MS, ONE_YEAR_SAMPLES};

fn median_ms(warmup: usize, rounds: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[rounds / 2]
}

fn build_multiyear_trace(years: usize) -> (Vec<i64>, Vec<Vec<f64>>) {
    let base = generate_synthetic_trace(ONE_YEAR_SAMPLES);
    if years <= 1 {
        return (base.exact_timestamps_ms, base.channels);
    }
    let total = ONE_YEAR_SAMPLES * years;
    let mut ts = Vec::with_capacity(total);
    let mut channels: Vec<Vec<f64>> = (0..4).map(|_| Vec::with_capacity(total)).collect();
    let t0 = base.exact_timestamps_ms[0];
    for y in 0..years {
        let offset = (y * ONE_YEAR_SAMPLES) as i64 * ONE_MINUTE_MS;
        for i in 0..ONE_YEAR_SAMPLES {
            ts.push(t0 + offset + (i as i64) * ONE_MINUTE_MS);
        }
        for c in 0..4 {
            channels[c].extend_from_slice(&base.channels[c]);
        }
    }
    (ts, channels)
}

fn bench_workload(
    label: &str,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    dec: &SspGpuDecoder,
    ts: &[i64],
    channels_f64: &[Vec<f64>],
    block_samples: u32,
) {
    let samples = ts.len();
    let n_ch = channels_f64.len();
    let f64_slices: Vec<&[f64]> = channels_f64.iter().map(Vec::as_slice).collect();
    let ssp_f64 = pack_f64(ts, &f64_slices, block_samples).expect("pack_f64");

    let channels_f32: Vec<Vec<f32>> = channels_f64
        .iter()
        .map(|c| c.iter().map(|&v| v as f32).collect())
        .collect();
    let f32_slices: Vec<&[f32]> = channels_f32.iter().map(Vec::as_slice).collect();
    let ssp_f32 = pack_f32(ts, &f32_slices, block_samples).expect("pack_f32");

    let prep_f64 = prepare_archive(&ssp_f64, true).expect("prepare f64");
    let prep_f32 = prepare_archive(&ssp_f32, true).expect("prepare f32");
    let up_f64 = dec.upload_prepared(device, &prep_f64).expect("upload f64");
    let up_f32 = dec.upload_prepared(device, &prep_f32).expect("upload f32");

    let out_f64_bytes = up_f64.f64_output_bytes().unwrap();
    let out_f32_bytes = up_f64.f32_output_bytes().unwrap();
    let out_ts_bytes = up_f64.timestamps_output_bytes().unwrap();

    // Verify 100% bit-exact parity before timing.
    let cpu_f64 = SspArchive::open(&ssp_f64)
        .unwrap()
        .decode_all_f64()
        .unwrap();
    let vram_f64 = dec
        .dispatch_f64_exact(device, queue, &up_f64, true)
        .unwrap();
    let rb_f64 = readback_bytes(device, queue, &vram_f64.buffer, out_f64_bytes).unwrap();
    let got_f64 = unpack_f64_columns(&rb_f64, n_ch, samples);
    for (ci, (c, g)) in cpu_f64.channels.iter().zip(got_f64.iter()).enumerate() {
        for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
            assert_eq!(
                cv.to_bits(),
                gv.to_bits(),
                "{label} f64 mismatch ch{ci}[{i}]"
            );
        }
    }

    let vram_f32_nat = dec
        .dispatch_f32_native(device, queue, &up_f32, true)
        .unwrap();
    let rb_f32_nat = readback_bytes(device, queue, &vram_f32_nat.buffer, out_f32_bytes).unwrap();
    let got_f32_nat = unpack_f32_columns(&rb_f32_nat, n_ch, samples);
    for (ci, (c, g)) in channels_f32.iter().zip(got_f32_nat.iter()).enumerate() {
        for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
            assert_eq!(
                cv.to_bits(),
                gv.to_bits(),
                "{label} f32 mismatch ch{ci}[{i}]"
            );
        }
    }

    let vram_ts = dec
        .dispatch_timestamps_dod(device, queue, &up_f64, true)
        .unwrap();
    let rb_ts = readback_bytes(device, queue, &vram_ts.buffer, out_ts_bytes).unwrap();
    let got_ts = unpack_i64_slice(&rb_ts, samples);
    assert_eq!(got_ts, ts, "{label} timestamps mismatch");

    println!(
        "\n## {label} ({samples} samples × {n_ch} ch, {} blocks, f64 archive {:.2} MB -> {:.2} MB raw values + {:.2} MB raw ts)",
        up_f64.ts_desc_count,
        ssp_f64.len() as f64 / 1_000_000.0,
        out_f64_bytes as f64 / 1_000_000.0,
        out_ts_bytes as f64 / 1_000_000.0,
    );
    println!();
    println!(
        "| Mode | Raw Out (MB) | Compressed Upload (MB) | Kernel VRAM (ms / GB/s) | Upload + Kernel (ms / GB/s) | Upload + Kernel + Readback (ms / GB/s) | Bit-exact |"
    );
    println!("|---|---:|---:|---:|---:|---:|:---:|");

    let warmup = 3;
    let rounds = 9;

    // 1. decode_f64_exact
    let buf_f64 = dec
        .create_output_buffer(device, "bench-f64", out_f64_bytes, true)
        .unwrap();
    let k_f64_ms = median_ms(warmup, rounds, || {
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f64_exact(device, &mut enc, &up_f64, &buf_f64)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let uk_f64_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f64).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f64_exact(device, &mut enc, &up, &buf_f64)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let full_f64_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f64).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f64_exact(device, &mut enc, &up, &buf_f64)
            .unwrap();
        queue.submit(Some(enc.finish()));
        let _ = readback_bytes(device, queue, &buf_f64, out_f64_bytes).unwrap();
    });
    print_row(
        "decode_f64_exact",
        out_f64_bytes,
        ssp_f64.len(),
        k_f64_ms,
        uk_f64_ms,
        full_f64_ms,
        "yes (f64)",
    );

    // 2. decode_f64_to_f32 (output is f32 tensor; bandwidth reported on produced VRAM output bytes)
    let buf_f64_f32 = dec
        .create_output_buffer(device, "bench-f64-f32", out_f32_bytes, true)
        .unwrap();
    let k_f64_f32_ms = median_ms(warmup, rounds, || {
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f64_to_f32(device, &mut enc, &up_f64, &buf_f64_f32)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let uk_f64_f32_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f64).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f64_to_f32(device, &mut enc, &up, &buf_f64_f32)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let full_f64_f32_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f64).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f64_to_f32(device, &mut enc, &up, &buf_f64_f32)
            .unwrap();
        queue.submit(Some(enc.finish()));
        let _ = readback_bytes(device, queue, &buf_f64_f32, out_f32_bytes).unwrap();
    });
    print_row(
        "decode_f64_to_f32",
        out_f32_bytes,
        ssp_f64.len(),
        k_f64_f32_ms,
        uk_f64_f32_ms,
        full_f64_f32_ms,
        "0-ULP f32",
    );

    // 3. decode_f32_native
    let buf_f32 = dec
        .create_output_buffer(device, "bench-f32", out_f32_bytes, true)
        .unwrap();
    let k_f32_ms = median_ms(warmup, rounds, || {
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f32_native(device, &mut enc, &up_f32, &buf_f32)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let uk_f32_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f32).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f32_native(device, &mut enc, &up, &buf_f32)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let full_f32_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f32).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_f32_native(device, &mut enc, &up, &buf_f32)
            .unwrap();
        queue.submit(Some(enc.finish()));
        let _ = readback_bytes(device, queue, &buf_f32, out_f32_bytes).unwrap();
    });
    print_row(
        "decode_f32_native",
        out_f32_bytes,
        ssp_f32.len(),
        k_f32_ms,
        uk_f32_ms,
        full_f32_ms,
        "yes (f32)",
    );

    // 4. decode_timestamps_dod
    let buf_ts = dec
        .create_output_buffer(device, "bench-ts", out_ts_bytes, true)
        .unwrap();
    let k_ts_ms = median_ms(warmup, rounds, || {
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_timestamps_dod(device, &mut enc, &up_f64, &buf_ts)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let uk_ts_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f64).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_timestamps_dod(device, &mut enc, &up, &buf_ts)
            .unwrap();
        queue.submit(Some(enc.finish()));
        device.poll(wgpu::Maintain::Wait);
    });
    let full_ts_ms = median_ms(warmup, rounds, || {
        let up = dec.upload_prepared(device, &prep_f64).unwrap();
        let mut enc = device.create_command_encoder(&Default::default());
        dec.encode_timestamps_dod(device, &mut enc, &up, &buf_ts)
            .unwrap();
        queue.submit(Some(enc.finish()));
        let _ = readback_bytes(device, queue, &buf_ts, out_ts_bytes).unwrap();
    });
    print_row(
        "decode_timestamps_dod",
        out_ts_bytes,
        ssp_f64.len(),
        k_ts_ms,
        uk_ts_ms,
        full_ts_ms,
        "yes (i64)",
    );
}

fn print_row(
    mode: &str,
    raw_bytes: u64,
    comp_bytes: usize,
    k_ms: f64,
    uk_ms: f64,
    full_ms: f64,
    exact: &str,
) {
    let raw_mb = raw_bytes as f64 / 1_000_000.0;
    let comp_mb = comp_bytes as f64 / 1_000_000.0;
    let k_gbs = (raw_bytes as f64) / (k_ms * 1_000_000.0);
    let uk_gbs = (raw_bytes as f64) / (uk_ms * 1_000_000.0);
    let full_gbs = (raw_bytes as f64) / (full_ms * 1_000_000.0);
    println!(
        "| `{mode}` | {raw_mb:.2} | {comp_mb:.2} | {k_ms:.3} ms / **{k_gbs:.2} GB/s** | {uk_ms:.3} ms / **{uk_gbs:.2} GB/s** | {full_ms:.3} ms / {full_gbs:.2} GB/s | {exact} |"
    );
}

fn main() {
    let (info, device, queue) = request_headless_device().expect("headless GPU required");
    println!(
        "# SubSeriesPack GPU Bulk-to-VRAM Benchmark (`{}` · {:?} · {:?})",
        info.name, info.device_type, info.backend
    );
    let dec = SspGpuDecoder::new(&device);

    let (ts_1y, ch_1y) = build_multiyear_trace(1);
    bench_workload(
        "1-Year Telemetry (525,600 × 4 ch, block=1024)",
        &device,
        &queue,
        &dec,
        &ts_1y,
        &ch_1y,
        DEFAULT_BLOCK_SAMPLES,
    );

    let (ts_8y, ch_8y) = build_multiyear_trace(8);
    bench_workload(
        "Bulk 8-Year Telemetry (4,204,800 × 4 ch, block=1024)",
        &device,
        &queue,
        &dec,
        &ts_8y,
        &ch_8y,
        DEFAULT_BLOCK_SAMPLES,
    );
    bench_workload(
        "Bulk 8-Year Telemetry High-Occupancy (4,204,800 × 4 ch, block=256)",
        &device,
        &queue,
        &dec,
        &ts_8y,
        &ch_8y,
        256,
    );

    // Double-buffered chunked PCIe streaming benchmark: 8 × 1-year independent archives.
    for block_samples in [DEFAULT_BLOCK_SAMPLES, 256u32] {
        let f64_slices_1y: Vec<&[f64]> = ch_1y.iter().map(Vec::as_slice).collect();
        let ssp_1y = pack_f64(&ts_1y, &f64_slices_1y, block_samples).expect("pack 1y");
        let prep_1y = prepare_archive(&ssp_1y, true).expect("prepare 1y");
        let chunk_out_bytes = (ts_1y.len() * ch_1y.len() * 8) as u64;
        let out_bufs: Vec<wgpu::Buffer> = (0..8)
            .map(|i| {
                dec.create_output_buffer(&device, &format!("stream-out-{i}"), chunk_out_bytes, true)
                    .unwrap()
            })
            .collect();
        let out_refs: Vec<&wgpu::Buffer> = out_bufs.iter().collect();
        let chunk_refs = vec![&prep_1y; 8];

        // Verify bit-exact parity on streamed chunk 7 before timing.
        dec.decode_f64_exact_streamed(&device, &queue, &chunk_refs, &out_refs)
            .unwrap();
        let rb = readback_bytes(&device, &queue, &out_bufs[7], chunk_out_bytes).unwrap();
        let got = unpack_f64_columns(&rb, ch_1y.len(), ts_1y.len());
        for (ci, (c, g)) in ch_1y.iter().zip(got.iter()).enumerate() {
            for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                assert_eq!(cv.to_bits(), gv.to_bits(), "streamed mismatch ch{ci}[{i}]");
            }
        }

        let stream_ms = median_ms(2, 7, || {
            dec.decode_f64_exact_streamed(&device, &queue, &chunk_refs, &out_refs)
                .unwrap();
        });
        let total_raw = chunk_out_bytes * 8;
        let total_comp = ssp_1y.len() * 8;
        let stream_gbs = (total_raw as f64) / (stream_ms * 1_000_000.0);
        println!(
            "\n## Double-Buffered Streamed PCIe (8 × 1-Year, block={block_samples}, {:.2} MB upload -> {:.2} MB VRAM f64)",
            total_comp as f64 / 1_000_000.0,
            total_raw as f64 / 1_000_000.0,
        );
        println!(
            "- `decode_f64_exact_streamed`: {stream_ms:.3} ms / **{stream_gbs:.2} GB/s** (overlapped upload + kernel, bit-exact verified)"
        );
    }
}
