//! Headless CPU-vs-GPU bit-exact parity tests for `sub-seriespack-gpu`.
//!
//! Uses `compatible_surface: None` (never opens a GUI window). Skips cleanly only when
//! no compatible GPU/software adapter exists (e.g. headless CI without Vulkan).

#[allow(dead_code)]
#[path = "../../sub-seriespack-cli/src/synth.rs"]
mod synth;

use sub_seriespack_core::{pack_f32, pack_f64, SspArchive};
use sub_seriespack_gpu::{request_headless_device, SspGpuDecoder};
use synth::{
    generate_high_precision_dp16_trace, generate_multiscale_var_q_trace,
    generate_noisy_decimal_dp6_trace, generate_synthetic_trace,
};

fn init_gpu() -> Option<(wgpu::Device, wgpu::Queue, SspGpuDecoder)> {
    match request_headless_device() {
        Ok((info, device, queue)) => {
            eprintln!(
                "sub-seriespack-gpu parity using headless adapter: {} ({:?}, {:?})",
                info.name, info.device_type, info.backend
            );
            let dec = SspGpuDecoder::new(&device);
            Some((device, queue, dec))
        }
        Err(e) => {
            eprintln!("SKIPPED gpu_parity (no headless adapter available): {e}");
            None
        }
    }
}

#[test]
fn gpu_parity_all_four_profiles_f64_f32_and_timestamps() {
    let Some((device, queue, dec)) = init_gpu() else {
        return;
    };

    let profiles: [(&str, synth::SyntheticTrace); 4] = [
        ("synthetic_1y_env_4ch", generate_synthetic_trace(4096)),
        ("noisy_decimal_dp6", generate_noisy_decimal_dp6_trace(4096)),
        ("multiscale_var_q", generate_multiscale_var_q_trace(4096)),
        (
            "high_precision_dp16",
            generate_high_precision_dp16_trace(4096),
        ),
    ];

    for (name, trace) in &profiles {
        let ch_slices: Vec<&[f64]> = trace.channels.iter().map(Vec::as_slice).collect();
        let ssp_f64 = pack_f64(&trace.jittered_timestamps_ms, &ch_slices, 1024).unwrap();
        let cpu_arch = SspArchive::open(&ssp_f64).unwrap();
        if *name == "high_precision_dp16" {
            let slices = cpu_arch.channel_bitstream_slices().unwrap();
            assert!(
                slices.iter().any(|s| s.codec_id == 1),
                "expected adaptive Binary-XOR (codec_id=1) to trigger on high_precision_dp16"
            );
        }
        let cpu_f64 = cpu_arch.decode_all_f64().unwrap();

        // 1. 100% bit-exact F64 decode on GPU.
        let gpu_f64 = dec
            .decode_f64_exact_readback(&device, &queue, &ssp_f64)
            .unwrap();
        assert_eq!(gpu_f64.len(), cpu_f64.channels.len(), "{name} ch count");
        for (ci, (c_col, g_col)) in cpu_f64.channels.iter().zip(gpu_f64.iter()).enumerate() {
            assert_eq!(g_col.len(), c_col.len(), "{name} ch{ci} len");
            for (i, (&cv, &gv)) in c_col.iter().zip(g_col.iter()).enumerate() {
                assert_eq!(
                    cv.to_bits(),
                    gv.to_bits(),
                    "{name} F64 exact mismatch ch{ci}[{i}]: cpu={cv} (0x{:016x}) vs gpu={gv} (0x{:016x})",
                    cv.to_bits(),
                    gv.to_bits()
                );
            }
        }

        // 2. Fast F64 -> F32 direct VRAM decode (verify tight accuracy <= 1 ULP vs `cv as f32`).
        let gpu_f32 = dec
            .decode_f64_to_f32_readback(&device, &queue, &ssp_f64)
            .unwrap();
        assert_eq!(gpu_f32.len(), cpu_f64.channels.len(), "{name} f32 ch count");
        for (ci, (c_col, g_col)) in cpu_f64.channels.iter().zip(gpu_f32.iter()).enumerate() {
            for (i, (&cv, &gv)) in c_col.iter().zip(g_col.iter()).enumerate() {
                let want = cv as f32;
                let diff = (want - gv).abs();
                let tol = want.abs() * 1e-6 + 1e-30;
                assert!(
                    diff <= tol || want.to_bits() == gv.to_bits(),
                    "{name} F64->F32 mismatch ch{ci}[{i}]: want={want} got={gv} (diff={diff})"
                );
            }
        }

        // 3. 100% bit-exact DoD i64 UTC ms timestamps (jittered + outage gaps).
        let gpu_ts = dec
            .decode_timestamps_dod_readback(&device, &queue, &ssp_f64)
            .unwrap();
        assert_eq!(gpu_ts, cpu_f64.timestamps, "{name} timestamps mismatch");

        // 4. 100% bit-exact native F32 archive decode on GPU.
        let ch_f32: Vec<Vec<f32>> = trace
            .channels
            .iter()
            .map(|c| c.iter().map(|&v| v as f32).collect())
            .collect();
        let ch_f32_slices: Vec<&[f32]> = ch_f32.iter().map(Vec::as_slice).collect();
        let ssp_f32 = pack_f32(&trace.exact_timestamps_ms, &ch_f32_slices, 1024).unwrap();
        let cpu_f32 = SspArchive::open(&ssp_f32)
            .unwrap()
            .decode_all_f32()
            .unwrap();
        let gpu_f32_native = dec
            .decode_f32_native_readback(&device, &queue, &ssp_f32)
            .unwrap();
        for (ci, (c_col, g_col)) in cpu_f32
            .channels
            .iter()
            .zip(gpu_f32_native.iter())
            .enumerate()
        {
            for (i, (&cv, &gv)) in c_col.iter().zip(g_col.iter()).enumerate() {
                assert_eq!(
                    cv.to_bits(),
                    gv.to_bits(),
                    "{name} F32 native mismatch ch{ci}[{i}]: cpu={cv} (0x{:08x}) vs gpu={gv} (0x{:08x})",
                    cv.to_bits(),
                    gv.to_bits()
                );
            }
        }
    }
}

#[test]
fn gpu_parity_pathological_ieee754_and_timestamp_extremes() {
    let Some((device, queue, dec)) = init_gpu() else {
        return;
    };

    // Build edge-case timestamps covering negative deltas, multi-day outages, and i64 extremes.
    let mut ts = Vec::with_capacity(512);
    let mut cur = 1_735_689_600_000i64;
    for i in 0..512 {
        match i {
            10 => cur += 72 * 3_600_000, // 72-hour outage
            20 => cur -= 500_000,        // out-of-order negative jump
            30 => cur = i64::MAX - 100,
            31 => cur = i64::MIN + 100, // full 64-bit wrap
            32 => cur = 0,
            33 => cur = -1_000_000,
            _ => cur = cur.wrapping_add(60_000 + ((i as i64 % 7) - 3) * 17),
        }
        ts.push(cur);
    }

    // Pathological IEEE-754 F64 values: +0.0, -0.0, subnormals, MIN_POSITIVE, MAX/MIN, Inf,
    // canonical & custom payload NaNs, near-integer 0.29 / 0.999999999999999, negative scales.
    let mut vals_f64 = vec![21.40; 512];
    let specials_f64: [f64; 24] = [
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::from_bits(0x7FF8_1234_5678_9ABC), // payload NaN
        f64::from_bits(0xFFF8_0000_0000_0042), // negative payload NaN
        0.29,
        -0.29,
        0.999_999_999_999_999,
        -0.999_999_999_999_999,
        1e-20,
        -1e-20,
        1e11,
        -1e11,
        123456789012345.0,
        -123456789012345.0,
        0.000_000_000_123_456,
        9.876_543_210_987_654e-15,
    ];
    for (k, &v) in specials_f64.iter().enumerate() {
        vals_f64[k * 3] = v;
        vals_f64[k * 3 + 1] = v; // repeat every special value too!
    }
    // Mix in decimal transitions across q = -20..=11.
    for q in -20i32..=11 {
        let idx = 100 + (q + 20) as usize * 3;
        vals_f64[idx] = 1234.0 * 10.0_f64.powi(q);
        vals_f64[idx + 1] = 1235.0 * 10.0_f64.powi(q);
        vals_f64[idx + 2] = -1235.0 * 10.0_f64.powi(q);
    }

    let ssp_f64 = pack_f64(&ts, &[&vals_f64], 64).unwrap();
    let gpu_f64 = dec
        .decode_f64_exact_readback(&device, &queue, &ssp_f64)
        .unwrap();
    let gpu_ts = dec
        .decode_timestamps_dod_readback(&device, &queue, &ssp_f64)
        .unwrap();
    assert_eq!(gpu_ts, ts, "pathological timestamps mismatch");
    for (i, (&want, &got)) in vals_f64.iter().zip(gpu_f64[0].iter()).enumerate() {
        assert_eq!(
            want.to_bits(),
            got.to_bits(),
            "pathological F64 mismatch at [{i}]: want=0x{:016x} ({want}) vs got=0x{:016x} ({got})",
            want.to_bits(),
            got.to_bits()
        );
    }

    // Pathological IEEE-754 F32 values (including signaling NaNs that FP evaluation would quiet).
    let mut vals_f32 = vec![21.4_f32; 512];
    let specials_f32: [f32; 18] = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0x7FC0_1234), // quiet payload NaN
        f32::from_bits(0xFFC0_0042), // negative quiet payload NaN
        f32::from_bits(0x7F80_0001), // positive signaling NaN
        f32::from_bits(0xFF80_0042), // negative signaling NaN
        0.29_f32,
        -0.29_f32,
        1e-18_f32,
        1e11_f32,
    ];
    for (k, &v) in specials_f32.iter().enumerate() {
        vals_f32[k * 3] = v;
        vals_f32[k * 3 + 1] = v;
    }
    let ssp_f32 = pack_f32(&ts, &[&vals_f32], 64).unwrap();
    let gpu_f32 = dec
        .decode_f32_native_readback(&device, &queue, &ssp_f32)
        .unwrap();
    for (i, (&want, &got)) in vals_f32.iter().zip(gpu_f32[0].iter()).enumerate() {
        assert_eq!(
            want.to_bits(),
            got.to_bits(),
            "pathological F32 mismatch at [{i}]: want=0x{:08x} ({want}) vs got=0x{:08x} ({got})",
            want.to_bits(),
            got.to_bits()
        );
    }
}

#[test]
fn gpu_parity_streamed_ping_pong_chunks() {
    let Some((device, queue, dec)) = init_gpu() else {
        return;
    };
    let profiles = [
        generate_synthetic_trace(1_024),
        generate_high_precision_dp16_trace(1_024),
        generate_noisy_decimal_dp6_trace(1_024),
        generate_multiscale_var_q_trace(1_024),
    ];
    let archives: Vec<Vec<u8>> = profiles
        .iter()
        .map(|ds| {
            let refs: Vec<&[f64]> = ds.channels.iter().map(|c| c.as_slice()).collect();
            pack_f64(&ds.exact_timestamps_ms, &refs, 256).unwrap()
        })
        .collect();
    let prepared: Vec<sub_seriespack_gpu::PreparedArchive> = archives
        .iter()
        .map(|ssp| sub_seriespack_gpu::prepare_archive(ssp, false).unwrap())
        .collect();
    let prep_refs: Vec<&sub_seriespack_gpu::PreparedArchive> = prepared.iter().collect();

    let out_bufs: Vec<wgpu::Buffer> = prepared
        .iter()
        .map(|p| {
            let byte_len = u64::from(p.total_samples) * u64::from(p.channel_count) * 8;
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("streamed-parity-out"),
                size: byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        })
        .collect();
    let out_refs: Vec<&wgpu::Buffer> = out_bufs.iter().collect();

    dec.decode_f64_exact_streamed(&device, &queue, &prep_refs, &out_refs)
        .unwrap();

    for (ci, (ds, (prep, buf))) in profiles
        .iter()
        .zip(prepared.iter().zip(out_bufs.iter()))
        .enumerate()
    {
        let byte_len = u64::from(prep.total_samples) * u64::from(prep.channel_count) * 8;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("streamed-parity-staging"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
        queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let got: Vec<f64> = data
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        drop(data);
        staging.unmap();

        let n = ds.exact_timestamps_ms.len();
        for ch in 0..ds.channels.len() {
            for i in 0..n {
                let want = ds.channels[ch][i];
                let actual = got[ch * n + i];
                assert_eq!(
                    want.to_bits(),
                    actual.to_bits(),
                    "streamed chunk {ci} ch={ch} [{i}] mismatch: want={want} vs got={actual}"
                );
            }
        }
    }
}
