//! Portable `wgpu` WGSL GPU bulk-to-VRAM compute decoder for SubSeriesPack (`SSP1`).
//!
//! Decodes compressed `SSP1` archives directly into GPU VRAM storage buffers across all
//! `(block, channel)` slices in parallel (`@workgroup_size(64)`). Requires zero GPU
//! extensions (`Capabilities::empty()`, zero `SHADER_F64`) while delivering 100% IEEE-754
//! `to_bits()` bit-exact `f64`, `f32`, and `i64` timestamp reconstruction on Vulkan, Metal,
//! DX12, and WebGPU.

#![forbid(unsafe_code)]

use std::fmt;

use bytemuck::{Pod, Zeroable};
use sub_seriespack_core::{SeriesError, SspArchive, ValueType};
use wgpu::util::DeviceExt;

/// Baseline-portable WGSL shader: 100% bit-exact `SSP1` `F64` -> VRAM `array<vec2<u32>>`.
pub const DECODE_F64_EXACT_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/decode_f64_exact.wgsl"),
);

/// Baseline-portable WGSL shader: fast `SSP1` `F64` -> VRAM `array<f32>` tensor/chart decode.
pub const DECODE_F64_TO_F32_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/decode_f64_to_f32.wgsl"),
);

/// Baseline-portable WGSL shader: 100% bit-exact `SSP1` `F32` -> VRAM `array<f32>`.
pub const DECODE_F32_NATIVE_WGSL: &str = concat!(
    include_str!("shaders/common.wgsl"),
    "\n",
    include_str!("shaders/decode_f32_native.wgsl"),
);

/// Baseline-portable WGSL shader: 100% bit-exact `SSP1` DoD `i64` UTC ms timestamps -> VRAM `array<vec2<u32>>`.
pub const DECODE_TIMESTAMPS_DOD_WGSL: &str = include_str!("shaders/decode_timestamps_dod.wgsl");

/// All WGSL compute modules shipped by `sub-seriespack-gpu` (used by `naga` validation tests).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("decode_f64_exact.wgsl", DECODE_F64_EXACT_WGSL),
    ("decode_f64_to_f32.wgsl", DECODE_F64_TO_F32_WGSL),
    ("decode_f32_native.wgsl", DECODE_F32_NATIVE_WGSL),
    ("decode_timestamps_dod.wgsl", DECODE_TIMESTAMPS_DOD_WGSL),
];

const WORKGROUP_SIZE: u32 = 64;

/// 32-byte GPU descriptor for one independent `(block, channel)` DeXOR bitstream slice.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct BlockChannelDesc {
    /// Byte offset of the channel's DeXOR bitstream inside the uploaded `SSP1` buffer.
    pub payload_byte_off: u32,
    /// Bit length of the channel's DeXOR bitstream.
    pub bit_len: u32,
    /// Low 32 bits of the block's first value (`u64` lo for `F64`, full `u32` bits for `F32`).
    pub first_lo: u32,
    /// High 32 bits of the block's first value (`u64` hi for `F64`, `0` for `F32`).
    pub first_hi: u32,
    /// Destination sample index in the column-major VRAM output buffer (`ch * total_samples + block_start`).
    pub out_offset: u32,
    /// Number of samples in this block.
    pub sample_count: u32,
    /// Value type flag (`bits 0..7`: `0 = F64`, `1 = F32`; `bits 8..15`: `codec_id` `0 = DeXOR`, `1 = Binary-XOR`).
    pub flags: u32,
    /// Padding to 32-byte alignment.
    pub _pad: u32,
}

/// 32-byte GPU descriptor for one independent block's Delta-of-Delta timestamp bitstream.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct BlockTsDesc {
    /// Byte offset of the block's DoD bitstream inside the uploaded `SSP1` buffer.
    pub payload_byte_off: u32,
    /// Bit length of the block's DoD bitstream.
    pub ts_bit_len: u32,
    /// Low 32 bits of `t0_ms: i64`.
    pub t0_lo: u32,
    /// High 32 bits of `t0_ms: i64`.
    pub t0_hi: u32,
    /// Low 32 bits of `dt0_ms: i64`.
    pub dt0_lo: u32,
    /// High 32 bits of `dt0_ms: i64`.
    pub dt0_hi: u32,
    /// Destination sample index in the VRAM timestamp buffer.
    pub out_offset: u32,
    /// Number of samples in this block.
    pub sample_count: u32,
}

/// Errors produced by `sub-seriespack-gpu`.
#[derive(Debug)]
pub enum GpuError {
    /// Underlying `SSP1` archive parse or validation error.
    Series(SeriesError),
    /// Archive value type does not match the requested shader entry point.
    InvalidValueType {
        expected: &'static str,
        actual: ValueType,
    },
    /// Archive dimensions exceed 32-bit GPU descriptor/buffer limits.
    Overflow,
    /// Requested buffer size or compute dispatch exceeds the active GPU device's limits.
    ExceedsDeviceLimit {
        what: &'static str,
        requested: u64,
        limit: u64,
    },
    /// No compatible headless `wgpu` adapter was found.
    NoAdapter,
    /// Failed to request a `wgpu` logical device.
    RequestDevice(String),
    /// Failed to map a staging buffer for host readback.
    BufferMap(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Series(e) => write!(f, "SSP1 error: {e}"),
            Self::InvalidValueType { expected, actual } => {
                write!(f, "expected {expected} archive, found {actual:?}")
            }
            Self::Overflow => write!(f, "archive dimensions exceed 32-bit GPU buffer limits"),
            Self::ExceedsDeviceLimit {
                what,
                requested,
                limit,
            } => write!(f, "{what} ({requested}) exceeds GPU device limit ({limit})"),
            Self::NoAdapter => write!(f, "no compatible headless wgpu adapter found"),
            Self::RequestDevice(msg) => write!(f, "failed to request wgpu device: {msg}"),
            Self::BufferMap(msg) => write!(f, "failed to map GPU staging buffer: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<SeriesError> for GpuError {
    fn from(err: SeriesError) -> Self {
        Self::Series(err)
    }
}

/// Compressed `SSP1` archive uploaded to GPU VRAM together with its block descriptors.
pub struct UploadedArchive {
    /// Compressed `SSP1` bytes stored as little-endian `u32` words in VRAM.
    pub ssp_words_buf: wgpu::Buffer,
    /// Array of [`BlockChannelDesc`] descriptors in VRAM.
    pub channel_descs_buf: wgpu::Buffer,
    /// Array of [`BlockTsDesc`] descriptors in VRAM.
    pub ts_descs_buf: wgpu::Buffer,
    /// Number of channels in the archive.
    pub channel_count: u32,
    /// Total samples per channel.
    pub total_samples: u32,
    /// Archive scalar type (`F64` or `F32`).
    pub value_type: ValueType,
    /// Number of `(block, channel)` GPU work items.
    pub channel_desc_count: u32,
    /// Number of block timestamp GPU work items.
    pub ts_desc_count: u32,
    /// Compressed byte size uploaded over PCIe.
    pub compressed_bytes: usize,
}

impl UploadedArchive {
    /// Byte size required for a column-major `f64` (`vec2<u32>`) VRAM output buffer.
    pub fn f64_output_bytes(&self) -> Result<u64, GpuError> {
        u64::from(self.total_samples)
            .checked_mul(u64::from(self.channel_count))
            .and_then(|n| n.checked_mul(8))
            .ok_or(GpuError::Overflow)
    }

    /// Byte size required for a column-major `f32` VRAM output buffer.
    pub fn f32_output_bytes(&self) -> Result<u64, GpuError> {
        u64::from(self.total_samples)
            .checked_mul(u64::from(self.channel_count))
            .and_then(|n| n.checked_mul(4))
            .ok_or(GpuError::Overflow)
    }

    /// Byte size required for an `i64` (`vec2<u32>`) VRAM timestamp output buffer.
    pub fn timestamps_output_bytes(&self) -> Result<u64, GpuError> {
        u64::from(self.total_samples)
            .checked_mul(8)
            .ok_or(GpuError::Overflow)
    }
}

/// Zero-readback VRAM buffer produced by a GPU compute decode dispatch.
pub struct GpuDecodedBuffer {
    /// GPU-resident storage buffer holding the decoded column-major output.
    pub buffer: wgpu::Buffer,
    /// Exact valid byte length inside `buffer`.
    pub byte_len: u64,
    /// Number of channels (`1` for timestamp buffers).
    pub channel_count: u32,
    /// Number of samples per channel.
    pub total_samples: u32,
}

/// Pre-parsed host descriptors ready for upload (allows timing PCIe upload separately from CPU parse).
pub struct PreparedArchive {
    pub padded_words: Vec<u8>,
    pub channel_descs: Vec<BlockChannelDesc>,
    pub ts_descs: Vec<BlockTsDesc>,
    pub channel_count: u32,
    pub total_samples: u32,
    pub value_type: ValueType,
    pub compressed_bytes: usize,
}

/// Parse an `SSP1` archive on the host and build compact 32-byte GPU descriptors.
///
/// Set `verify_crc` to `true` to validate all block CRC-32C checksums before upload.
pub fn prepare_archive(ssp: &[u8], verify_crc: bool) -> Result<PreparedArchive, GpuError> {
    let archive = SspArchive::open(ssp)?;
    if verify_crc {
        archive.verify()?;
    }
    let hdr = archive.header();
    let total_samples = u32::try_from(hdr.total_samples).map_err(|_| GpuError::Overflow)?;
    let channel_count = hdr.channel_count;
    let total_elems = u64::from(total_samples)
        .checked_mul(u64::from(channel_count))
        .ok_or(GpuError::Overflow)?;
    if u32::try_from(total_elems).is_err() {
        return Err(GpuError::Overflow);
    }

    let ch_slices = archive.channel_bitstream_slices()?;
    let ts_slices = archive.timestamp_bitstream_slices()?;

    let mut channel_descs = Vec::with_capacity(ch_slices.len());
    for s in ch_slices {
        let out_offset = s
            .channel_index
            .checked_mul(total_samples)
            .and_then(|base| base.checked_add(s.out_sample_offset))
            .ok_or(GpuError::Overflow)?;
        channel_descs.push(BlockChannelDesc {
            payload_byte_off: s.payload_byte_offset,
            bit_len: s.bit_len,
            first_lo: s.first_value_bits as u32,
            first_hi: (s.first_value_bits >> 32) as u32,
            out_offset,
            sample_count: s.sample_count,
            flags: (s.value_type as u32) | ((s.codec_id as u32) << 8),
            _pad: 0,
        });
    }

    let mut ts_descs = Vec::with_capacity(ts_slices.len());
    for s in ts_slices {
        let t0 = s.t0_ms as u64;
        let dt0 = s.dt0_ms as u64;
        ts_descs.push(BlockTsDesc {
            payload_byte_off: s.payload_byte_offset,
            ts_bit_len: s.ts_bit_len,
            t0_lo: t0 as u32,
            t0_hi: (t0 >> 32) as u32,
            dt0_lo: dt0 as u32,
            dt0_hi: (dt0 >> 32) as u32,
            out_offset: s.out_sample_offset,
            sample_count: s.sample_count,
        });
    }

    // Pad compressed SSP1 bytes to a 4-byte boundary (+ 4 guard bytes for unaligned u32 reads).
    let padded_len = (ssp.len().div_ceil(4) + 1) * 4;
    let mut padded_words = Vec::with_capacity(padded_len);
    padded_words.extend_from_slice(ssp);
    padded_words.resize(padded_len, 0);

    Ok(PreparedArchive {
        padded_words,
        channel_descs,
        ts_descs,
        channel_count,
        total_samples,
        value_type: hdr.value_type,
        compressed_bytes: ssp.len(),
    })
}

/// Request a headless compute `wgpu::Device` + `wgpu::Queue` (`compatible_surface: None`).
///
/// Requests the adapter's full storage-buffer limits so bulk multi-year (> 128 MiB) VRAM
/// decodes succeed on discrete GPUs.
#[cfg(not(target_arch = "wasm32"))]
pub fn request_headless_device() -> Result<(wgpu::AdapterInfo, wgpu::Device, wgpu::Queue), GpuError>
{
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok_or(GpuError::NoAdapter)?;

    let info = adapter.get_info();
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("sub-seriespack-gpu-headless"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| GpuError::RequestDevice(e.to_string()))?;

    Ok((info, device, queue))
}

/// Portable `wgpu` compute decoder holding all 4 compiled `SSP1` pipelines.
pub struct SspGpuDecoder {
    bgl: wgpu::BindGroupLayout,
    pipe_f64_exact: wgpu::ComputePipeline,
    pipe_f64_to_f32: wgpu::ComputePipeline,
    pipe_f32_native: wgpu::ComputePipeline,
    pipe_timestamps: wgpu::ComputePipeline,
}

impl SspGpuDecoder {
    /// Compile all 4 baseline-portable WGSL compute pipelines on `device`.
    pub fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssp1-decode-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssp1-decode-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipe_f64_exact =
            create_pipeline(device, &layout, "decode_f64_exact", DECODE_F64_EXACT_WGSL);
        let pipe_f64_to_f32 =
            create_pipeline(device, &layout, "decode_f64_to_f32", DECODE_F64_TO_F32_WGSL);
        let pipe_f32_native =
            create_pipeline(device, &layout, "decode_f32_native", DECODE_F32_NATIVE_WGSL);
        let pipe_timestamps = create_pipeline(
            device,
            &layout,
            "decode_timestamps_dod",
            DECODE_TIMESTAMPS_DOD_WGSL,
        );

        Self {
            bgl,
            pipe_f64_exact,
            pipe_f64_to_f32,
            pipe_f32_native,
            pipe_timestamps,
        }
    }

    /// Upload a [`PreparedArchive`] to GPU VRAM (1× compressed PCIe transfer + compact descriptors),
    /// validating all storage buffer sizes against `device.limits()`.
    pub fn upload_prepared(
        &self,
        device: &wgpu::Device,
        prep: &PreparedArchive,
    ) -> Result<UploadedArchive, GpuError> {
        check_storage_buffer_limit(
            device,
            "compressed SSP1 storage buffer",
            prep.padded_words.len() as u64,
        )?;
        let ch_bytes: &[u8] = if prep.channel_descs.is_empty() {
            &[0u8; 32]
        } else {
            bytemuck::cast_slice(&prep.channel_descs)
        };
        check_storage_buffer_limit(
            device,
            "channel descriptor storage buffer",
            ch_bytes.len() as u64,
        )?;
        let ts_bytes: &[u8] = if prep.ts_descs.is_empty() {
            &[0u8; 32]
        } else {
            bytemuck::cast_slice(&prep.ts_descs)
        };
        check_storage_buffer_limit(
            device,
            "timestamp descriptor storage buffer",
            ts_bytes.len() as u64,
        )?;

        let ssp_words_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssp1-compressed-words"),
            contents: &prep.padded_words,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let channel_descs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssp1-channel-descs"),
            contents: ch_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let ts_descs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ssp1-ts-descs"),
            contents: ts_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        Ok(UploadedArchive {
            ssp_words_buf,
            channel_descs_buf,
            ts_descs_buf,
            channel_count: prep.channel_count,
            total_samples: prep.total_samples,
            value_type: prep.value_type,
            channel_desc_count: prep.channel_descs.len() as u32,
            ts_desc_count: prep.ts_descs.len() as u32,
            compressed_bytes: prep.compressed_bytes,
        })
    }

    /// Parse and upload an `SSP1` archive directly to GPU VRAM.
    pub fn upload_archive(
        &self,
        device: &wgpu::Device,
        ssp: &[u8],
        verify_crc: bool,
    ) -> Result<UploadedArchive, GpuError> {
        let prep = prepare_archive(ssp, verify_crc)?;
        self.upload_prepared(device, &prep)
    }

    /// Allocate a VRAM storage buffer for decoded output (with optional `COPY_SRC` for readback),
    /// validating `byte_len` against `device.limits()`.
    pub fn create_output_buffer(
        &self,
        device: &wgpu::Device,
        label: &str,
        byte_len: u64,
        allow_readback: bool,
    ) -> Result<wgpu::Buffer, GpuError> {
        let size = byte_len.max(8);
        check_storage_buffer_limit(device, "decoded VRAM output storage buffer", size)?;
        let mut usage = wgpu::BufferUsages::STORAGE;
        if allow_readback {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        Ok(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        }))
    }

    /// Record a `decode_f64_exact` compute dispatch into `encoder` targeting `out_buf` (zero readback).
    pub fn encode_f64_exact(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploaded: &UploadedArchive,
        out_buf: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        if uploaded.value_type != ValueType::F64 {
            return Err(GpuError::InvalidValueType {
                expected: "F64",
                actual: uploaded.value_type,
            });
        }
        self.record_dispatch(
            device,
            encoder,
            &self.pipe_f64_exact,
            &uploaded.ssp_words_buf,
            &uploaded.channel_descs_buf,
            out_buf,
            uploaded.channel_desc_count,
            "ssp1-decode-f64-exact",
        )
    }

    /// Record a `decode_f64_to_f32` compute dispatch into `encoder` targeting `out_buf` (zero readback).
    pub fn encode_f64_to_f32(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploaded: &UploadedArchive,
        out_buf: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        if uploaded.value_type != ValueType::F64 {
            return Err(GpuError::InvalidValueType {
                expected: "F64",
                actual: uploaded.value_type,
            });
        }
        self.record_dispatch(
            device,
            encoder,
            &self.pipe_f64_to_f32,
            &uploaded.ssp_words_buf,
            &uploaded.channel_descs_buf,
            out_buf,
            uploaded.channel_desc_count,
            "ssp1-decode-f64-to-f32",
        )
    }

    /// Record a `decode_f32_native` compute dispatch into `encoder` targeting `out_buf` (zero readback).
    pub fn encode_f32_native(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploaded: &UploadedArchive,
        out_buf: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        if uploaded.value_type != ValueType::F32 {
            return Err(GpuError::InvalidValueType {
                expected: "F32",
                actual: uploaded.value_type,
            });
        }
        self.record_dispatch(
            device,
            encoder,
            &self.pipe_f32_native,
            &uploaded.ssp_words_buf,
            &uploaded.channel_descs_buf,
            out_buf,
            uploaded.channel_desc_count,
            "ssp1-decode-f32-native",
        )
    }

    /// Record a `decode_timestamps_dod` compute dispatch into `encoder` targeting `out_buf` (zero readback).
    pub fn encode_timestamps_dod(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uploaded: &UploadedArchive,
        out_buf: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        self.record_dispatch(
            device,
            encoder,
            &self.pipe_timestamps,
            &uploaded.ssp_words_buf,
            &uploaded.ts_descs_buf,
            out_buf,
            uploaded.ts_desc_count,
            "ssp1-decode-timestamps-dod",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dispatch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        ssp_buf: &wgpu::Buffer,
        descs_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        work_items: u32,
        label: &str,
    ) -> Result<(), GpuError> {
        if work_items == 0 {
            return Ok(());
        }
        let total_wgs = work_items.div_ceil(WORKGROUP_SIZE);
        let max_x = device.limits().max_compute_workgroups_per_dimension.max(1);
        let wg_x = total_wgs.min(max_x);
        let wg_y = total_wgs.div_ceil(max_x);
        if wg_y > max_x {
            return Err(GpuError::ExceedsDeviceLimit {
                what: "2D compute workgroups",
                requested: u64::from(total_wgs),
                limit: u64::from(max_x) * u64::from(max_x),
            });
        }

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ssp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: descs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
        Ok(())
    }

    /// Decode an `SSP1` `F64` archive directly into a new VRAM buffer (zero CPU readback).
    pub fn dispatch_f64_exact(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uploaded: &UploadedArchive,
        allow_readback: bool,
    ) -> Result<GpuDecodedBuffer, GpuError> {
        let byte_len = uploaded.f64_output_bytes()?;
        let out_buf =
            self.create_output_buffer(device, "ssp1-vram-f64", byte_len, allow_readback)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssp1-dispatch-f64-exact"),
        });
        self.encode_f64_exact(device, &mut enc, uploaded, &out_buf)?;
        queue.submit(Some(enc.finish()));
        Ok(GpuDecodedBuffer {
            buffer: out_buf,
            byte_len,
            channel_count: uploaded.channel_count,
            total_samples: uploaded.total_samples,
        })
    }

    /// Decode an `SSP1` `F64` archive directly into a new VRAM `f32` buffer (zero CPU readback).
    pub fn dispatch_f64_to_f32(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uploaded: &UploadedArchive,
        allow_readback: bool,
    ) -> Result<GpuDecodedBuffer, GpuError> {
        let byte_len = uploaded.f32_output_bytes()?;
        let out_buf =
            self.create_output_buffer(device, "ssp1-vram-f64-to-f32", byte_len, allow_readback)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssp1-dispatch-f64-to-f32"),
        });
        self.encode_f64_to_f32(device, &mut enc, uploaded, &out_buf)?;
        queue.submit(Some(enc.finish()));
        Ok(GpuDecodedBuffer {
            buffer: out_buf,
            byte_len,
            channel_count: uploaded.channel_count,
            total_samples: uploaded.total_samples,
        })
    }

    /// Decode an `SSP1` `F32` archive directly into a new VRAM `f32` buffer (zero CPU readback).
    pub fn dispatch_f32_native(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uploaded: &UploadedArchive,
        allow_readback: bool,
    ) -> Result<GpuDecodedBuffer, GpuError> {
        let byte_len = uploaded.f32_output_bytes()?;
        let out_buf =
            self.create_output_buffer(device, "ssp1-vram-f32", byte_len, allow_readback)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssp1-dispatch-f32-native"),
        });
        self.encode_f32_native(device, &mut enc, uploaded, &out_buf)?;
        queue.submit(Some(enc.finish()));
        Ok(GpuDecodedBuffer {
            buffer: out_buf,
            byte_len,
            channel_count: uploaded.channel_count,
            total_samples: uploaded.total_samples,
        })
    }

    /// Decode `SSP1` DoD timestamps directly into a new VRAM `i64` (`vec2<u32>`) buffer (zero readback).
    pub fn dispatch_timestamps_dod(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uploaded: &UploadedArchive,
        allow_readback: bool,
    ) -> Result<GpuDecodedBuffer, GpuError> {
        let byte_len = uploaded.timestamps_output_bytes()?;
        let out_buf =
            self.create_output_buffer(device, "ssp1-vram-timestamps", byte_len, allow_readback)?;
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ssp1-dispatch-timestamps"),
        });
        self.encode_timestamps_dod(device, &mut enc, uploaded, &out_buf)?;
        queue.submit(Some(enc.finish()));
        Ok(GpuDecodedBuffer {
            buffer: out_buf,
            byte_len,
            channel_count: 1,
            total_samples: uploaded.total_samples,
        })
    }

    /// Double-buffered chunked PCIe streaming decode for multi-archive `SSP1` `F64` batches.
    ///
    /// Allocates 2 ping-pong input upload buffers (`STORAGE | COPY_DST`) sized to the largest
    /// chunk and overlaps compressed chunk DMA uploads (`queue.write_buffer`) with GPU compute
    /// execution into `out_buffers[i]` before waiting once at completion.
    pub fn decode_f64_exact_streamed(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        chunks: &[&PreparedArchive],
        out_buffers: &[&wgpu::Buffer],
    ) -> Result<(), GpuError> {
        if chunks.len() != out_buffers.len() {
            return Err(GpuError::BufferMap(format!(
                "chunks length ({}) != out_buffers length ({})",
                chunks.len(),
                out_buffers.len()
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }

        let mut max_words_bytes: u64 = 32;
        let mut max_descs_bytes: u64 = 32;
        for (prep, out_buf) in chunks.iter().zip(out_buffers.iter()) {
            if prep.value_type != ValueType::F64 {
                return Err(GpuError::InvalidValueType {
                    expected: "F64",
                    actual: prep.value_type,
                });
            }
            let needed = u64::from(prep.total_samples)
                .checked_mul(u64::from(prep.channel_count))
                .and_then(|n| n.checked_mul(8))
                .ok_or(GpuError::Overflow)?;
            if out_buf.size() < needed {
                return Err(GpuError::BufferMap(format!(
                    "output buffer size ({}) < required ({needed})",
                    out_buf.size()
                )));
            }
            max_words_bytes = max_words_bytes.max(prep.padded_words.len() as u64);
            let db = (prep.channel_descs.len() * std::mem::size_of::<BlockChannelDesc>()) as u64;
            max_descs_bytes = max_descs_bytes.max(db);
        }
        check_storage_buffer_limit(device, "streamed SSP1 words buffer", max_words_bytes)?;
        check_storage_buffer_limit(device, "streamed channel desc buffer", max_descs_bytes)?;

        let make_slot = |label_w: &str, label_d: &str| {
            let w_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label_w),
                size: max_words_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let d_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label_d),
                size: max_descs_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (w_buf, d_buf)
        };
        let slots = [
            make_slot("ssp1-stream-words-0", "ssp1-stream-descs-0"),
            make_slot("ssp1-stream-words-1", "ssp1-stream-descs-1"),
        ];

        for (ci, (prep, out_buf)) in chunks.iter().zip(out_buffers.iter()).enumerate() {
            let slot = &slots[ci & 1];
            queue.write_buffer(&slot.0, 0, &prep.padded_words);
            let ch_bytes: &[u8] = if prep.channel_descs.is_empty() {
                &[0u8; 32]
            } else {
                bytemuck::cast_slice(&prep.channel_descs)
            };
            queue.write_buffer(&slot.1, 0, ch_bytes);

            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ssp1-stream-decode-f64"),
            });
            self.record_dispatch(
                device,
                &mut enc,
                &self.pipe_f64_exact,
                &slot.0,
                &slot.1,
                out_buf,
                prep.channel_descs.len() as u32,
                "ssp1-stream-decode-f64-exact",
            )?;
            queue.submit(Some(enc.finish()));
            device.poll(wgpu::Maintain::Poll);
        }
        device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    /// Upload, decode bit-exact `f64` on GPU, and read back column-major channels to the host.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_f64_exact_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ssp: &[u8],
    ) -> Result<Vec<Vec<f64>>, GpuError> {
        let uploaded = self.upload_archive(device, ssp, true)?;
        let gpu_buf = self.dispatch_f64_exact(device, queue, &uploaded, true)?;
        let raw = readback_bytes(device, queue, &gpu_buf.buffer, gpu_buf.byte_len)?;
        Ok(unpack_f64_columns(
            &raw,
            uploaded.channel_count as usize,
            uploaded.total_samples as usize,
        ))
    }

    /// Upload, decode `f64 -> f32` on GPU, and read back column-major `f32` channels to the host.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_f64_to_f32_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ssp: &[u8],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let uploaded = self.upload_archive(device, ssp, true)?;
        let gpu_buf = self.dispatch_f64_to_f32(device, queue, &uploaded, true)?;
        let raw = readback_bytes(device, queue, &gpu_buf.buffer, gpu_buf.byte_len)?;
        Ok(unpack_f32_columns(
            &raw,
            uploaded.channel_count as usize,
            uploaded.total_samples as usize,
        ))
    }

    /// Upload, decode bit-exact `f32` on GPU, and read back column-major `f32` channels to the host.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_f32_native_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ssp: &[u8],
    ) -> Result<Vec<Vec<f32>>, GpuError> {
        let uploaded = self.upload_archive(device, ssp, true)?;
        let gpu_buf = self.dispatch_f32_native(device, queue, &uploaded, true)?;
        let raw = readback_bytes(device, queue, &gpu_buf.buffer, gpu_buf.byte_len)?;
        Ok(unpack_f32_columns(
            &raw,
            uploaded.channel_count as usize,
            uploaded.total_samples as usize,
        ))
    }

    /// Upload, decode bit-exact DoD `i64` timestamps on GPU, and read back to the host.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn decode_timestamps_dod_readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ssp: &[u8],
    ) -> Result<Vec<i64>, GpuError> {
        let uploaded = self.upload_archive(device, ssp, true)?;
        let gpu_buf = self.dispatch_timestamps_dod(device, queue, &uploaded, true)?;
        let raw = readback_bytes(device, queue, &gpu_buf.buffer, gpu_buf.byte_len)?;
        Ok(unpack_i64_slice(&raw, uploaded.total_samples as usize))
    }
}

fn check_storage_buffer_limit(
    device: &wgpu::Device,
    what: &'static str,
    byte_len: u64,
) -> Result<(), GpuError> {
    let limits = device.limits();
    if byte_len > limits.max_buffer_size {
        return Err(GpuError::ExceedsDeviceLimit {
            what,
            requested: byte_len,
            limit: limits.max_buffer_size,
        });
    }
    let max_binding = u64::from(limits.max_storage_buffer_binding_size);
    if byte_len > max_binding {
        return Err(GpuError::ExceedsDeviceLimit {
            what,
            requested: byte_len,
            limit: max_binding,
        });
    }
    Ok(())
}

fn create_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    entry_point: &str,
    wgsl: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry_point),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// Synchronously copy `byte_len` bytes from a `COPY_SRC` VRAM buffer back to host RAM.
#[cfg(not(target_arch = "wasm32"))]
pub fn readback_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<u8>, GpuError> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ssp1-readback-staging"),
        size: byte_len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ssp1-readback-copy"),
    });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| GpuError::BufferMap(e.to_string()))?
        .map_err(|e| GpuError::BufferMap(e.to_string()))?;

    let view = slice.get_mapped_range();
    let out = view.to_vec();
    drop(view);
    staging.unmap();
    Ok(out)
}

/// Unpack a column-major little-endian `f64` byte buffer into per-channel vectors.
pub fn unpack_f64_columns(raw: &[u8], channel_count: usize, total_samples: usize) -> Vec<Vec<f64>> {
    let stride = total_samples
        .checked_mul(8)
        .expect("unpack_f64_columns stride overflow");
    let total_bytes = channel_count
        .checked_mul(stride)
        .expect("unpack_f64_columns byte length overflow");
    assert!(
        raw.len() >= total_bytes,
        "unpack_f64_columns buffer too short: got {}, need {total_bytes}",
        raw.len()
    );
    let mut cols = Vec::with_capacity(channel_count);
    for ch in 0..channel_count {
        let slice = &raw[ch * stride..(ch + 1) * stride];
        let mut col = Vec::with_capacity(total_samples);
        for c in slice.chunks_exact(8) {
            col.push(f64::from_bits(u64::from_le_bytes([
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
            ])));
        }
        cols.push(col);
    }
    cols
}

/// Unpack a column-major little-endian `f32` byte buffer into per-channel vectors.
pub fn unpack_f32_columns(raw: &[u8], channel_count: usize, total_samples: usize) -> Vec<Vec<f32>> {
    let stride = total_samples
        .checked_mul(4)
        .expect("unpack_f32_columns stride overflow");
    let total_bytes = channel_count
        .checked_mul(stride)
        .expect("unpack_f32_columns byte length overflow");
    assert!(
        raw.len() >= total_bytes,
        "unpack_f32_columns buffer too short: got {}, need {total_bytes}",
        raw.len()
    );
    let mut cols = Vec::with_capacity(channel_count);
    for ch in 0..channel_count {
        let slice = &raw[ch * stride..(ch + 1) * stride];
        let mut col = Vec::with_capacity(total_samples);
        for c in slice.chunks_exact(4) {
            col.push(f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
        }
        cols.push(col);
    }
    cols
}

/// Unpack a little-endian `i64` timestamp byte buffer into a host vector.
pub fn unpack_i64_slice(raw: &[u8], total_samples: usize) -> Vec<i64> {
    let total_bytes = total_samples
        .checked_mul(8)
        .expect("unpack_i64_slice byte length overflow");
    assert!(
        raw.len() >= total_bytes,
        "unpack_i64_slice buffer too short: got {}, need {total_bytes}",
        raw.len()
    );
    let mut out = Vec::with_capacity(total_samples);
    for c in raw[..total_bytes].chunks_exact(8) {
        out.push(i64::from_le_bytes([
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        ]));
    }
    out
}
