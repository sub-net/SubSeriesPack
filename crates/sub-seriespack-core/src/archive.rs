//! Seekable `SSP1` multi-block archive writer, reader, range-query engine, and min/max binner.
//!
//! Available under the `alloc` feature (enabled by default). Optional multi-core block
//! parallelism is enabled via the zero-dependency `parallel` feature (`std::thread::scope`).

use alloc::vec;
use alloc::vec::Vec;

use crate::bits::{BitReader, BitWriter, SliceBitReader, VecBitWriter};
use crate::bounded::{decode_bounded_f64_into_slice, AlertManifest};
use crate::crc32::crc32c;
use crate::dexor::{
    decode_binary_xor_f64_into_slice, encode_binary_xor_f64_block, DeXorValueStateF32,
    DeXorValueStateF64,
};
use crate::error::SeriesError;
use crate::timestamp::{decode_dod_slice_fast, encode_dod};
use crate::wire::{
    BlockIndexEntry, BlockMeta, SspHeader, ValueType, CODEC_ALERT_BOUNDED, CODEC_BINARY_XOR,
    CODEC_DEXOR, CODEC_UNIFORM_BOUNDED, FLAG_ADAPTIVE_XOR, FLAG_BOUNDED_ALERT,
    FLAG_HAS_FOOTER_INDEX, FLAG_MULTI_CHANNEL, MAX_BLOCK_SAMPLES, MAX_CHANNELS, MIN_BLOCK_SAMPLES,
    SSP1_HEADER_LEN, SSP1_VERSION,
};

/// Minimum valid block payload header size in bytes:
/// `sample_count(4) + t0_ms(8) + dt0_ms(8) + ts_bit_len(4) = 24`.
const MIN_BLOCK_PAYLOAD_HEADER: usize = 24;

/// Decoded multi-channel `f64` time series.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodedSeriesF64 {
    /// Decoded `i64` UTC millisecond timestamps.
    pub timestamps: Vec<i64>,
    /// Per-channel `f64` value vectors, each of length `timestamps.len()`.
    pub channels: Vec<Vec<f64>>,
}

/// Decoded multi-channel `f32` time series.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodedSeriesF32 {
    /// Decoded `i64` UTC millisecond timestamps.
    pub timestamps: Vec<i64>,
    /// Per-channel `f32` value vectors, each of length `timestamps.len()`.
    pub channels: Vec<Vec<f32>>,
}

/// One aggregated min/max envelope bin returned by [`SspArchive::decode_minmax_bins`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinMaxBin {
    /// Earliest timestamp (`i64` UTC ms) contributing to this bin.
    pub t_start_ms: i64,
    /// Latest timestamp (`i64` UTC ms) contributing to this bin.
    pub t_end_ms: i64,
    /// Minimum non-NaN value observed in this bin (`NaN` if all samples in the bin were `NaN`).
    pub v_min: f64,
    /// Maximum non-NaN value observed in this bin (`NaN` if all samples in the bin were `NaN`).
    pub v_max: f64,
    /// Number of samples represented by this bin.
    pub sample_count: u64,
}

/// Breakdown of bit and byte counts inside an `SSP1` archive (useful for `info` and `measure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveBitStats {
    /// Total encoded timestamp bits (including block `t0_ms` / `dt0_ms` + DoD payload).
    pub timestamp_bits: u64,
    /// Total encoded value bits across all channels (including block first values + DeXOR payloads).
    pub value_bits: u64,
    /// Fixed header byte size (`40`).
    pub header_bytes: u64,
    /// Total raw block payload bytes.
    pub payload_bytes: u64,
    /// Footer Block Directory byte size.
    pub index_bytes: u64,
    /// Total archive byte length.
    pub total_bytes: u64,
}

/// Zero-copy descriptor of one independent `(block, channel)` DeXOR bitstream inside an `SSP1`
/// archive, intended for GPU compute dispatch (`sub-seriespack-gpu`) and parallel decoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockChannelSlice {
    /// Zero-based block index within the archive.
    pub block_index: u32,
    /// Zero-based channel index within the block.
    pub channel_index: u32,
    /// Absolute byte offset from the start of the `SSP1` archive to the channel's DeXOR bitstream.
    pub payload_byte_offset: u32,
    /// Exact number of valid bits in this channel's DeXOR bitstream (`0` if `sample_count == 1`).
    pub bit_len: u32,
    /// Raw IEEE-754 bits of the block's first sample (`u64` for `F64`, zero-extended `u32` for `F32`).
    pub first_value_bits: u64,
    /// Starting sample index of this block (`0..total_samples`) within the channel output buffer.
    pub out_sample_offset: u32,
    /// Number of samples in this block (`>= 1`).
    pub sample_count: u32,
    /// Scalar representation (`ValueType::F64` or `ValueType::F32`).
    pub value_type: ValueType,
    /// Per-channel codec identifier (`0 = DeXOR`, `1 = Gorilla Binary-XOR`).
    pub codec_id: u8,
}

/// Zero-copy descriptor of one independent block's Delta-of-Delta timestamp bitstream inside an
/// `SSP1` archive, intended for GPU compute dispatch (`sub-seriespack-gpu`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockTsSlice {
    /// Zero-based block index within the archive.
    pub block_index: u32,
    /// Absolute byte offset from the start of the `SSP1` archive to the DoD timestamp bitstream.
    pub payload_byte_offset: u32,
    /// Exact number of valid bits in the DoD bitstream (`0` if `sample_count <= 2`).
    pub ts_bit_len: u32,
    /// First timestamp of the block (`i64` UTC ms).
    pub t0_ms: i64,
    /// First wrapping delta `t1 - t0` (`0` if `sample_count == 1`).
    pub dt0_ms: i64,
    /// Starting sample index of this block (`0..total_samples`) in the timestamp output buffer.
    pub out_sample_offset: u32,
    /// Number of timestamps in this block (`>= 1`).
    pub sample_count: u32,
}

/// Single-pass `SSP1` multi-block archive builder.
#[derive(Debug, Clone)]
pub struct BlockWriter {
    value_type: ValueType,
    channel_count: u32,
    block_samples: usize,
    payload: Vec<u8>,
    blocks: Vec<BlockIndexEntry>,
    total_samples: u64,
    buf_ts: Vec<i64>,
    buf_f64: Vec<Vec<f64>>,
    buf_f32: Vec<Vec<f32>>,
    bit_scratch: VecBitWriter,
    xor_scratch: VecBitWriter,
}

impl BlockWriter {
    /// Creates a new `f64` `SSP1` archive writer with `channel_count >= 1` and
    /// `block_samples in 64..=65536`.
    pub fn new_f64(channel_count: u32, block_samples: u32) -> Result<Self, SeriesError> {
        Self::new_inner(ValueType::F64, channel_count, block_samples, 0)
    }

    /// Creates a new `f32` `SSP1` archive writer with `channel_count >= 1` and
    /// `block_samples in 64..=65536`.
    pub fn new_f32(channel_count: u32, block_samples: u32) -> Result<Self, SeriesError> {
        Self::new_inner(ValueType::F32, channel_count, block_samples, 0)
    }

    fn new_inner(
        value_type: ValueType,
        channel_count: u32,
        block_samples: u32,
        expected_samples: usize,
    ) -> Result<Self, SeriesError> {
        if channel_count == 0 || channel_count > MAX_CHANNELS {
            return Err(SeriesError::InvalidChannelCount);
        }
        if !(MIN_BLOCK_SAMPLES..=MAX_BLOCK_SAMPLES).contains(&block_samples) {
            return Err(SeriesError::InvalidBlockSamples);
        }
        let bs = block_samples as usize;
        let ch = channel_count as usize;
        let est_bytes = if expected_samples > 0 {
            let per_sample_est = 1usize.saturating_add(ch.saturating_mul(2));
            SSP1_HEADER_LEN.saturating_add(expected_samples.saturating_mul(per_sample_est))
        } else {
            SSP1_HEADER_LEN + bs * 4
        };
        let est_blocks = if expected_samples > 0 {
            expected_samples.div_ceil(bs)
        } else {
            0
        };
        let mut payload = Vec::with_capacity(est_bytes);
        payload.resize(SSP1_HEADER_LEN, 0);

        let buf_f64 = if value_type == ValueType::F64 {
            (0..ch).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        };
        let buf_f32 = if value_type == ValueType::F32 {
            (0..ch).map(|_| Vec::new()).collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            value_type,
            channel_count,
            block_samples: bs,
            payload,
            blocks: Vec::with_capacity(est_blocks),
            total_samples: 0,
            buf_ts: Vec::new(),
            buf_f64,
            buf_f32,
            bit_scratch: VecBitWriter::with_capacity(bs * 4),
            xor_scratch: VecBitWriter::new(),
        })
    }

    /// Appends a single timestamped `f64` row (`values.len() == channel_count`).
    pub fn push_f64(&mut self, ts_ms: i64, values: &[f64]) -> Result<(), SeriesError> {
        if self.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(ValueType::F64 as u8));
        }
        if values.len() != self.channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        self.buf_ts.push(ts_ms);
        for (dst, &v) in self.buf_f64.iter_mut().zip(values.iter()) {
            dst.push(v);
        }
        if self.buf_ts.len() >= self.block_samples {
            self.flush_block()?;
        }
        Ok(())
    }

    /// Appends a single timestamped `f32` row (`values.len() == channel_count`).
    pub fn push_f32(&mut self, ts_ms: i64, values: &[f32]) -> Result<(), SeriesError> {
        if self.value_type != ValueType::F32 {
            return Err(SeriesError::InvalidValueType(ValueType::F32 as u8));
        }
        if values.len() != self.channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        self.buf_ts.push(ts_ms);
        for (dst, &v) in self.buf_f32.iter_mut().zip(values.iter()) {
            dst.push(v);
        }
        if self.buf_ts.len() >= self.block_samples {
            self.flush_block()?;
        }
        Ok(())
    }

    /// Appends columnar `f64` batches efficiently, flushing full blocks directly without extra copies.
    pub fn push_columns_f64(
        &mut self,
        timestamps: &[i64],
        channels: &[&[f64]],
    ) -> Result<(), SeriesError> {
        if self.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(ValueType::F64 as u8));
        }
        if channels.len() != self.channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        let n = timestamps.len();
        for ch in channels {
            if ch.len() != n {
                return Err(SeriesError::LengthMismatch);
            }
        }

        let mut offset = 0usize;
        while offset < n {
            if self.buf_ts.is_empty() && n - offset >= self.block_samples {
                let end = offset + self.block_samples;
                self.encode_f64_block(&timestamps[offset..end], channels, offset, end)?;
                offset = end;
            } else {
                let take = (self.block_samples - self.buf_ts.len()).min(n - offset);
                self.buf_ts
                    .extend_from_slice(&timestamps[offset..offset + take]);
                for (dst, src) in self.buf_f64.iter_mut().zip(channels.iter()) {
                    dst.extend_from_slice(&src[offset..offset + take]);
                }
                offset += take;
                if self.buf_ts.len() >= self.block_samples {
                    self.flush_block()?;
                }
            }
        }
        Ok(())
    }

    /// Appends columnar `f32` batches efficiently.
    pub fn push_columns_f32(
        &mut self,
        timestamps: &[i64],
        channels: &[&[f32]],
    ) -> Result<(), SeriesError> {
        if self.value_type != ValueType::F32 {
            return Err(SeriesError::InvalidValueType(ValueType::F32 as u8));
        }
        if channels.len() != self.channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        let n = timestamps.len();
        for ch in channels {
            if ch.len() != n {
                return Err(SeriesError::LengthMismatch);
            }
        }

        let mut offset = 0usize;
        while offset < n {
            if self.buf_ts.is_empty() && n - offset >= self.block_samples {
                let end = offset + self.block_samples;
                self.encode_f32_block(&timestamps[offset..end], channels, offset, end)?;
                offset = end;
            } else {
                let take = (self.block_samples - self.buf_ts.len()).min(n - offset);
                self.buf_ts
                    .extend_from_slice(&timestamps[offset..offset + take]);
                for (dst, src) in self.buf_f32.iter_mut().zip(channels.iter()) {
                    dst.extend_from_slice(&src[offset..offset + take]);
                }
                offset += take;
                if self.buf_ts.len() >= self.block_samples {
                    self.flush_block()?;
                }
            }
        }
        Ok(())
    }

    /// Multi-core parallel `f64` `SSP1` encoder using zero-dependency `std::thread::scope`.
    ///
    /// Produces a byte-for-byte identical `SSP1` archive to [`pack_f64`], parallelizing
    /// across independent blocks when `block_count >= 4`.
    #[cfg(feature = "parallel")]
    pub fn pack_f64_parallel(
        timestamps: &[i64],
        channels: &[&[f64]],
        block_samples: u32,
    ) -> Result<Vec<u8>, SeriesError> {
        pack_f64_parallel(timestamps, channels, block_samples)
    }

    /// Flushes any buffered samples, appends the Block Directory footer, computes the 40-byte
    /// header + CRC-32C, and returns the completed `SSP1` archive bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, SeriesError> {
        if !self.buf_ts.is_empty() {
            self.flush_block()?;
        }

        let index_offset = u64::try_from(self.payload.len()).map_err(|_| SeriesError::Overflow)?;
        if let Some(entry_len) = SspHeader::directory_entry_len(self.channel_count) {
            if let Some(dir_bytes) = (entry_len as usize).checked_mul(self.blocks.len()) {
                self.payload.reserve(dir_bytes);
            }
        }
        for entry in &self.blocks {
            entry.encode_into(&mut self.payload);
        }
        let index_byte_len = u32::try_from(self.payload.len() - (index_offset as usize))
            .map_err(|_| SeriesError::Overflow)?;
        let block_count = u32::try_from(self.blocks.len()).map_err(|_| SeriesError::Overflow)?;

        let mut flags = FLAG_HAS_FOOTER_INDEX | FLAG_ADAPTIVE_XOR;
        if self.channel_count > 1 {
            flags |= FLAG_MULTI_CHANNEL;
        }
        let header = SspHeader {
            version: SSP1_VERSION,
            value_type: self.value_type,
            flags,
            channel_count: self.channel_count,
            block_count,
            total_samples: self.total_samples,
            index_offset,
            index_byte_len,
            header_crc32: 0,
        };
        let encoded_hdr = header.encode();
        self.payload[0..SSP1_HEADER_LEN].copy_from_slice(&encoded_hdr);
        Ok(self.payload)
    }

    fn flush_block(&mut self) -> Result<(), SeriesError> {
        if self.buf_ts.is_empty() {
            return Ok(());
        }
        let n = self.buf_ts.len();
        match self.value_type {
            ValueType::F64 => {
                let ts = core::mem::take(&mut self.buf_ts);
                let chs = core::mem::take(&mut self.buf_f64);
                let slices: Vec<&[f64]> = chs.iter().map(Vec::as_slice).collect();
                let res = self.encode_f64_block(&ts, &slices, 0, n);
                self.buf_ts = ts;
                self.buf_ts.clear();
                self.buf_f64 = chs;
                for c in &mut self.buf_f64 {
                    c.clear();
                }
                res
            }
            ValueType::F32 => {
                let ts = core::mem::take(&mut self.buf_ts);
                let chs = core::mem::take(&mut self.buf_f32);
                let slices: Vec<&[f32]> = chs.iter().map(Vec::as_slice).collect();
                let res = self.encode_f32_block(&ts, &slices, 0, n);
                self.buf_ts = ts;
                self.buf_ts.clear();
                self.buf_f32 = chs;
                for c in &mut self.buf_f32 {
                    c.clear();
                }
                res
            }
        }
    }

    fn encode_f64_block(
        &mut self,
        ts: &[i64],
        channels: &[&[f64]],
        start: usize,
        end: usize,
    ) -> Result<(), SeriesError> {
        let entry = encode_f64_block_into(
            ts,
            channels,
            start,
            end,
            &mut self.payload,
            &mut self.bit_scratch,
            &mut self.xor_scratch,
        )?;
        self.blocks.push(entry);
        self.total_samples = self
            .total_samples
            .checked_add(ts.len() as u64)
            .ok_or(SeriesError::Overflow)?;
        Ok(())
    }

    fn encode_f32_block(
        &mut self,
        ts: &[i64],
        channels: &[&[f32]],
        start: usize,
        end: usize,
    ) -> Result<(), SeriesError> {
        let block_offset = u64::try_from(self.payload.len()).map_err(|_| SeriesError::Overflow)?;
        let (t_first_ms, t_last_ms) =
            encode_timestamps_into(ts, &mut self.payload, &mut self.bit_scratch)?;

        let mut channel_minmax = Vec::with_capacity(channels.len());
        for ch_full in channels {
            let slice = &ch_full[start..end];
            let first_val = slice[0];
            let first_bits = first_val.to_bits();
            self.payload.push(CODEC_DEXOR);
            self.payload.extend_from_slice(&first_bits.to_le_bytes());

            let f0 = first_val as f64;
            let (mut vmin, mut vmax, mut has_valid) = if f0.is_nan() {
                (f64::NAN, f64::NAN, false)
            } else {
                (f0, f0, true)
            };

            self.bit_scratch.clear();
            if slice.len() > 1 {
                let mut state = DeXorValueStateF32::new();
                state.init_first(first_bits);
                for &v in &slice[1..] {
                    let vf = v as f64;
                    if !vf.is_nan() {
                        if !has_valid {
                            vmin = vf;
                            vmax = vf;
                            has_valid = true;
                        } else {
                            if vf < vmin {
                                vmin = vf;
                            }
                            if vf > vmax {
                                vmax = vf;
                            }
                        }
                    }
                    state.encode_next(v, &mut self.bit_scratch)?;
                }
                self.bit_scratch.flush()?;
            }
            let ch_bit_len = u32::try_from(self.bit_scratch.bits_written())
                .map_err(|_| SeriesError::Overflow)?;
            self.payload.extend_from_slice(&ch_bit_len.to_le_bytes());
            self.payload.extend_from_slice(self.bit_scratch.as_bytes());
            channel_minmax.push((vmin, vmax));
        }

        let block_bytes = &self.payload[(block_offset as usize)..];
        let byte_len = u32::try_from(block_bytes.len()).map_err(|_| SeriesError::Overflow)?;
        let block_crc32 = crc32c(block_bytes);
        let sample_count = u32::try_from(ts.len()).map_err(|_| SeriesError::Overflow)?;

        self.blocks.push(BlockIndexEntry {
            t_first_ms,
            t_last_ms,
            byte_offset: block_offset,
            byte_len,
            sample_count,
            channel_minmax,
            block_crc32,
        });
        self.total_samples = self
            .total_samples
            .checked_add(ts.len() as u64)
            .ok_or(SeriesError::Overflow)?;
        Ok(())
    }
}

pub(crate) fn encode_timestamps_into(
    ts: &[i64],
    payload: &mut Vec<u8>,
    bit_scratch: &mut VecBitWriter,
) -> Result<(i64, i64), SeriesError> {
    let count = u32::try_from(ts.len()).map_err(|_| SeriesError::Overflow)?;
    let t0 = ts[0];
    let dt0 = if ts.len() >= 2 {
        ts[1].wrapping_sub(t0)
    } else {
        0
    };

    payload.extend_from_slice(&count.to_le_bytes());
    payload.extend_from_slice(&t0.to_le_bytes());
    payload.extend_from_slice(&dt0.to_le_bytes());

    // A constant cadence has exactly one zero bit per delta-of-delta.
    // Only use endpoint extrema after proving that the progression cannot wrap.
    if ts.len() >= 3
        && dt0
            .checked_mul(i64::from(count - 1))
            .and_then(|span| t0.checked_add(span))
            == ts.last().copied()
    {
        #[cfg(feature = "simd")]
        let regular = crate::simd::constant_delta(ts, dt0);
        #[cfg(not(feature = "simd"))]
        let regular = ts.windows(2).all(|w| w[1].wrapping_sub(w[0]) == dt0);
        if regular {
            let bits = count - 2;
            payload.extend_from_slice(&bits.to_le_bytes());
            payload.resize(payload.len() + (bits as usize).div_ceil(8), 0);
            let last = ts[ts.len() - 1];
            return Ok((t0.min(last), t0.max(last)));
        }
    }

    let mut t_min = t0;
    let mut t_max = t0;
    if ts.len() > 1 {
        t_min = t0.min(ts[1]);
        t_max = t0.max(ts[1]);
    }
    bit_scratch.clear();
    if ts.len() > 2 {
        let mut prev_ts = t0.wrapping_add(dt0);
        let mut prev_delta = dt0;
        let mut zero_run = 0u8;
        for &t in &ts[2..] {
            t_min = t_min.min(t);
            t_max = t_max.max(t);
            let delta = t.wrapping_sub(prev_ts);
            let dod = delta.wrapping_sub(prev_delta);
            prev_ts = t;
            prev_delta = delta;
            if dod == 0 {
                zero_run += 1;
                if zero_run == 64 {
                    bit_scratch.write_bits_masked(0, 64);
                    zero_run = 0;
                }
            } else {
                if zero_run > 0 {
                    bit_scratch.write_bits_masked(0, zero_run);
                    zero_run = 0;
                }
                encode_dod(dod, bit_scratch)?;
            }
        }
        if zero_run > 0 {
            bit_scratch.write_bits_masked(0, zero_run);
        }
        bit_scratch.flush()?;
    }
    let ts_bit_len =
        u32::try_from(bit_scratch.bits_written()).map_err(|_| SeriesError::Overflow)?;
    payload.extend_from_slice(&ts_bit_len.to_le_bytes());
    payload.extend_from_slice(bit_scratch.as_bytes());
    Ok((t_min, t_max))
}

fn encode_f64_block_into(
    ts: &[i64],
    channels: &[&[f64]],
    start: usize,
    end: usize,
    payload: &mut Vec<u8>,
    bit_scratch: &mut VecBitWriter,
    xor_scratch: &mut VecBitWriter,
) -> Result<BlockIndexEntry, SeriesError> {
    let block_offset = u64::try_from(payload.len()).map_err(|_| SeriesError::Overflow)?;
    let (t_first_ms, t_last_ms) = encode_timestamps_into(ts, payload, bit_scratch)?;

    let mut channel_minmax = Vec::with_capacity(channels.len());
    for ch_full in channels {
        let slice = &ch_full[start..end];
        let first_val = slice[0];
        let first_bits = first_val.to_bits();

        #[cfg(feature = "simd")]
        let (vmin, vmax) = crate::simd::minmax_f64(slice);
        #[cfg(not(feature = "simd"))]
        let (vmin, vmax) = {
            let mut lo = f64::NAN;
            let mut hi = f64::NAN;
            let mut has_valid = false;
            for &v in slice {
                if !v.is_nan() {
                    if !has_valid {
                        lo = v;
                        hi = v;
                        has_valid = true;
                    } else {
                        if v < lo {
                            lo = v;
                        }
                        if v > hi {
                            hi = v;
                        }
                    }
                }
            }
            (lo, hi)
        };

        bit_scratch.clear();
        let mut chosen_codec = CODEC_DEXOR;
        if slice.len() > 1 {
            let mut state = DeXorValueStateF64::new();
            state.init_first_encoder(first_bits);
            state.encode_block_slice(&slice[1..], bit_scratch)?;
            bit_scratch.flush()?;

            // Adaptive Binary-XOR fallback: trigger ONLY when DeXOR averages > 44 bits/val
            // (high-precision 53-bit streams); zero overhead on decimal sensor channels.
            let dexor_bits = bit_scratch.bits_written();
            let threshold_bits = ((slice.len() - 1) as u64).saturating_mul(44);
            if dexor_bits > threshold_bits {
                xor_scratch.clear();
                encode_binary_xor_f64_block(first_bits, &slice[1..], xor_scratch)?;
                xor_scratch.flush()?;
                if xor_scratch.bits_written() < dexor_bits {
                    chosen_codec = CODEC_BINARY_XOR;
                }
            }
        }

        payload.push(chosen_codec);
        payload.extend_from_slice(&first_bits.to_le_bytes());
        let active = if chosen_codec == CODEC_BINARY_XOR {
            &*xor_scratch
        } else {
            &*bit_scratch
        };
        let ch_bit_len = u32::try_from(active.bits_written()).map_err(|_| SeriesError::Overflow)?;
        payload.extend_from_slice(&ch_bit_len.to_le_bytes());
        payload.extend_from_slice(active.as_bytes());
        channel_minmax.push((vmin, vmax));
    }

    let block_bytes = &payload[(block_offset as usize)..];
    let byte_len = u32::try_from(block_bytes.len()).map_err(|_| SeriesError::Overflow)?;
    let block_crc32 = crc32c(block_bytes);
    let sample_count = u32::try_from(ts.len()).map_err(|_| SeriesError::Overflow)?;

    Ok(BlockIndexEntry {
        t_first_ms,
        t_last_ms,
        byte_offset: block_offset,
        byte_len,
        sample_count,
        channel_minmax,
        block_crc32,
    })
}

/// Convenience one-shot `SSP1` encoder for columnar `f64` series.
pub fn pack_f64(
    timestamps: &[i64],
    channels: &[&[f64]],
    block_samples: u32,
) -> Result<Vec<u8>, SeriesError> {
    let channel_count =
        u32::try_from(channels.len()).map_err(|_| SeriesError::InvalidChannelCount)?;
    let mut writer = BlockWriter::new_inner(
        ValueType::F64,
        channel_count,
        block_samples,
        timestamps.len(),
    )?;
    writer.push_columns_f64(timestamps, channels)?;
    writer.finish()
}

/// Multi-core parallel one-shot `SSP1` encoder for columnar `f64` series using zero-dependency
/// `std::thread::scope`. Byte-for-byte identical to [`pack_f64`].
#[cfg(feature = "parallel")]
pub fn pack_f64_parallel(
    timestamps: &[i64],
    channels: &[&[f64]],
    block_samples: u32,
) -> Result<Vec<u8>, SeriesError> {
    let channel_count =
        u32::try_from(channels.len()).map_err(|_| SeriesError::InvalidChannelCount)?;
    if channel_count == 0 || channel_count > MAX_CHANNELS {
        return Err(SeriesError::InvalidChannelCount);
    }
    if !(MIN_BLOCK_SAMPLES..=MAX_BLOCK_SAMPLES).contains(&block_samples) {
        return Err(SeriesError::InvalidBlockSamples);
    }
    let n = timestamps.len();
    for ch in channels {
        if ch.len() != n {
            return Err(SeriesError::LengthMismatch);
        }
    }
    let bs = block_samples as usize;
    let num_blocks = n.div_ceil(bs);
    if num_blocks < 4 {
        return pack_f64(timestamps, channels, block_samples);
    }
    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(num_blocks);
    if threads <= 1 {
        return pack_f64(timestamps, channels, block_samples);
    }

    type ChunkOut = Result<(Vec<u8>, Vec<BlockIndexEntry>), SeriesError>;
    let chunks: Vec<ChunkOut> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let b_start = (t * num_blocks) / threads;
            let b_end = ((t + 1) * num_blocks) / threads;
            handles.push(scope.spawn(move || -> ChunkOut {
                let mut local_payload = Vec::with_capacity((b_end - b_start) * bs * 2);
                let mut local_entries = Vec::with_capacity(b_end - b_start);
                let mut bit_scratch = VecBitWriter::with_capacity(bs * 4);
                let mut xor_scratch = VecBitWriter::new();
                for b in b_start..b_end {
                    let s = b * bs;
                    let e = (s + bs).min(n);
                    let entry = encode_f64_block_into(
                        &timestamps[s..e],
                        channels,
                        s,
                        e,
                        &mut local_payload,
                        &mut bit_scratch,
                        &mut xor_scratch,
                    )?;
                    local_entries.push(entry);
                }
                Ok((local_payload, local_entries))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or(Err(SeriesError::CorruptedStream("worker thread panicked")))
            })
            .collect()
    });

    let mut ready_chunks = Vec::with_capacity(chunks.len());
    let mut total_payload_bytes = 0usize;
    for chunk in chunks {
        let (buf, entries) = chunk?;
        total_payload_bytes = total_payload_bytes
            .checked_add(buf.len())
            .ok_or(SeriesError::Overflow)?;
        ready_chunks.push((buf, entries));
    }

    let entry_len =
        SspHeader::directory_entry_len(channel_count).ok_or(SeriesError::Overflow)? as usize;
    let dir_bytes = entry_len
        .checked_mul(num_blocks)
        .ok_or(SeriesError::Overflow)?;
    let total_size = SSP1_HEADER_LEN
        .checked_add(total_payload_bytes)
        .and_then(|s| s.checked_add(dir_bytes))
        .ok_or(SeriesError::Overflow)?;

    let mut out = Vec::with_capacity(total_size);
    out.resize(SSP1_HEADER_LEN, 0);

    let mut all_entries = Vec::with_capacity(num_blocks);
    for (buf, mut entries) in ready_chunks {
        let base_offset = u64::try_from(out.len()).map_err(|_| SeriesError::Overflow)?;
        out.extend_from_slice(&buf);
        for entry in &mut entries {
            entry.byte_offset = entry
                .byte_offset
                .checked_add(base_offset)
                .ok_or(SeriesError::Overflow)?;
        }
        all_entries.extend(entries);
    }

    let index_offset = u64::try_from(out.len()).map_err(|_| SeriesError::Overflow)?;
    for entry in &all_entries {
        entry.encode_into(&mut out);
    }
    let index_byte_len =
        u32::try_from(out.len() - (index_offset as usize)).map_err(|_| SeriesError::Overflow)?;
    let block_count = u32::try_from(all_entries.len()).map_err(|_| SeriesError::Overflow)?;

    let mut flags = FLAG_HAS_FOOTER_INDEX | FLAG_ADAPTIVE_XOR;
    if channel_count > 1 {
        flags |= FLAG_MULTI_CHANNEL;
    }
    let header = SspHeader {
        version: SSP1_VERSION,
        value_type: ValueType::F64,
        flags,
        channel_count,
        block_count,
        total_samples: n as u64,
        index_offset,
        index_byte_len,
        header_crc32: 0,
    };
    let encoded_hdr = header.encode();
    out[0..SSP1_HEADER_LEN].copy_from_slice(&encoded_hdr);
    Ok(out)
}

/// Convenience one-shot `SSP1` encoder for columnar `f32` series.
pub fn pack_f32(
    timestamps: &[i64],
    channels: &[&[f32]],
    block_samples: u32,
) -> Result<Vec<u8>, SeriesError> {
    let channel_count =
        u32::try_from(channels.len()).map_err(|_| SeriesError::InvalidChannelCount)?;
    let mut writer = BlockWriter::new_inner(
        ValueType::F32,
        channel_count,
        block_samples,
        timestamps.len(),
    )?;
    writer.push_columns_f32(timestamps, channels)?;
    writer.finish()
}

/// Stateless decoder for individual `SSP1` block payloads.
pub struct BlockReader;

impl BlockReader {
    /// Decodes a single `f64` block payload into freshly allocated timestamps and channel vectors.
    pub fn decode_block_f64(
        block_bytes: &[u8],
        channel_count: u32,
    ) -> Result<DecodedSeriesF64, SeriesError> {
        let ch_count = channel_count as usize;
        let sample_hint = peek_block_sample_count(block_bytes)?;
        let mut timestamps = Vec::with_capacity(sample_hint);
        let mut channels: Vec<Vec<f64>> = (0..ch_count)
            .map(|_| Vec::with_capacity(sample_hint))
            .collect();
        decode_block_f64_into(
            block_bytes,
            channel_count,
            false,
            false,
            &mut timestamps,
            &mut channels,
        )?;
        Ok(DecodedSeriesF64 {
            timestamps,
            channels,
        })
    }

    /// Decodes a single `f32` block payload into freshly allocated timestamps and channel vectors.
    pub fn decode_block_f32(
        block_bytes: &[u8],
        channel_count: u32,
    ) -> Result<DecodedSeriesF32, SeriesError> {
        let ch_count = channel_count as usize;
        let sample_hint = peek_block_sample_count(block_bytes)?;
        let mut timestamps = Vec::with_capacity(sample_hint);
        let mut channels: Vec<Vec<f32>> = (0..ch_count)
            .map(|_| Vec::with_capacity(sample_hint))
            .collect();
        decode_block_f32_into(
            block_bytes,
            channel_count,
            false,
            &mut timestamps,
            &mut channels,
        )?;
        Ok(DecodedSeriesF32 {
            timestamps,
            channels,
        })
    }

    /// Decodes only a single selected `channel` from a block payload (skipping other channels
    /// in `O(1)` using each channel's `channel_bit_len`). Works for both `F64` and `F32` blocks,
    /// widening `F32` samples to `f64` when requested.
    pub fn decode_block_channel_as_f64(
        block_bytes: &[u8],
        value_type: ValueType,
        channel_count: u32,
        channel: usize,
    ) -> Result<(Vec<i64>, Vec<f64>), SeriesError> {
        let sample_hint = peek_block_sample_count(block_bytes)?;
        let mut timestamps = Vec::with_capacity(sample_hint);
        let mut values = Vec::with_capacity(sample_hint);
        decode_block_channel_as_f64_into(
            block_bytes,
            value_type,
            channel_count,
            false,
            false,
            channel,
            &mut timestamps,
            &mut values,
        )?;
        Ok((timestamps, values))
    }
}

#[inline]
fn peek_block_sample_count(block_bytes: &[u8]) -> Result<usize, SeriesError> {
    if block_bytes.len() < MIN_BLOCK_PAYLOAD_HEADER {
        return Err(SeriesError::UnexpectedEof);
    }
    let sample_count = u32::from_le_bytes([
        block_bytes[0],
        block_bytes[1],
        block_bytes[2],
        block_bytes[3],
    ]);
    if sample_count == 0 || sample_count > MAX_BLOCK_SAMPLES {
        return Err(SeriesError::CorruptedStream("invalid block sample_count"));
    }
    Ok(sample_count as usize)
}

/// Decodes timestamps directly into pre-sized slice `dst[..n]` with burst DoD decoding.
fn decode_block_timestamps_into_slice(
    block_bytes: &[u8],
    dst: &mut [i64],
) -> Result<(u32, usize), SeriesError> {
    if block_bytes.len() < MIN_BLOCK_PAYLOAD_HEADER {
        return Err(SeriesError::UnexpectedEof);
    }
    let sample_count = u32::from_le_bytes([
        block_bytes[0],
        block_bytes[1],
        block_bytes[2],
        block_bytes[3],
    ]);
    if sample_count == 0 || sample_count > MAX_BLOCK_SAMPLES {
        return Err(SeriesError::CorruptedStream("invalid block sample_count"));
    }
    let n = sample_count as usize;
    if dst.len() != n {
        return Err(SeriesError::CorruptedStream(
            "decoded sample count mismatch",
        ));
    }
    let t0 = i64::from_le_bytes([
        block_bytes[4],
        block_bytes[5],
        block_bytes[6],
        block_bytes[7],
        block_bytes[8],
        block_bytes[9],
        block_bytes[10],
        block_bytes[11],
    ]);
    let dt0 = i64::from_le_bytes([
        block_bytes[12],
        block_bytes[13],
        block_bytes[14],
        block_bytes[15],
        block_bytes[16],
        block_bytes[17],
        block_bytes[18],
        block_bytes[19],
    ]);
    let ts_bit_len = u32::from_le_bytes([
        block_bytes[20],
        block_bytes[21],
        block_bytes[22],
        block_bytes[23],
    ]);
    let ts_byte_len =
        usize::try_from((ts_bit_len as u64).div_ceil(8)).map_err(|_| SeriesError::Overflow)?;
    let ts_end = MIN_BLOCK_PAYLOAD_HEADER
        .checked_add(ts_byte_len)
        .ok_or(SeriesError::Overflow)?;
    if ts_end > block_bytes.len() {
        return Err(SeriesError::UnexpectedEof);
    }

    dst[0] = t0;
    if n >= 2 {
        dst[1] = t0.wrapping_add(dt0);
    }
    if n > 2 {
        let bits = &block_bytes[MIN_BLOCK_PAYLOAD_HEADER..ts_end];
        if ts_bit_len as usize == n - 2 && bits.iter().all(|&b| b == 0) {
            #[cfg(feature = "simd")]
            crate::simd::fill_arithmetic_i64(&mut dst[1..], t0, dt0);
            #[cfg(not(feature = "simd"))]
            for (i, t) in dst.iter_mut().enumerate().skip(1) {
                *t = t0.wrapping_add(dt0.wrapping_mul(i as i64));
            }
            return Ok((sample_count, ts_end));
        }
        let mut reader = SliceBitReader::with_bit_len(bits, ts_bit_len as u64)?;
        decode_dod_slice_fast(&mut reader, dst[1], dt0, &mut dst[2..n])?;
        if reader.bits_remaining() != 0 {
            return Err(SeriesError::CorruptedStream(
                "trailing bits in timestamp payload",
            ));
        }
    } else if ts_bit_len != 0 {
        return Err(SeriesError::CorruptedStream(
            "non-zero timestamp bits for <=2 sample block",
        ));
    }

    Ok((sample_count, ts_end))
}

/// Zero-copy fast timestamp decoder appending directly into `out_ts` via direct slice fill.
fn decode_block_timestamps_into(
    block_bytes: &[u8],
    out_ts: &mut Vec<i64>,
) -> Result<(u32, usize), SeriesError> {
    let n = peek_block_sample_count(block_bytes)?;
    let base = out_ts.len();
    out_ts.resize(base + n, 0);
    let res = decode_block_timestamps_into_slice(block_bytes, &mut out_ts[base..base + n]);
    if res.is_err() {
        out_ts.truncate(base);
    }
    res
}

#[derive(Clone, Copy, Default)]
struct ParsedChF64 {
    codec_id: u8,
    first_bits: u64,
    bit_len: u32,
    start: usize,
    end: usize,
}

#[inline]
fn parse_f64_channel_descs_into(
    block_bytes: &[u8],
    mut pos: usize,
    ch_count: usize,
    has_adaptive_xor: bool,
    allow_bounded: bool,
    out: &mut [ParsedChF64],
) -> Result<(), SeriesError> {
    let hdr_need = 12 + usize::from(has_adaptive_xor);
    let max_codec = if allow_bounded {
        CODEC_UNIFORM_BOUNDED
    } else {
        CODEC_BINARY_XOR
    };
    for slot in out.iter_mut().take(ch_count) {
        if block_bytes.len().saturating_sub(pos) < hdr_need {
            return Err(SeriesError::UnexpectedEof);
        }
        let codec_id = if has_adaptive_xor {
            let id = block_bytes[pos];
            pos += 1;
            if id > max_codec {
                return Err(SeriesError::CorruptedStream("unknown F64 channel codec_id"));
            }
            id
        } else {
            CODEC_DEXOR
        };
        let first_bits = u64::from_le_bytes([
            block_bytes[pos],
            block_bytes[pos + 1],
            block_bytes[pos + 2],
            block_bytes[pos + 3],
            block_bytes[pos + 4],
            block_bytes[pos + 5],
            block_bytes[pos + 6],
            block_bytes[pos + 7],
        ]);
        pos += 8;
        let bit_len = u32::from_le_bytes([
            block_bytes[pos],
            block_bytes[pos + 1],
            block_bytes[pos + 2],
            block_bytes[pos + 3],
        ]);
        pos += 4;
        let byte_len =
            usize::try_from((bit_len as u64).div_ceil(8)).map_err(|_| SeriesError::Overflow)?;
        let end = pos.checked_add(byte_len).ok_or(SeriesError::Overflow)?;
        if end > block_bytes.len() {
            return Err(SeriesError::UnexpectedEof);
        }
        *slot = ParsedChF64 {
            codec_id,
            first_bits,
            bit_len,
            start: pos,
            end,
        };
        pos = end;
    }
    if pos != block_bytes.len() {
        return Err(SeriesError::CorruptedStream(
            "trailing bytes in block payload",
        ));
    }
    Ok(())
}

/// Decodes parsed `f64` channel descriptors into exact-length slices (`dsts[c].len() == n`),
/// dispatching each channel to whole-block AVX2+FMA DeXOR or Gorilla Binary-XOR.
fn decode_f64_channels_from_descs(
    block_bytes: &[u8],
    n: usize,
    descs: &[ParsedChF64],
    dsts: &mut [&mut [f64]],
) -> Result<(), SeriesError> {
    if n == 1 {
        for (d, ch_dst) in descs.iter().zip(dsts.iter_mut()) {
            if d.bit_len != 0 {
                return Err(SeriesError::CorruptedStream(
                    "non-zero channel bits for single-sample block",
                ));
            }
            ch_dst[0] = f64::from_bits(d.first_bits);
        }
        return Ok(());
    }

    for (d, ch_dst) in descs.iter().zip(dsts.iter_mut()) {
        match d.codec_id {
            CODEC_DEXOR => {
                let mut reader =
                    SliceBitReader::with_bit_len(&block_bytes[d.start..d.end], d.bit_len as u64)?;
                DeXorValueStateF64::decode_block_into_slice(d.first_bits, &mut reader, ch_dst)?;
                if reader.bits_remaining() != 0 {
                    return Err(SeriesError::CorruptedStream(
                        "trailing bits in F64 channel payload",
                    ));
                }
            }
            CODEC_BINARY_XOR => {
                let mut reader =
                    SliceBitReader::with_bit_len(&block_bytes[d.start..d.end], d.bit_len as u64)?;
                decode_binary_xor_f64_into_slice(d.first_bits, &mut reader, ch_dst)?;
                if reader.bits_remaining() != 0 {
                    return Err(SeriesError::CorruptedStream(
                        "trailing bits in F64 channel payload",
                    ));
                }
            }
            CODEC_ALERT_BOUNDED | CODEC_UNIFORM_BOUNDED => {
                if (d.bit_len & 7) != 0 {
                    return Err(SeriesError::CorruptedStream(
                        "bounded channel bit_len must be byte-aligned",
                    ));
                }
                decode_bounded_f64_into_slice(d.first_bits, &block_bytes[d.start..d.end], ch_dst)?;
            }
            _ => {
                return Err(SeriesError::CorruptedStream("unknown F64 channel codec_id"));
            }
        }
    }
    Ok(())
}

/// Decodes one `f64` block directly into exact-length output slices (used by both serial and
/// parallel archive decoders).
#[allow(clippy::too_many_arguments)]
fn decode_block_f64_into_slices(
    block_bytes: &[u8],
    channel_count: u32,
    has_adaptive_xor: bool,
    allow_bounded: bool,
    out_ts: &mut [i64],
    out_channels: &mut [&mut [f64]],
    off: usize,
    expected_n: usize,
) -> Result<u32, SeriesError> {
    let ch_count = channel_count as usize;
    if out_channels.len() != ch_count {
        return Err(SeriesError::InvalidChannelCount);
    }
    let (sample_count, pos) =
        decode_block_timestamps_into_slice(block_bytes, &mut out_ts[off..off + expected_n])?;
    let n = sample_count as usize;
    if n != expected_n {
        return Err(SeriesError::CorruptedStream(
            "decoded sample count mismatch",
        ));
    }

    let mut stack_descs = [ParsedChF64::default(); 16];
    let mut heap_descs = Vec::new();
    let descs: &mut [ParsedChF64] = if ch_count <= stack_descs.len() {
        &mut stack_descs[..ch_count]
    } else {
        heap_descs.resize(ch_count, ParsedChF64::default());
        &mut heap_descs
    };
    parse_f64_channel_descs_into(
        block_bytes,
        pos,
        ch_count,
        has_adaptive_xor,
        allow_bounded,
        descs,
    )?;

    if ch_count <= 16 {
        let mut sub_slices: [&mut [f64]; 16] = Default::default();
        for (dst_slot, ch_buf) in sub_slices.iter_mut().zip(out_channels.iter_mut()) {
            *dst_slot = &mut ch_buf[off..off + expected_n];
        }
        decode_f64_channels_from_descs(block_bytes, n, descs, &mut sub_slices[..ch_count])?;
    } else {
        let mut sub_slices: Vec<&mut [f64]> = out_channels
            .iter_mut()
            .map(|ch_buf| &mut ch_buf[off..off + expected_n])
            .collect();
        decode_f64_channels_from_descs(block_bytes, n, descs, &mut sub_slices)?;
    }

    Ok(sample_count)
}

/// Zero-copy `f64` block decoder appending directly into caller's `out_ts` and `out_channels`.
fn decode_block_f64_into(
    block_bytes: &[u8],
    channel_count: u32,
    has_adaptive_xor: bool,
    allow_bounded: bool,
    out_ts: &mut Vec<i64>,
    out_channels: &mut [Vec<f64>],
) -> Result<u32, SeriesError> {
    let ch_count = channel_count as usize;
    if out_channels.len() != ch_count {
        return Err(SeriesError::InvalidChannelCount);
    }
    let (sample_count, pos) = decode_block_timestamps_into(block_bytes, out_ts)?;
    let n = sample_count as usize;

    let mut stack_descs = [ParsedChF64::default(); 16];
    let mut heap_descs = Vec::new();
    let descs: &mut [ParsedChF64] = if ch_count <= stack_descs.len() {
        &mut stack_descs[..ch_count]
    } else {
        heap_descs.resize(ch_count, ParsedChF64::default());
        &mut heap_descs
    };
    parse_f64_channel_descs_into(
        block_bytes,
        pos,
        ch_count,
        has_adaptive_xor,
        allow_bounded,
        descs,
    )?;

    let mut bases = [0usize; 16];
    let mut heap_bases = Vec::new();
    if ch_count <= 16 {
        for (c, ch_out) in out_channels.iter_mut().enumerate() {
            bases[c] = ch_out.len();
            ch_out.resize(bases[c] + n, 0.0);
        }
        let res = {
            let mut sub_slices: [&mut [f64]; 16] = Default::default();
            for ((dst_slot, ch_out), &base) in sub_slices
                .iter_mut()
                .zip(out_channels.iter_mut())
                .zip(bases.iter())
            {
                *dst_slot = &mut ch_out[base..base + n];
            }
            decode_f64_channels_from_descs(block_bytes, n, descs, &mut sub_slices[..ch_count])
        };
        if let Err(e) = res {
            for (ch_out, &base) in out_channels.iter_mut().zip(bases.iter()) {
                ch_out.truncate(base);
            }
            return Err(e);
        }
    } else {
        heap_bases.reserve(ch_count);
        for ch_out in out_channels.iter_mut() {
            let base = ch_out.len();
            heap_bases.push(base);
            ch_out.resize(base + n, 0.0);
        }
        let res = {
            let mut sub_slices: Vec<&mut [f64]> = out_channels
                .iter_mut()
                .zip(heap_bases.iter())
                .map(|(ch_out, &base)| &mut ch_out[base..base + n])
                .collect();
            decode_f64_channels_from_descs(block_bytes, n, descs, &mut sub_slices)
        };
        if let Err(e) = res {
            for (ch_out, &base) in out_channels.iter_mut().zip(heap_bases.iter()) {
                ch_out.truncate(base);
            }
            return Err(e);
        }
    }

    Ok(sample_count)
}

/// Zero-copy `f32` block decoder appending directly into caller's `out_ts` and `out_channels`.
fn decode_block_f32_into(
    block_bytes: &[u8],
    channel_count: u32,
    has_adaptive_xor: bool,
    out_ts: &mut Vec<i64>,
    out_channels: &mut [Vec<f32>],
) -> Result<u32, SeriesError> {
    let ch_count = channel_count as usize;
    if out_channels.len() != ch_count {
        return Err(SeriesError::InvalidChannelCount);
    }
    let (sample_count, mut pos) = decode_block_timestamps_into(block_bytes, out_ts)?;
    let n = sample_count as usize;
    let hdr_need = 8 + usize::from(has_adaptive_xor);

    for ch_out in out_channels.iter_mut() {
        if block_bytes.len().saturating_sub(pos) < hdr_need {
            return Err(SeriesError::UnexpectedEof);
        }
        if has_adaptive_xor {
            let codec_id = block_bytes[pos];
            pos += 1;
            if codec_id != CODEC_DEXOR {
                return Err(SeriesError::CorruptedStream(
                    "unsupported F32 channel codec_id",
                ));
            }
        }
        let first_bits = u32::from_le_bytes([
            block_bytes[pos],
            block_bytes[pos + 1],
            block_bytes[pos + 2],
            block_bytes[pos + 3],
        ]);
        pos += 4;
        let bit_len = u32::from_le_bytes([
            block_bytes[pos],
            block_bytes[pos + 1],
            block_bytes[pos + 2],
            block_bytes[pos + 3],
        ]);
        pos += 4;
        let byte_len =
            usize::try_from((bit_len as u64).div_ceil(8)).map_err(|_| SeriesError::Overflow)?;
        let end = pos.checked_add(byte_len).ok_or(SeriesError::Overflow)?;
        if end > block_bytes.len() {
            return Err(SeriesError::UnexpectedEof);
        }

        let base = ch_out.len();
        ch_out.resize(base + n, 0.0);
        if n > 1 {
            let mut reader = SliceBitReader::with_bit_len(&block_bytes[pos..end], bit_len as u64)?;
            let res = DeXorValueStateF32::decode_block_into_slice(
                first_bits,
                &mut reader,
                &mut ch_out[base..base + n],
            );
            if let Err(e) = res {
                ch_out.truncate(base);
                return Err(e);
            }
            if reader.bits_remaining() != 0 {
                ch_out.truncate(base);
                return Err(SeriesError::CorruptedStream(
                    "trailing bits in F32 channel payload",
                ));
            }
        } else {
            if bit_len != 0 {
                ch_out.truncate(base);
                return Err(SeriesError::CorruptedStream(
                    "non-zero channel bits for single-sample block",
                ));
            }
            ch_out[base] = f32::from_bits(first_bits);
        }
        pos = end;
    }

    if pos != block_bytes.len() {
        return Err(SeriesError::CorruptedStream(
            "trailing bytes in block payload",
        ));
    }
    Ok(sample_count)
}

/// Zero-copy single-channel block decoder appending directly into `out_ts` and `out_vals`.
#[allow(clippy::too_many_arguments)]
fn decode_block_channel_as_f64_into(
    block_bytes: &[u8],
    value_type: ValueType,
    channel_count: u32,
    has_adaptive_xor: bool,
    allow_bounded: bool,
    channel: usize,
    out_ts: &mut Vec<i64>,
    out_vals: &mut Vec<f64>,
) -> Result<u32, SeriesError> {
    if channel >= channel_count as usize {
        return Err(SeriesError::InvalidChannelCount);
    }
    let (sample_count, mut pos) = decode_block_timestamps_into(block_bytes, out_ts)?;
    let n = sample_count as usize;
    let first_width = value_type.byte_width();
    let hdr_bytes = usize::from(has_adaptive_xor) + first_width + 4;

    for ch_idx in 0..(channel_count as usize) {
        if block_bytes.len().saturating_sub(pos) < hdr_bytes {
            return Err(SeriesError::UnexpectedEof);
        }
        let codec_id = if has_adaptive_xor {
            let id = block_bytes[pos];
            pos += 1;
            id
        } else {
            CODEC_DEXOR
        };
        let first_pos = pos;
        pos += first_width;
        let bit_len = u32::from_le_bytes([
            block_bytes[pos],
            block_bytes[pos + 1],
            block_bytes[pos + 2],
            block_bytes[pos + 3],
        ]);
        pos += 4;
        let byte_len =
            usize::try_from((bit_len as u64).div_ceil(8)).map_err(|_| SeriesError::Overflow)?;
        let end = pos.checked_add(byte_len).ok_or(SeriesError::Overflow)?;
        if end > block_bytes.len() {
            return Err(SeriesError::UnexpectedEof);
        }

        if ch_idx == channel {
            match value_type {
                ValueType::F64 => {
                    let first_bits = u64::from_le_bytes([
                        block_bytes[first_pos],
                        block_bytes[first_pos + 1],
                        block_bytes[first_pos + 2],
                        block_bytes[first_pos + 3],
                        block_bytes[first_pos + 4],
                        block_bytes[first_pos + 5],
                        block_bytes[first_pos + 6],
                        block_bytes[first_pos + 7],
                    ]);
                    let base = out_vals.len();
                    out_vals.resize(base + n, 0.0);
                    if n > 1 {
                        let res = match codec_id {
                            CODEC_DEXOR => {
                                SliceBitReader::with_bit_len(&block_bytes[pos..end], bit_len as u64)
                                    .and_then(|mut reader| {
                                        DeXorValueStateF64::decode_block_into_slice(
                                            first_bits,
                                            &mut reader,
                                            &mut out_vals[base..base + n],
                                        )?;
                                        if reader.bits_remaining() != 0 {
                                            return Err(SeriesError::CorruptedStream(
                                                "trailing bits in F64 channel payload",
                                            ));
                                        }
                                        Ok(())
                                    })
                            }
                            CODEC_BINARY_XOR => {
                                SliceBitReader::with_bit_len(&block_bytes[pos..end], bit_len as u64)
                                    .and_then(|mut reader| {
                                        decode_binary_xor_f64_into_slice(
                                            first_bits,
                                            &mut reader,
                                            &mut out_vals[base..base + n],
                                        )?;
                                        if reader.bits_remaining() != 0 {
                                            return Err(SeriesError::CorruptedStream(
                                                "trailing bits in F64 channel payload",
                                            ));
                                        }
                                        Ok(())
                                    })
                            }
                            CODEC_ALERT_BOUNDED | CODEC_UNIFORM_BOUNDED if allow_bounded => {
                                if (bit_len & 7) != 0 {
                                    Err(SeriesError::CorruptedStream(
                                        "bounded channel bit_len must be byte-aligned",
                                    ))
                                } else {
                                    decode_bounded_f64_into_slice(
                                        first_bits,
                                        &block_bytes[pos..end],
                                        &mut out_vals[base..base + n],
                                    )
                                }
                            }
                            _ => Err(SeriesError::CorruptedStream("unknown F64 channel codec_id")),
                        };
                        if let Err(e) = res {
                            out_vals.truncate(base);
                            return Err(e);
                        }
                    } else {
                        let max_codec = if allow_bounded {
                            CODEC_UNIFORM_BOUNDED
                        } else {
                            CODEC_BINARY_XOR
                        };
                        if codec_id > max_codec {
                            out_vals.truncate(base);
                            return Err(SeriesError::CorruptedStream(
                                "unknown F64 channel codec_id",
                            ));
                        }
                        if bit_len != 0 {
                            out_vals.truncate(base);
                            return Err(SeriesError::CorruptedStream(
                                "non-zero channel bits for single-sample block",
                            ));
                        }
                        out_vals[base] = f64::from_bits(first_bits);
                    }
                }
                ValueType::F32 => {
                    if codec_id != CODEC_DEXOR {
                        return Err(SeriesError::CorruptedStream(
                            "unsupported F32 channel codec_id",
                        ));
                    }
                    let first_bits = u32::from_le_bytes([
                        block_bytes[first_pos],
                        block_bytes[first_pos + 1],
                        block_bytes[first_pos + 2],
                        block_bytes[first_pos + 3],
                    ]);
                    if n > 1 {
                        let mut tmp = vec![0.0f32; n];
                        let mut reader =
                            SliceBitReader::with_bit_len(&block_bytes[pos..end], bit_len as u64)?;
                        DeXorValueStateF32::decode_block_into_slice(
                            first_bits,
                            &mut reader,
                            &mut tmp,
                        )?;
                        if reader.bits_remaining() != 0 {
                            return Err(SeriesError::CorruptedStream(
                                "trailing bits in F32 channel payload",
                            ));
                        }
                        out_vals.reserve(n);
                        out_vals.extend(tmp.into_iter().map(f64::from));
                    } else {
                        if bit_len != 0 {
                            return Err(SeriesError::CorruptedStream(
                                "non-zero channel bits for single-sample block",
                            ));
                        }
                        out_vals.push(f32::from_bits(first_bits) as f64);
                    }
                }
            }
        }
        pos = end;
    }

    if pos != block_bytes.len() {
        return Err(SeriesError::CorruptedStream(
            "trailing bytes in block payload",
        ));
    }
    Ok(sample_count)
}

/// Read-only view over a seekable `SSP1` archive slice using a flat zero-per-block-alloc
/// Block Directory (`Vec<BlockMeta>`).
#[derive(Debug, Clone)]
pub struct SspArchive<'a> {
    data: &'a [u8],
    header: SspHeader,
    blocks: Vec<BlockMeta>,
    entry_len: usize,
    monotonic: bool,
    alert_manifest: Option<AlertManifest>,
}

impl<'a> SspArchive<'a> {
    /// Opens and validates the 40-byte `SSP1` header and Block Directory footer.
    ///
    /// Uses a single flat `Vec<BlockMeta>` allocation (zero per-block heap allocations),
    /// validating header CRC-32C, exact index size, monotonic non-overlapping block offsets,
    /// minimum block payload bounds, and total sample count consistency.
    pub fn open(data: &'a [u8]) -> Result<Self, SeriesError> {
        let header = SspHeader::decode(data)?;
        if (header.flags & FLAG_HAS_FOOTER_INDEX) == 0 {
            return Err(SeriesError::CorruptedStream("missing footer index flag"));
        }
        let file_len = data.len() as u64;
        if header.index_offset < (SSP1_HEADER_LEN as u64) || header.index_offset > file_len {
            return Err(SeriesError::CorruptedStream("index_offset out of bounds"));
        }
        let has_bounded_alert = (header.flags & FLAG_BOUNDED_ALERT) != 0;
        let has_adaptive_xor = (header.flags & FLAG_ADAPTIVE_XOR) != 0;
        if has_bounded_alert {
            if !has_adaptive_xor {
                return Err(SeriesError::CorruptedStream(
                    "FLAG_BOUNDED_ALERT requires FLAG_ADAPTIVE_XOR",
                ));
            }
            if header.value_type != ValueType::F64 {
                return Err(SeriesError::CorruptedStream(
                    "FLAG_BOUNDED_ALERT requires ValueType::F64",
                ));
            }
        }
        let index_end = header
            .index_offset
            .checked_add(header.index_byte_len as u64)
            .ok_or(SeriesError::Overflow)?;
        if has_bounded_alert {
            if index_end > file_len {
                return Err(SeriesError::CorruptedStream(
                    "index_offset + index_byte_len exceeds archive length",
                ));
            }
        } else if index_end != file_len {
            return Err(SeriesError::CorruptedStream(
                "index_offset + index_byte_len != archive length",
            ));
        }

        let entry_len_u64 =
            SspHeader::directory_entry_len(header.channel_count).ok_or(SeriesError::Overflow)?;
        let expected_index_len = entry_len_u64
            .checked_mul(header.block_count as u64)
            .ok_or(SeriesError::Overflow)?;
        if expected_index_len != header.index_byte_len as u64 {
            return Err(SeriesError::CorruptedStream(
                "index_byte_len does not match block_count * entry_size",
            ));
        }
        let entry_len = usize::try_from(entry_len_u64).map_err(|_| SeriesError::Overflow)?;

        let per_ch_min = (header.value_type.byte_width() as u64) + 4 + u64::from(has_adaptive_xor);
        let min_block_bytes = (MIN_BLOCK_PAYLOAD_HEADER as u64)
            .checked_add(
                (header.channel_count as u64)
                    .checked_mul(per_ch_min)
                    .ok_or(SeriesError::Overflow)?,
            )
            .ok_or(SeriesError::Overflow)?;

        let index_start =
            usize::try_from(header.index_offset).map_err(|_| SeriesError::Overflow)?;
        let index_end_usize = usize::try_from(index_end).map_err(|_| SeriesError::Overflow)?;
        let dir_slice = &data[index_start..index_end_usize];
        let mut blocks = Vec::with_capacity(header.block_count as usize);
        let mut expected_min_offset = SSP1_HEADER_LEN as u64;
        let mut sample_sum = 0u64;
        let mut monotonic = true;
        let mut prev_t_last: Option<i64> = None;

        for b in 0..(header.block_count as usize) {
            let off = b * entry_len;
            let entry = BlockMeta::decode_from_entry(&dir_slice[off..off + entry_len])?;

            if entry.sample_count == 0 || entry.sample_count > MAX_BLOCK_SAMPLES {
                return Err(SeriesError::CorruptedStream("invalid block sample_count"));
            }
            if entry.t_first_ms > entry.t_last_ms {
                return Err(SeriesError::CorruptedStream("block t_first_ms > t_last_ms"));
            }
            if (entry.byte_len as u64) < min_block_bytes {
                return Err(SeriesError::CorruptedStream("block byte_len too small"));
            }
            // Enforce tight per-block wire bound: samples 2..n need >= 1 timestamp bit each;
            // lossless value channels also consume >= 1 bit per sample.
            let n_u64 = entry.sample_count as u64;
            let rem_bytes = (entry.byte_len as u64) - min_block_bytes;
            let min_ts_bytes = n_u64.saturating_sub(2).div_ceil(8);
            let min_ch_bytes = if has_bounded_alert {
                if n_u64 >= 2 {
                    (header.channel_count as u64)
                        .checked_mul(21u64.min((n_u64 - 1).div_ceil(8)))
                        .ok_or(SeriesError::Overflow)?
                } else {
                    0u64
                }
            } else {
                (header.channel_count as u64)
                    .checked_mul((n_u64 - 1).div_ceil(8))
                    .ok_or(SeriesError::Overflow)?
            };
            let min_rem_bytes = min_ts_bytes
                .checked_add(min_ch_bytes)
                .ok_or(SeriesError::Overflow)?;
            if rem_bytes < min_rem_bytes {
                return Err(SeriesError::CorruptedStream(
                    "block byte_len too small for sample_count and channel_count",
                ));
            }
            if entry.byte_offset < expected_min_offset {
                return Err(SeriesError::CorruptedStream(
                    "non-monotonic or overlapping block offset",
                ));
            }
            let block_end = entry
                .byte_offset
                .checked_add(entry.byte_len as u64)
                .ok_or(SeriesError::Overflow)?;
            if block_end > header.index_offset {
                return Err(SeriesError::CorruptedStream(
                    "block payload extends past index_offset",
                ));
            }
            expected_min_offset = block_end;

            sample_sum = sample_sum
                .checked_add(entry.sample_count as u64)
                .ok_or(SeriesError::Overflow)?;

            if let Some(prev_last) = prev_t_last {
                if entry.t_first_ms < prev_last {
                    monotonic = false;
                }
            }
            prev_t_last = Some(entry.t_last_ms);
            blocks.push(entry);
        }

        if sample_sum != header.total_samples {
            return Err(SeriesError::CorruptedStream(
                "block sample_count sum != header total_samples",
            ));
        }

        let alert_manifest = if has_bounded_alert {
            Some(AlertManifest::decode(
                &data[index_end_usize..],
                header.channel_count,
            )?)
        } else {
            None
        };

        Ok(Self {
            data,
            header,
            blocks,
            entry_len,
            monotonic,
            alert_manifest,
        })
    }

    /// Returns the raw underlying `SSP1` archive bytes.
    #[inline]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Returns the validated 40-byte archive header.
    #[inline]
    pub const fn header(&self) -> &SspHeader {
        &self.header
    }

    /// Returns `true` if the archive encodes per-channel `codec_id` bytes (`FLAG_ADAPTIVE_XOR`).
    #[inline]
    pub const fn has_adaptive_xor(&self) -> bool {
        (self.header.flags & FLAG_ADAPTIVE_XOR) != 0
    }

    /// Returns `true` if the archive uses `FLAG_BOUNDED_ALERT` with a trailing `ALRT` v1 manifest.
    #[inline]
    pub const fn has_bounded_alert(&self) -> bool {
        (self.header.flags & FLAG_BOUNDED_ALERT) != 0
    }

    /// Returns the parsed trailing `ALRT` v1 manifest when `FLAG_BOUNDED_ALERT` is set.
    #[inline]
    pub const fn alert_manifest(&self) -> Option<&AlertManifest> {
        self.alert_manifest.as_ref()
    }

    /// Extracts zero-copy per-`(block, channel)` DeXOR / Binary-XOR bitstream descriptors pointing
    /// directly into [`Self::raw_bytes`] for GPU compute dispatch or custom parallel decoders.
    pub fn channel_bitstream_slices(&self) -> Result<Vec<BlockChannelSlice>, SeriesError> {
        let ch_count = self.header.channel_count as usize;
        let first_width = self.header.value_type.byte_width();
        let has_adaptive_xor = self.has_adaptive_xor();
        let total_descs = self
            .blocks
            .len()
            .checked_mul(ch_count)
            .ok_or(SeriesError::Overflow)?;
        let mut out = Vec::with_capacity(total_descs);
        let mut sample_offset = 0u64;

        for (b_idx, entry) in self.blocks.iter().enumerate() {
            let block_start =
                usize::try_from(entry.byte_offset).map_err(|_| SeriesError::Overflow)?;
            let block_len = usize::try_from(entry.byte_len).map_err(|_| SeriesError::Overflow)?;
            let block_end = block_start
                .checked_add(block_len)
                .ok_or(SeriesError::Overflow)?;
            if block_end > self.data.len() || block_len < MIN_BLOCK_PAYLOAD_HEADER {
                return Err(SeriesError::UnexpectedEof);
            }
            let block = &self.data[block_start..block_end];
            let sample_count = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            if sample_count != entry.sample_count {
                return Err(SeriesError::CorruptedStream("block sample_count mismatch"));
            }
            let ts_bit_len = u32::from_le_bytes([block[20], block[21], block[22], block[23]]);
            let ts_byte_len = usize::try_from((ts_bit_len as u64).div_ceil(8))
                .map_err(|_| SeriesError::Overflow)?;
            let mut pos = MIN_BLOCK_PAYLOAD_HEADER
                .checked_add(ts_byte_len)
                .ok_or(SeriesError::Overflow)?;
            if pos > block.len() {
                return Err(SeriesError::UnexpectedEof);
            }

            let out_sample_offset =
                u32::try_from(sample_offset).map_err(|_| SeriesError::Overflow)?;
            let block_index = u32::try_from(b_idx).map_err(|_| SeriesError::Overflow)?;

            for ch_idx in 0..ch_count {
                let codec_id = if has_adaptive_xor {
                    if pos >= block.len() {
                        return Err(SeriesError::UnexpectedEof);
                    }
                    let id = block[pos];
                    pos += 1;
                    match self.header.value_type {
                        ValueType::F64 if id <= CODEC_BINARY_XOR => id,
                        ValueType::F32 if id == CODEC_DEXOR => id,
                        _ => {
                            return Err(SeriesError::CorruptedStream(
                                "unsupported channel codec_id",
                            ));
                        }
                    }
                } else {
                    CODEC_DEXOR
                };
                let hdr_end = pos
                    .checked_add(first_width)
                    .and_then(|p| p.checked_add(4))
                    .ok_or(SeriesError::Overflow)?;
                if hdr_end > block.len() {
                    return Err(SeriesError::UnexpectedEof);
                }
                let first_value_bits = match self.header.value_type {
                    ValueType::F64 => u64::from_le_bytes([
                        block[pos],
                        block[pos + 1],
                        block[pos + 2],
                        block[pos + 3],
                        block[pos + 4],
                        block[pos + 5],
                        block[pos + 6],
                        block[pos + 7],
                    ]),
                    ValueType::F32 => u32::from_le_bytes([
                        block[pos],
                        block[pos + 1],
                        block[pos + 2],
                        block[pos + 3],
                    ]) as u64,
                };
                let bit_len_pos = pos + first_width;
                let bit_len = u32::from_le_bytes([
                    block[bit_len_pos],
                    block[bit_len_pos + 1],
                    block[bit_len_pos + 2],
                    block[bit_len_pos + 3],
                ]);
                let ch_byte_len = usize::try_from((bit_len as u64).div_ceil(8))
                    .map_err(|_| SeriesError::Overflow)?;
                let ch_end = hdr_end
                    .checked_add(ch_byte_len)
                    .ok_or(SeriesError::Overflow)?;
                if ch_end > block.len() {
                    return Err(SeriesError::UnexpectedEof);
                }
                let abs_byte_off = block_start
                    .checked_add(hdr_end)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or(SeriesError::Overflow)?;
                out.push(BlockChannelSlice {
                    block_index,
                    channel_index: ch_idx as u32,
                    payload_byte_offset: abs_byte_off,
                    bit_len,
                    first_value_bits,
                    out_sample_offset,
                    sample_count,
                    value_type: self.header.value_type,
                    codec_id,
                });
                pos = ch_end;
            }
            if pos != block.len() {
                return Err(SeriesError::CorruptedStream(
                    "trailing bytes in block payload",
                ));
            }
            sample_offset = sample_offset
                .checked_add(sample_count as u64)
                .ok_or(SeriesError::Overflow)?;
        }

        Ok(out)
    }

    /// Extracts zero-copy per-block Delta-of-Delta timestamp bitstream descriptors pointing
    /// directly into [`Self::raw_bytes`] for GPU compute dispatch.
    pub fn timestamp_bitstream_slices(&self) -> Result<Vec<BlockTsSlice>, SeriesError> {
        let mut out = Vec::with_capacity(self.blocks.len());
        let mut sample_offset = 0u64;

        for (b_idx, entry) in self.blocks.iter().enumerate() {
            let block_start =
                usize::try_from(entry.byte_offset).map_err(|_| SeriesError::Overflow)?;
            let block_len = usize::try_from(entry.byte_len).map_err(|_| SeriesError::Overflow)?;
            let block_end = block_start
                .checked_add(block_len)
                .ok_or(SeriesError::Overflow)?;
            if block_end > self.data.len() || block_len < MIN_BLOCK_PAYLOAD_HEADER {
                return Err(SeriesError::UnexpectedEof);
            }
            let block = &self.data[block_start..block_end];
            let sample_count = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            if sample_count != entry.sample_count {
                return Err(SeriesError::CorruptedStream("block sample_count mismatch"));
            }
            let t0_ms = i64::from_le_bytes([
                block[4], block[5], block[6], block[7], block[8], block[9], block[10], block[11],
            ]);
            let dt0_ms = i64::from_le_bytes([
                block[12], block[13], block[14], block[15], block[16], block[17], block[18],
                block[19],
            ]);
            let ts_bit_len = u32::from_le_bytes([block[20], block[21], block[22], block[23]]);
            let ts_byte_len = usize::try_from((ts_bit_len as u64).div_ceil(8))
                .map_err(|_| SeriesError::Overflow)?;
            let ts_end = MIN_BLOCK_PAYLOAD_HEADER
                .checked_add(ts_byte_len)
                .ok_or(SeriesError::Overflow)?;
            if ts_end > block.len() {
                return Err(SeriesError::UnexpectedEof);
            }

            let abs_byte_off = block_start
                .checked_add(MIN_BLOCK_PAYLOAD_HEADER)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or(SeriesError::Overflow)?;
            let out_sample_offset =
                u32::try_from(sample_offset).map_err(|_| SeriesError::Overflow)?;
            let block_index = u32::try_from(b_idx).map_err(|_| SeriesError::Overflow)?;

            out.push(BlockTsSlice {
                block_index,
                payload_byte_offset: abs_byte_off,
                ts_bit_len,
                t0_ms,
                dt0_ms,
                out_sample_offset,
                sample_count,
            });
            sample_offset = sample_offset
                .checked_add(sample_count as u64)
                .ok_or(SeriesError::Overflow)?;
        }

        Ok(out)
    }

    /// Returns the flat zero-overhead per-block directory metadata slice.
    #[inline]
    pub fn block_metas(&self) -> &[BlockMeta] {
        &self.blocks
    }

    /// Reads `(v_min, v_max)` for `(block_idx, channel)` directly from the archive footer slice
    /// without allocating.
    #[inline]
    pub fn block_channel_minmax(&self, block_idx: usize, channel: usize) -> Option<(f64, f64)> {
        if block_idx >= self.blocks.len() || channel >= self.header.channel_count as usize {
            return None;
        }
        let base =
            (self.header.index_offset as usize) + block_idx * self.entry_len + 32 + channel * 16;
        let s = &self.data[base..base + 16];
        let vmin = f64::from_bits(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]));
        let vmax = f64::from_bits(u64::from_le_bytes([
            s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15],
        ]));
        Some((vmin, vmax))
    }

    /// Materializes full [`BlockIndexEntry`] records (including per-channel `(v_min, v_max)`).
    ///
    /// Prefer [`Self::block_metas`] + [`Self::block_channel_minmax`] on allocation-sensitive paths.
    pub fn blocks(&self) -> Vec<BlockIndexEntry> {
        let ch_count = self.header.channel_count as usize;
        let mut out = Vec::with_capacity(self.blocks.len());
        for (idx, meta) in self.blocks.iter().enumerate() {
            let mut channel_minmax = Vec::with_capacity(ch_count);
            for c in 0..ch_count {
                channel_minmax.push(
                    self.block_channel_minmax(idx, c)
                        .unwrap_or((f64::NAN, f64::NAN)),
                );
            }
            out.push(BlockIndexEntry {
                t_first_ms: meta.t_first_ms,
                t_last_ms: meta.t_last_ms,
                byte_offset: meta.byte_offset,
                byte_len: meta.byte_len,
                sample_count: meta.sample_count,
                channel_minmax,
                block_crc32: meta.block_crc32,
            });
        }
        out
    }

    /// Returns `true` if block time ranges are monotonically non-decreasing (enabling `O(log B)` seeking).
    #[inline]
    pub const fn is_monotonic(&self) -> bool {
        self.monotonic
    }

    /// Verifies CRC-32C and full decodability of every block in the archive.
    pub fn verify(&self) -> Result<(), SeriesError> {
        let ch_count = self.header.channel_count as usize;
        let has_adaptive_xor = self.has_adaptive_xor();
        let mut ts_scratch = Vec::new();
        match self.header.value_type {
            ValueType::F64 => {
                let mut ch_scratch: Vec<Vec<f64>> = (0..ch_count).map(|_| Vec::new()).collect();
                for (idx, entry) in self.blocks.iter().enumerate() {
                    let block_bytes = self.verified_block_slice(idx)?;
                    ts_scratch.clear();
                    for c in &mut ch_scratch {
                        c.clear();
                    }
                    let count = decode_block_f64_into(
                        block_bytes,
                        self.header.channel_count,
                        has_adaptive_xor,
                        self.has_bounded_alert(),
                        &mut ts_scratch,
                        &mut ch_scratch,
                    )?;
                    if count != entry.sample_count {
                        return Err(SeriesError::CorruptedStream(
                            "decoded sample count mismatch",
                        ));
                    }
                }
            }
            ValueType::F32 => {
                let mut ch_scratch: Vec<Vec<f32>> = (0..ch_count).map(|_| Vec::new()).collect();
                for (idx, entry) in self.blocks.iter().enumerate() {
                    let block_bytes = self.verified_block_slice(idx)?;
                    ts_scratch.clear();
                    for c in &mut ch_scratch {
                        c.clear();
                    }
                    let count = decode_block_f32_into(
                        block_bytes,
                        self.header.channel_count,
                        has_adaptive_xor,
                        &mut ts_scratch,
                        &mut ch_scratch,
                    )?;
                    if count != entry.sample_count {
                        return Err(SeriesError::CorruptedStream(
                            "decoded sample count mismatch",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes exact timestamp and value bit counts across all blocks without decoding values.
    pub fn bit_stats(&self) -> Result<ArchiveBitStats, SeriesError> {
        let mut ts_bits = 0u64;
        let mut val_bits = 0u64;
        let mut payload_bytes = 0u64;
        let first_width = self.header.value_type.byte_width();
        let codec_width = usize::from(self.has_adaptive_xor());
        let first_val_bits = (first_width as u64) * 8;

        for entry in &self.blocks {
            let start = usize::try_from(entry.byte_offset).map_err(|_| SeriesError::Overflow)?;
            let len = usize::try_from(entry.byte_len).map_err(|_| SeriesError::Overflow)?;
            let end = start.checked_add(len).ok_or(SeriesError::Overflow)?;
            if end > self.data.len() {
                return Err(SeriesError::UnexpectedEof);
            }
            let block = &self.data[start..end];
            payload_bytes = payload_bytes
                .checked_add(entry.byte_len as u64)
                .ok_or(SeriesError::Overflow)?;
            if block.len() < MIN_BLOCK_PAYLOAD_HEADER {
                return Err(SeriesError::UnexpectedEof);
            }
            let sample_count = u32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            let ts_bit_len = u32::from_le_bytes([block[20], block[21], block[22], block[23]]);
            let ts_add = (if sample_count >= 2 { 128u64 } else { 64u64 })
                .checked_add(ts_bit_len as u64)
                .ok_or(SeriesError::Overflow)?;
            ts_bits = ts_bits.checked_add(ts_add).ok_or(SeriesError::Overflow)?;

            let ts_byte_len = usize::try_from((ts_bit_len as u64).div_ceil(8))
                .map_err(|_| SeriesError::Overflow)?;
            let mut pos = MIN_BLOCK_PAYLOAD_HEADER
                .checked_add(ts_byte_len)
                .ok_or(SeriesError::Overflow)?;
            if pos > block.len() {
                return Err(SeriesError::UnexpectedEof);
            }
            for _ in 0..self.header.channel_count {
                let hdr_end = pos
                    .checked_add(codec_width)
                    .and_then(|p| p.checked_add(first_width))
                    .and_then(|p| p.checked_add(4))
                    .ok_or(SeriesError::Overflow)?;
                if hdr_end > block.len() {
                    return Err(SeriesError::UnexpectedEof);
                }
                let bit_len_pos = pos + codec_width + first_width;
                let ch_bit_len = u32::from_le_bytes([
                    block[bit_len_pos],
                    block[bit_len_pos + 1],
                    block[bit_len_pos + 2],
                    block[bit_len_pos + 3],
                ]);
                let ch_byte_len = usize::try_from((ch_bit_len as u64).div_ceil(8))
                    .map_err(|_| SeriesError::Overflow)?;
                pos = hdr_end
                    .checked_add(ch_byte_len)
                    .ok_or(SeriesError::Overflow)?;
                if pos > block.len() {
                    return Err(SeriesError::UnexpectedEof);
                }
                let val_add = first_val_bits
                    .checked_add(ch_bit_len as u64)
                    .ok_or(SeriesError::Overflow)?;
                val_bits = val_bits.checked_add(val_add).ok_or(SeriesError::Overflow)?;
            }
        }

        Ok(ArchiveBitStats {
            timestamp_bits: ts_bits,
            value_bits: val_bits,
            header_bytes: SSP1_HEADER_LEN as u64,
            payload_bytes,
            index_bytes: self.header.index_byte_len as u64,
            total_bytes: self.data.len() as u64,
        })
    }

    /// Tight wire-derived upper bound on rows across all channels: every sample past the block
    /// header consumes at least `1 + channel_count` bits on the wire (`1` timestamp bit + `1` bit
    /// per channel), bounding pre-allocation linearly in archive size even for `channel_count = 4096`.
    #[inline]
    fn max_samples_from_wire(&self) -> u64 {
        let payload_bytes = self
            .header
            .index_offset
            .saturating_sub(SSP1_HEADER_LEN as u64);
        let bits_per_row = if self.has_bounded_alert() {
            1u128
        } else {
            1u128 + (self.header.channel_count as u128)
        };
        let max_payload_rows =
            ((payload_bytes as u128).saturating_mul(8) / bits_per_row).min(u64::MAX as u128) as u64;
        max_payload_rows.saturating_add((self.blocks.len() as u64).saturating_mul(2))
    }

    /// Safe upper bound for pre-allocating sample vectors, strictly bounded by wire capacity
    /// across all channels against adversarial headers.
    #[inline]
    fn safe_sample_cap(&self, requested: u64) -> usize {
        let max_from_wire = self.max_samples_from_wire();
        usize::try_from(requested.min(max_from_wire)).unwrap_or(0)
    }

    /// Decodes the entire archive as `f64` into caller-owned reusable buffers, avoiding
    /// reallocations and OS zero-page faults on steady-state repeated decodes.
    pub fn decode_all_f64_into(&self, out: &mut DecodedSeriesF64) -> Result<(), SeriesError> {
        if self.header.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let ch_count = self.header.channel_count as usize;
        let max_from_wire = self.max_samples_from_wire();

        if self.header.total_samples <= max_from_wire {
            if let Ok(total) = usize::try_from(self.header.total_samples) {
                const EAGER_VERIFY_ELEMS: usize = 4 * 1024 * 1024;
                if total
                    .checked_mul(ch_count)
                    .is_none_or(|elems| elems > EAGER_VERIFY_ELEMS)
                {
                    self.verify()?;
                }
                if out.timestamps.capacity() < total {
                    out.timestamps.clear();
                    out.timestamps
                        .try_reserve_exact(total)
                        .map_err(|_| SeriesError::Overflow)?;
                }
                out.timestamps.resize(total, 0);
                out.channels.truncate(ch_count);
                while out.channels.len() < ch_count {
                    let mut v = Vec::new();
                    v.try_reserve_exact(total)
                        .map_err(|_| SeriesError::Overflow)?;
                    v.resize(total, 0.0f64);
                    out.channels.push(v);
                }
                for ch in &mut out.channels {
                    if ch.capacity() < total {
                        ch.clear();
                        ch.try_reserve_exact(total)
                            .map_err(|_| SeriesError::Overflow)?;
                    }
                    ch.resize(total, 0.0);
                }

                let has_adaptive_xor = self.has_adaptive_xor();
                let mut ch_slices: Vec<&mut [f64]> =
                    out.channels.iter_mut().map(Vec::as_mut_slice).collect();
                let mut off = 0usize;
                for idx in 0..self.blocks.len() {
                    let expected_n = self.blocks[idx].sample_count as usize;
                    let res = self.verified_block_slice(idx).and_then(|block_bytes| {
                        decode_block_f64_into_slices(
                            block_bytes,
                            self.header.channel_count,
                            has_adaptive_xor,
                            self.has_bounded_alert(),
                            &mut out.timestamps,
                            &mut ch_slices,
                            off,
                            expected_n,
                        )
                    });
                    if let Err(e) = res {
                        drop(ch_slices);
                        out.timestamps.clear();
                        for ch in &mut out.channels {
                            ch.clear();
                        }
                        return Err(e);
                    }
                    off += expected_n;
                }
                return Ok(());
            }
        }

        // Adversarial header fallback: reserve only wire-bounded capacity and append block by block.
        let cap = self.safe_sample_cap(self.header.total_samples);
        out.timestamps.clear();
        if out.timestamps.capacity() < cap {
            out.timestamps.reserve(cap);
        }
        out.channels.truncate(ch_count);
        while out.channels.len() < ch_count {
            out.channels.push(Vec::with_capacity(cap));
        }
        for ch in &mut out.channels {
            ch.clear();
            if ch.capacity() < cap {
                ch.reserve(cap);
            }
        }

        let has_adaptive_xor = self.has_adaptive_xor();
        for idx in 0..self.blocks.len() {
            let block_bytes = self.verified_block_slice(idx)?;
            decode_block_f64_into(
                block_bytes,
                self.header.channel_count,
                has_adaptive_xor,
                self.has_bounded_alert(),
                &mut out.timestamps,
                &mut out.channels,
            )?;
        }
        Ok(())
    }

    /// Decodes the entire archive as `f64` directly into output vectors (zero per-block copies).
    pub fn decode_all_f64(&self) -> Result<DecodedSeriesF64, SeriesError> {
        let mut out = DecodedSeriesF64::default();
        self.decode_all_f64_into(&mut out)?;
        Ok(out)
    }

    /// Multi-core parallel `f64` full-archive decoder writing into caller-owned reusable buffers.
    ///
    /// Preserves existing capacities (`resize` is a zero-cost no-op when lengths already match,
    /// eliminating OS zero-page faults and single-threaded `memset` overhead on repeated calls).
    #[cfg(feature = "parallel")]
    pub fn decode_all_f64_parallel_into(
        &self,
        out: &mut DecodedSeriesF64,
    ) -> Result<(), SeriesError> {
        if self.header.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let num_blocks = self.blocks.len();
        if num_blocks < 4 {
            return self.decode_all_f64_into(out);
        }
        // Guard against adversarial headers claiming more samples than wire bits across channels.
        let max_from_wire = self.max_samples_from_wire();
        if self.header.total_samples > max_from_wire {
            return self.decode_all_f64_into(out);
        }
        let total =
            usize::try_from(self.header.total_samples).map_err(|_| SeriesError::Overflow)?;
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(num_blocks);
        if threads <= 1 {
            return self.decode_all_f64_into(out);
        }

        let ch_count = self.header.channel_count as usize;
        const EAGER_VERIFY_ELEMS: usize = 4 * 1024 * 1024;
        if total
            .checked_mul(ch_count)
            .is_none_or(|elems| elems > EAGER_VERIFY_ELEMS)
        {
            self.verify()?;
        }
        if out.timestamps.capacity() < total {
            out.timestamps.clear();
            out.timestamps
                .try_reserve_exact(total)
                .map_err(|_| SeriesError::Overflow)?;
        }
        out.timestamps.resize(total, 0);
        out.channels.truncate(ch_count);
        while out.channels.len() < ch_count {
            let mut v = Vec::new();
            v.try_reserve_exact(total)
                .map_err(|_| SeriesError::Overflow)?;
            v.resize(total, 0.0f64);
            out.channels.push(v);
        }
        for ch in &mut out.channels {
            if ch.capacity() < total {
                ch.clear();
                ch.try_reserve_exact(total)
                    .map_err(|_| SeriesError::Overflow)?;
            }
            ch.resize(total, 0.0);
        }

        // Partition blocks and split output slices into disjoint per-worker mutable regions.
        let mut ranges = Vec::with_capacity(threads);
        for t in 0..threads {
            let b_start = (t * num_blocks) / threads;
            let b_end = ((t + 1) * num_blocks) / threads;
            let sample_count: usize = self.blocks[b_start..b_end]
                .iter()
                .map(|b| b.sample_count as usize)
                .sum();
            ranges.push((b_start, b_end, sample_count));
        }

        let mut ts_rest: &mut [i64] = &mut out.timestamps;
        let mut ch_rests: Vec<&mut [f64]> =
            out.channels.iter_mut().map(Vec::as_mut_slice).collect();
        let mut work_items = Vec::with_capacity(threads);
        for (b_start, b_end, count) in ranges {
            let (ts_chunk, next_ts) = ts_rest.split_at_mut(count);
            ts_rest = next_ts;
            let mut ch_chunks = Vec::with_capacity(ch_count);
            for rest in &mut ch_rests {
                let slice = core::mem::take(rest);
                let (head, tail) = slice.split_at_mut(count);
                *rest = tail;
                ch_chunks.push(head);
            }
            work_items.push((b_start, b_end, ts_chunk, ch_chunks));
        }

        let results: Vec<Result<(), SeriesError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(work_items.len());
            for (b_start, b_end, ts_chunk, mut ch_chunks) in work_items {
                handles.push(scope.spawn(move || -> Result<(), SeriesError> {
                    let mut off = 0usize;
                    for idx in b_start..b_end {
                        let expected_n = self.blocks[idx].sample_count as usize;
                        let block_bytes = self.verified_block_slice(idx)?;
                        decode_block_f64_into_slices(
                            block_bytes,
                            self.header.channel_count,
                            self.has_adaptive_xor(),
                            self.has_bounded_alert(),
                            ts_chunk,
                            &mut ch_chunks,
                            off,
                            expected_n,
                        )?;
                        off += expected_n;
                    }
                    Ok(())
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or(Err(SeriesError::CorruptedStream("worker thread panicked")))
                })
                .collect()
        });

        for r in results {
            if let Err(e) = r {
                out.timestamps.clear();
                for ch in &mut out.channels {
                    ch.clear();
                }
                return Err(e);
            }
        }

        Ok(())
    }

    /// Multi-core parallel `f64` full-archive decoder using zero-dependency `std::thread::scope`.
    ///
    /// Decodes independent blocks directly into disjoint output slices when `block_count >= 4`
    /// and returns bit-identical output to [`Self::decode_all_f64`].
    #[cfg(feature = "parallel")]
    pub fn decode_all_f64_parallel(&self) -> Result<DecodedSeriesF64, SeriesError> {
        let mut out = DecodedSeriesF64::default();
        self.decode_all_f64_parallel_into(&mut out)?;
        Ok(out)
    }

    /// Decodes the entire archive as `f32` directly into output vectors (zero per-block copies).
    pub fn decode_all_f32(&self) -> Result<DecodedSeriesF32, SeriesError> {
        if self.header.value_type != ValueType::F32 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let cap = self.safe_sample_cap(self.header.total_samples);
        let ch_count = self.header.channel_count as usize;
        let mut timestamps = Vec::with_capacity(cap);
        let mut channels: Vec<Vec<f32>> = (0..ch_count).map(|_| Vec::with_capacity(cap)).collect();

        let has_adaptive_xor = self.has_adaptive_xor();
        for idx in 0..self.blocks.len() {
            let block_bytes = self.verified_block_slice(idx)?;
            decode_block_f32_into(
                block_bytes,
                self.header.channel_count,
                has_adaptive_xor,
                &mut timestamps,
                &mut channels,
            )?;
        }

        Ok(DecodedSeriesF32 {
            timestamps,
            channels,
        })
    }

    /// Seeks and decodes all `f64` rows with timestamps in inclusive `[t_start_ms, t_end_ms]`
    /// directly into caller-owned reusable buffers, preserving existing capacities across calls.
    pub fn decode_range_f64_into(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
        out: &mut DecodedSeriesF64,
    ) -> Result<(), SeriesError> {
        if self.header.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let ch_count = self.header.channel_count as usize;
        out.timestamps.clear();
        out.channels.truncate(ch_count);
        while out.channels.len() < ch_count {
            out.channels.push(Vec::new());
        }
        for ch in &mut out.channels {
            ch.clear();
        }
        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok(());
        }

        let selection = self.select_overlapping_blocks(t_start_ms, t_end_ms);
        let est = selection.total_samples(&self.blocks);
        let cap = self.safe_sample_cap(est);
        const EAGER_RESERVE_ELEMS: usize = 4 * 1024 * 1024;
        if cap
            .checked_mul(ch_count)
            .is_some_and(|elems| elems <= EAGER_RESERVE_ELEMS)
        {
            if out.timestamps.capacity() < cap {
                out.timestamps
                    .try_reserve_exact(cap - out.timestamps.len())
                    .map_err(|_| SeriesError::Overflow)?;
            }
            for ch in &mut out.channels {
                if ch.capacity() < cap {
                    ch.try_reserve_exact(cap - ch.len())
                        .map_err(|_| SeriesError::Overflow)?;
                }
            }
        }

        let has_adaptive_xor = self.has_adaptive_xor();
        for idx in selection.iter() {
            let entry = &self.blocks[idx];
            let block_bytes = self.verified_block_slice(idx)?;
            let base = out.timestamps.len();
            if let Err(err) = decode_block_f64_into(
                block_bytes,
                self.header.channel_count,
                has_adaptive_xor,
                self.has_bounded_alert(),
                &mut out.timestamps,
                &mut out.channels,
            ) {
                // A failed boundary block must not leave unmatched timestamps.
                out.timestamps.truncate(base);
                for ch in &mut out.channels {
                    ch.truncate(base);
                }
                return Err(err);
            }
            if entry.t_first_ms < t_start_ms || entry.t_last_ms > t_end_ms {
                retain_range(
                    &mut out.timestamps,
                    &mut out.channels,
                    base,
                    t_start_ms,
                    t_end_ms,
                );
            }
        }
        Ok(())
    }

    /// Seeks and decodes all `f64` rows with timestamps in inclusive `[t_start_ms, t_end_ms]`.
    ///
    /// Uses `O(log B)` binary search on monotonic archives and decodes interior blocks directly
    /// into the output vectors without intermediate allocations.
    pub fn decode_range_f64(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
    ) -> Result<DecodedSeriesF64, SeriesError> {
        let mut out = DecodedSeriesF64::default();
        self.decode_range_f64_into(t_start_ms, t_end_ms, &mut out)?;
        Ok(out)
    }

    /// Multi-core parallel range decoder for `f64` archives using `std::thread::scope`.
    ///
    /// Falls back to [`Self::decode_range_f64`] when fewer than 4 blocks overlap.
    #[cfg(feature = "parallel")]
    pub fn decode_range_f64_parallel(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
    ) -> Result<DecodedSeriesF64, SeriesError> {
        if self.header.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let ch_count = self.header.channel_count as usize;
        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok(DecodedSeriesF64 {
                timestamps: Vec::new(),
                channels: (0..ch_count).map(|_| Vec::new()).collect(),
            });
        }
        let indices = self.overlapping_block_indices(t_start_ms, t_end_ms);
        if indices.len() < 4 {
            return self.decode_range_f64(t_start_ms, t_end_ms);
        }
        let threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(indices.len());
        if threads <= 1 {
            return self.decode_range_f64(t_start_ms, t_end_ms);
        }

        let parts: Vec<Result<DecodedSeriesF64, SeriesError>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            let total_idx = indices.len();
            for t in 0..threads {
                let s = (t * total_idx) / threads;
                let e = ((t + 1) * total_idx) / threads;
                let slice = &indices[s..e];
                handles.push(
                    scope.spawn(move || -> Result<DecodedSeriesF64, SeriesError> {
                        let est: u64 = slice
                            .iter()
                            .map(|&i| self.blocks[i].sample_count as u64)
                            .sum();
                        let cap = self.safe_sample_cap(est);
                        let mut ts = Vec::with_capacity(cap);
                        let mut chs: Vec<Vec<f64>> =
                            (0..ch_count).map(|_| Vec::with_capacity(cap)).collect();
                        let mut tmp_ts = Vec::new();
                        let mut tmp_ch: Vec<Vec<f64>> = Vec::new();
                        let has_adaptive_xor = self.has_adaptive_xor();
                        for &idx in slice {
                            let entry = &self.blocks[idx];
                            let block_bytes = self.verified_block_slice(idx)?;
                            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                                decode_block_f64_into(
                                    block_bytes,
                                    self.header.channel_count,
                                    has_adaptive_xor,
                                    self.has_bounded_alert(),
                                    &mut ts,
                                    &mut chs,
                                )?;
                            } else {
                                if tmp_ch.is_empty() {
                                    tmp_ch = (0..ch_count).map(|_| Vec::new()).collect();
                                } else {
                                    for c in &mut tmp_ch {
                                        c.clear();
                                    }
                                }
                                tmp_ts.clear();
                                decode_block_f64_into(
                                    block_bytes,
                                    self.header.channel_count,
                                    has_adaptive_xor,
                                    self.has_bounded_alert(),
                                    &mut tmp_ts,
                                    &mut tmp_ch,
                                )?;
                                append_filtered_rows(
                                    &tmp_ts, &tmp_ch, t_start_ms, t_end_ms, &mut ts, &mut chs,
                                );
                            }
                        }
                        Ok(DecodedSeriesF64 {
                            timestamps: ts,
                            channels: chs,
                        })
                    }),
                );
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or(Err(SeriesError::CorruptedStream("worker thread panicked")))
                })
                .collect()
        });

        let mut ready = Vec::with_capacity(parts.len());
        let mut total_rows = 0usize;
        for p in parts {
            let dec = p?;
            total_rows += dec.timestamps.len();
            ready.push(dec);
        }
        let mut timestamps = Vec::with_capacity(total_rows);
        let mut channels: Vec<Vec<f64>> = (0..ch_count)
            .map(|_| Vec::with_capacity(total_rows))
            .collect();
        for dec in ready {
            timestamps.extend_from_slice(&dec.timestamps);
            for (dst, src) in channels.iter_mut().zip(dec.channels.iter()) {
                dst.extend_from_slice(src);
            }
        }
        Ok(DecodedSeriesF64 {
            timestamps,
            channels,
        })
    }

    /// Seeks and decodes all `f32` rows with timestamps in inclusive `[t_start_ms, t_end_ms]`.
    pub fn decode_range_f32(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
    ) -> Result<DecodedSeriesF32, SeriesError> {
        if self.header.value_type != ValueType::F32 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let ch_count = self.header.channel_count as usize;
        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok(DecodedSeriesF32 {
                timestamps: Vec::new(),
                channels: (0..ch_count).map(|_| Vec::new()).collect(),
            });
        }

        let selection = self.select_overlapping_blocks(t_start_ms, t_end_ms);
        let est = selection.total_samples(&self.blocks);
        let cap = self.safe_sample_cap(est);
        let mut timestamps = Vec::with_capacity(cap);
        let mut channels: Vec<Vec<f32>> = (0..ch_count).map(|_| Vec::with_capacity(cap)).collect();
        let mut tmp_ts = Vec::new();
        let mut tmp_ch: Vec<Vec<f32>> = Vec::new();

        let has_adaptive_xor = self.has_adaptive_xor();
        for idx in selection.iter() {
            let entry = &self.blocks[idx];
            let block_bytes = self.verified_block_slice(idx)?;
            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                decode_block_f32_into(
                    block_bytes,
                    self.header.channel_count,
                    has_adaptive_xor,
                    &mut timestamps,
                    &mut channels,
                )?;
            } else {
                if tmp_ch.is_empty() {
                    tmp_ch = (0..ch_count).map(|_| Vec::new()).collect();
                } else {
                    for c in &mut tmp_ch {
                        c.clear();
                    }
                }
                tmp_ts.clear();
                decode_block_f32_into(
                    block_bytes,
                    self.header.channel_count,
                    has_adaptive_xor,
                    &mut tmp_ts,
                    &mut tmp_ch,
                )?;
                append_filtered_rows(
                    &tmp_ts,
                    &tmp_ch,
                    t_start_ms,
                    t_end_ms,
                    &mut timestamps,
                    &mut channels,
                );
            }
        }

        Ok(DecodedSeriesF32 {
            timestamps,
            channels,
        })
    }

    /// Seeks and decodes only a single `channel` (widening `F32` to `f64` if needed) for
    /// timestamps in inclusive `[t_start_ms, t_end_ms]`. Skips decoding all other channels.
    pub fn decode_range_channel_f64(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
        channel: usize,
    ) -> Result<(Vec<i64>, Vec<f64>), SeriesError> {
        if channel >= self.header.channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        let selection = self.select_overlapping_blocks(t_start_ms, t_end_ms);
        let est = selection.total_samples(&self.blocks);
        let cap = self.safe_sample_cap(est);
        let mut timestamps = Vec::with_capacity(cap);
        let mut values = Vec::with_capacity(cap);
        let has_adaptive_xor = self.has_adaptive_xor();
        for idx in selection.iter() {
            let entry = &self.blocks[idx];
            let block_bytes = self.verified_block_slice(idx)?;
            let base = timestamps.len();
            decode_block_channel_as_f64_into(
                block_bytes,
                self.header.value_type,
                self.header.channel_count,
                has_adaptive_xor,
                self.has_bounded_alert(),
                channel,
                &mut timestamps,
                &mut values,
            )?;
            if entry.t_first_ms < t_start_ms || entry.t_last_ms > t_end_ms {
                retain_range(
                    &mut timestamps,
                    core::slice::from_mut(&mut values),
                    base,
                    t_start_ms,
                    t_end_ms,
                );
            }
        }
        Ok((timestamps, values))
    }

    /// Computes up to `max_bins` min/max envelope bins for `channel` over `[t_start_ms, t_end_ms]`
    /// directly from the Block Directory without decoding fully contained blocks.
    ///
    /// At most the boundary blocks that partially straddle `t_start_ms` or `t_end_ms` are
    /// decoded so out-of-range samples never leak into the min/max envelope.
    pub fn decode_minmax_bins(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
        channel: usize,
        max_bins: u32,
    ) -> Result<Vec<MinMaxBin>, SeriesError> {
        if channel >= self.header.channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        if max_bins == 0 || t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok(Vec::new());
        }

        let selection = self.select_overlapping_blocks(t_start_ms, t_end_ms);
        if selection.is_empty() {
            return Ok(Vec::new());
        }

        // A contained monotonic range has no boundary blocks. Walk the
        // directory once, reducing directly into the requested number of bins.
        if let BlockSelection::Range(range) = &selection {
            let blocks = &self.blocks[range.clone()];
            if blocks[0].t_first_ms >= t_start_ms && blocks[blocks.len() - 1].t_last_ms <= t_end_ms
            {
                let base = self.header.index_offset as usize + range.start * self.entry_len;
                let dir = &self.data[base..base + blocks.len() * self.entry_len];
                let off = 32 + channel * 16;
                let mut bins =
                    blocks
                        .iter()
                        .zip(dir.chunks_exact(self.entry_len))
                        .map(|(entry, row)| {
                            let pair = &row[off..off + 16];
                            MinMaxBin {
                                t_start_ms: entry.t_first_ms,
                                t_end_ms: entry.t_last_ms,
                                v_min: f64::from_le_bytes(pair[..8].try_into().unwrap()),
                                v_max: f64::from_le_bytes(pair[8..].try_into().unwrap()),
                                sample_count: u64::from(entry.sample_count),
                            }
                        });
                let target = max_bins as usize;
                if blocks.len() <= target {
                    return Ok(bins.collect());
                }
                let mut merged = Vec::with_capacity(target);
                let width = blocks.len() / target;
                let extra = blocks.len() % target;
                let mut carry = 0;
                for _ in 0..target {
                    carry += extra;
                    let len = if carry >= target {
                        carry -= target;
                        width + 1
                    } else {
                        width
                    };
                    let mut acc = bins.next().unwrap();
                    for _ in 1..len {
                        acc = merge_bins(acc, bins.next().unwrap());
                    }
                    merged.push(acc);
                }
                return Ok(merged);
            }
        }

        let mut raw_bins = Vec::with_capacity(selection.len());
        let mut tmp_ts = Vec::new();
        let mut tmp_vals = Vec::new();

        for idx in selection.iter() {
            let entry = &self.blocks[idx];
            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                let (v_min, v_max) = self
                    .block_channel_minmax(idx, channel)
                    .unwrap_or((f64::NAN, f64::NAN));
                raw_bins.push(MinMaxBin {
                    t_start_ms: entry.t_first_ms,
                    t_end_ms: entry.t_last_ms,
                    v_min,
                    v_max,
                    sample_count: entry.sample_count as u64,
                });
            } else {
                let block_bytes = self.verified_block_slice(idx)?;
                tmp_ts.clear();
                tmp_vals.clear();
                decode_block_channel_as_f64_into(
                    block_bytes,
                    self.header.value_type,
                    self.header.channel_count,
                    self.has_adaptive_xor(),
                    self.has_bounded_alert(),
                    channel,
                    &mut tmp_ts,
                    &mut tmp_vals,
                )?;
                let mut t_lo = i64::MAX;
                let mut t_hi = i64::MIN;
                let mut v_min = f64::NAN;
                let mut v_max = f64::NAN;
                let mut has_val = false;
                let mut count = 0u64;
                for (&t, &v) in tmp_ts.iter().zip(tmp_vals.iter()) {
                    if t >= t_start_ms && t <= t_end_ms {
                        if t < t_lo {
                            t_lo = t;
                        }
                        if t > t_hi {
                            t_hi = t;
                        }
                        if !v.is_nan() {
                            if !has_val {
                                v_min = v;
                                v_max = v;
                                has_val = true;
                            } else {
                                if v < v_min {
                                    v_min = v;
                                }
                                if v > v_max {
                                    v_max = v;
                                }
                            }
                        }
                        count += 1;
                    }
                }
                if count > 0 {
                    raw_bins.push(MinMaxBin {
                        t_start_ms: t_lo,
                        t_end_ms: t_hi,
                        v_min,
                        v_max,
                        sample_count: count,
                    });
                }
            }
        }

        let target = max_bins as usize;
        if raw_bins.len() <= target {
            return Ok(raw_bins);
        }

        let total = raw_bins.len() as u64;
        let target_u64 = target as u64;
        for b in 0..target_u64 {
            let start = ((b * total) / target_u64) as usize;
            let end = (((b + 1) * total) / target_u64) as usize;
            if start >= end {
                continue;
            }
            let mut acc = raw_bins[start];
            for item in &raw_bins[(start + 1)..end] {
                acc = merge_bins(acc, *item);
            }
            raw_bins[b as usize] = acc;
        }
        raw_bins.truncate(target);
        Ok(raw_bins)
    }

    #[inline]
    fn select_overlapping_blocks(&self, t_start_ms: i64, t_end_ms: i64) -> BlockSelection {
        if self.monotonic {
            let first = self
                .blocks
                .partition_point(|entry| entry.t_last_ms < t_start_ms);
            let tail = &self.blocks[first..];
            let count = tail.partition_point(|entry| entry.t_first_ms <= t_end_ms);
            BlockSelection::Range(first..(first + count))
        } else {
            let mut out = Vec::new();
            for (idx, entry) in self.blocks.iter().enumerate() {
                if entry.t_last_ms >= t_start_ms && entry.t_first_ms <= t_end_ms {
                    out.push(idx);
                }
            }
            BlockSelection::Indices(out)
        }
    }

    #[cfg(feature = "parallel")]
    fn overlapping_block_indices(&self, t_start_ms: i64, t_end_ms: i64) -> Vec<usize> {
        match self.select_overlapping_blocks(t_start_ms, t_end_ms) {
            BlockSelection::Range(r) => r.collect(),
            BlockSelection::Indices(v) => v,
        }
    }

    #[inline]
    fn verified_block_slice(&self, idx: usize) -> Result<&'a [u8], SeriesError> {
        let entry = self
            .blocks
            .get(idx)
            .ok_or(SeriesError::CorruptedStream("block index out of range"))?;
        let start = entry.byte_offset as usize;
        let end = start + (entry.byte_len as usize);
        let slice = &self.data[start..end];
        let actual = crc32c(slice);
        if actual != entry.block_crc32 {
            return Err(SeriesError::CrcMismatch {
                expected: entry.block_crc32,
                actual,
            });
        }
        Ok(slice)
    }
}

/// Zero-allocation block index selection for monotonic archives, falling back to `Vec<usize>`
/// for out-of-order archives.
enum BlockSelection {
    Range(core::ops::Range<usize>),
    Indices(Vec<usize>),
}

enum BlockSelectionIter<'a> {
    Range(core::ops::Range<usize>),
    Indices(core::slice::Iter<'a, usize>),
}

impl Iterator for BlockSelectionIter<'_> {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        match self {
            Self::Range(r) => r.next(),
            Self::Indices(it) => it.next().copied(),
        }
    }
}

impl BlockSelection {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Range(r) => r.len(),
            Self::Indices(v) => v.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn iter(&self) -> BlockSelectionIter<'_> {
        match self {
            Self::Range(r) => BlockSelectionIter::Range(r.clone()),
            Self::Indices(v) => BlockSelectionIter::Indices(v.iter()),
        }
    }

    #[inline]
    fn total_samples(&self, blocks: &[BlockMeta]) -> u64 {
        match self {
            Self::Range(r) => blocks[r.clone()]
                .iter()
                .map(|b| b.sample_count as u64)
                .sum(),
            Self::Indices(v) => v.iter().map(|&i| blocks[i].sample_count as u64).sum(),
        }
    }
}

/// Copies contiguous in-range `[t_start_ms, t_end_ms]` spans from a boundary block using bulk
/// `extend_from_slice` (1 copy per channel on monotonic blocks, exact on out-of-order blocks).
#[inline]
fn append_filtered_rows<T: Copy>(
    tmp_ts: &[i64],
    tmp_ch: &[Vec<T>],
    t_start_ms: i64,
    t_end_ms: i64,
    out_ts: &mut Vec<i64>,
    out_ch: &mut [Vec<T>],
) {
    let n = tmp_ts.len();
    let mut i = 0usize;
    while i < n {
        while i < n && (tmp_ts[i] < t_start_ms || tmp_ts[i] > t_end_ms) {
            i += 1;
        }
        let start = i;
        while i < n && tmp_ts[i] >= t_start_ms && tmp_ts[i] <= t_end_ms {
            i += 1;
        }
        if start < i {
            out_ts.extend_from_slice(&tmp_ts[start..i]);
            for (dst, src) in out_ch.iter_mut().zip(tmp_ch.iter()) {
                dst.extend_from_slice(&src[start..i]);
            }
        }
    }
}

/// Compact selected spans in the newly decoded suffix. Block ranges can be
/// ordered even when individual timestamps inside a block are unsorted.
fn retain_range(ts: &mut Vec<i64>, channels: &mut [Vec<f64>], base: usize, lo: i64, hi: i64) {
    let mut write = base;
    let mut i = base;
    while i < ts.len() {
        while i < ts.len() && !(lo..=hi).contains(&ts[i]) {
            i += 1;
        }
        let start = i;
        while i < ts.len() && (lo..=hi).contains(&ts[i]) {
            i += 1;
        }
        if write != start && i > start {
            ts.copy_within(start..i, write);
            for ch in &mut *channels {
                ch.copy_within(start..i, write);
            }
        }
        write += i - start;
    }
    ts.truncate(write);
    for ch in channels {
        ch.truncate(write);
    }
}

#[inline]
fn merge_bins(a: MinMaxBin, b: MinMaxBin) -> MinMaxBin {
    let (v_min, v_max) = match (a.v_min.is_nan(), b.v_min.is_nan()) {
        (true, true) => (f64::NAN, f64::NAN),
        (true, false) => (b.v_min, b.v_max),
        (false, true) => (a.v_min, a.v_max),
        (false, false) => (
            if a.v_min < b.v_min { a.v_min } else { b.v_min },
            if a.v_max > b.v_max { a.v_max } else { b.v_max },
        ),
    };
    MinMaxBin {
        t_start_ms: if a.t_start_ms < b.t_start_ms {
            a.t_start_ms
        } else {
            b.t_start_ms
        },
        t_end_ms: if a.t_end_ms > b.t_end_ms {
            a.t_end_ms
        } else {
            b.t_end_ms
        },
        v_min,
        v_max,
        sample_count: a.sample_count.saturating_add(b.sample_count),
    }
}

/// Convenience helper: flattens a slice of [`MinMaxBin`] into `[t_start, t_end, v_min, v_max, ...]`
/// `f64` quads (4 values per bin) for browser chart / FFI consumers.
pub fn flatten_minmax_bins(bins: &[MinMaxBin]) -> Vec<f64> {
    let mut out = vec![0.0f64; bins.len() * 4];
    for (i, bin) in bins.iter().enumerate() {
        let base = i * 4;
        out[base] = bin.t_start_ms as f64;
        out[base + 1] = bin.t_end_ms as f64;
        out[base + 2] = bin.v_min;
        out[base + 3] = bin.v_max;
    }
    out
}
