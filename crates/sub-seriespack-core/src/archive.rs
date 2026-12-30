//! Seekable `SSP1` multi-block archive writer, reader, range-query engine, and min/max binner.
//!
//! Available under the `alloc` feature (enabled by default).

use alloc::vec;
use alloc::vec::Vec;

use crate::bits::{BitReader, BitWriter, SliceBitReader, VecBitWriter};
use crate::crc32::crc32c;
use crate::dexor::{DeXorValueStateF32, DeXorValueStateF64};
use crate::error::SeriesError;
use crate::timestamp::{TimestampDecoder, TimestampEncoder};
use crate::wire::{
    BlockIndexEntry, SspHeader, ValueType, FLAG_HAS_FOOTER_INDEX, FLAG_MULTI_CHANNEL,
    MAX_BLOCK_SAMPLES, MAX_CHANNELS, MIN_BLOCK_SAMPLES, SSP1_HEADER_LEN, SSP1_VERSION,
};

/// Minimum valid block payload header size in bytes:
/// `sample_count(4) + t0_ms(8) + dt0_ms(8) + ts_bit_len(4) = 24`.
const MIN_BLOCK_PAYLOAD_HEADER: usize = 24;

/// Decoded multi-channel `f64` time series.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedSeriesF64 {
    /// Decoded `i64` UTC millisecond timestamps.
    pub timestamps: Vec<i64>,
    /// Per-channel `f64` value vectors, each of length `timestamps.len()`.
    pub channels: Vec<Vec<f64>>,
}

/// Decoded multi-channel `f32` time series.
#[derive(Debug, Clone, PartialEq)]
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
}

impl BlockWriter {
    /// Creates a new `f64` `SSP1` archive writer with `channel_count >= 1` and
    /// `block_samples in 64..=65536`.
    pub fn new_f64(channel_count: u32, block_samples: u32) -> Result<Self, SeriesError> {
        Self::new_inner(ValueType::F64, channel_count, block_samples)
    }

    /// Creates a new `f32` `SSP1` archive writer with `channel_count >= 1` and
    /// `block_samples in 64..=65536`.
    pub fn new_f32(channel_count: u32, block_samples: u32) -> Result<Self, SeriesError> {
        Self::new_inner(ValueType::F32, channel_count, block_samples)
    }

    fn new_inner(
        value_type: ValueType,
        channel_count: u32,
        block_samples: u32,
    ) -> Result<Self, SeriesError> {
        if channel_count == 0 || channel_count > MAX_CHANNELS {
            return Err(SeriesError::InvalidChannelCount);
        }
        if !(MIN_BLOCK_SAMPLES..=MAX_BLOCK_SAMPLES).contains(&block_samples) {
            return Err(SeriesError::InvalidBlockSamples);
        }
        let bs = block_samples as usize;
        let ch = channel_count as usize;
        let mut payload = Vec::with_capacity(SSP1_HEADER_LEN + bs * 4);
        // Reserve 40-byte header placeholder filled in `finish()`.
        payload.resize(SSP1_HEADER_LEN, 0);

        let buf_f64 = if value_type == ValueType::F64 {
            (0..ch).map(|_| Vec::with_capacity(bs)).collect()
        } else {
            Vec::new()
        };
        let buf_f32 = if value_type == ValueType::F32 {
            (0..ch).map(|_| Vec::with_capacity(bs)).collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            value_type,
            channel_count,
            block_samples: bs,
            payload,
            blocks: Vec::new(),
            total_samples: 0,
            buf_ts: Vec::with_capacity(bs),
            buf_f64,
            buf_f32,
            bit_scratch: VecBitWriter::with_capacity(bs * 4),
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

    /// Flushes any buffered samples, appends the Block Directory footer, computes the 40-byte
    /// header + CRC-32C, and returns the completed `SSP1` archive bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, SeriesError> {
        if !self.buf_ts.is_empty() {
            self.flush_block()?;
        }

        let index_offset = u64::try_from(self.payload.len()).map_err(|_| SeriesError::Overflow)?;
        for entry in &self.blocks {
            entry.encode_into(&mut self.payload);
        }
        let index_byte_len = u32::try_from(self.payload.len() - (index_offset as usize))
            .map_err(|_| SeriesError::Overflow)?;
        let block_count = u32::try_from(self.blocks.len()).map_err(|_| SeriesError::Overflow)?;

        let mut flags = FLAG_HAS_FOOTER_INDEX;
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
                // Temporarily swap buffers out to avoid borrow conflict with `self`.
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

    fn encode_timestamps_into_payload(&mut self, ts: &[i64]) -> Result<(i64, i64), SeriesError> {
        let count = u32::try_from(ts.len()).map_err(|_| SeriesError::Overflow)?;
        let t0 = ts[0];
        let dt0 = if ts.len() >= 2 {
            ts[1].wrapping_sub(t0)
        } else {
            0
        };

        let mut t_min = t0;
        let mut t_max = t0;
        for &t in &ts[1..] {
            if t < t_min {
                t_min = t;
            }
            if t > t_max {
                t_max = t;
            }
        }

        self.payload.extend_from_slice(&count.to_le_bytes());
        self.payload.extend_from_slice(&t0.to_le_bytes());
        self.payload.extend_from_slice(&dt0.to_le_bytes());

        self.bit_scratch.clear();
        if ts.len() > 2 {
            let mut ts_enc = TimestampEncoder::from_block_header(t0, dt0, 2);
            for &t in &ts[2..] {
                ts_enc.push_block_next(t, &mut self.bit_scratch)?;
            }
            self.bit_scratch.flush()?;
        }
        let ts_bit_len =
            u32::try_from(self.bit_scratch.bits_written()).map_err(|_| SeriesError::Overflow)?;
        self.payload.extend_from_slice(&ts_bit_len.to_le_bytes());
        self.payload.extend_from_slice(self.bit_scratch.as_bytes());
        Ok((t_min, t_max))
    }

    fn encode_f64_block(
        &mut self,
        ts: &[i64],
        channels: &[&[f64]],
        start: usize,
        end: usize,
    ) -> Result<(), SeriesError> {
        let block_offset =
            u64::try_from(self.payload.len()).map_err(|_| SeriesError::Overflow)?;
        let (t_first_ms, t_last_ms) = self.encode_timestamps_into_payload(ts)?;

        let mut channel_minmax = Vec::with_capacity(channels.len());
        for ch_full in channels {
            let slice = &ch_full[start..end];
            let first_val = slice[0];
            let first_bits = first_val.to_bits();
            self.payload.extend_from_slice(&first_bits.to_le_bytes());

            let (mut vmin, mut vmax, mut has_valid) = if first_val.is_nan() {
                (f64::NAN, f64::NAN, false)
            } else {
                (first_val, first_val, true)
            };

            self.bit_scratch.clear();
            if slice.len() > 1 {
                let mut state = DeXorValueStateF64::new();
                state.init_first_encoder(first_bits);
                for &v in &slice[1..] {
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

    fn encode_f32_block(
        &mut self,
        ts: &[i64],
        channels: &[&[f32]],
        start: usize,
        end: usize,
    ) -> Result<(), SeriesError> {
        let block_offset =
            u64::try_from(self.payload.len()).map_err(|_| SeriesError::Overflow)?;
        let (t_first_ms, t_last_ms) = self.encode_timestamps_into_payload(ts)?;

        let mut channel_minmax = Vec::with_capacity(channels.len());
        for ch_full in channels {
            let slice = &ch_full[start..end];
            let first_val = slice[0];
            let first_bits = first_val.to_bits();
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

/// Convenience one-shot `SSP1` encoder for columnar `f64` series.
pub fn pack_f64(
    timestamps: &[i64],
    channels: &[&[f64]],
    block_samples: u32,
) -> Result<Vec<u8>, SeriesError> {
    let channel_count = u32::try_from(channels.len()).map_err(|_| SeriesError::InvalidChannelCount)?;
    let mut writer = BlockWriter::new_f64(channel_count, block_samples)?;
    writer.push_columns_f64(timestamps, channels)?;
    writer.finish()
}

/// Convenience one-shot `SSP1` encoder for columnar `f32` series.
pub fn pack_f32(
    timestamps: &[i64],
    channels: &[&[f32]],
    block_samples: u32,
) -> Result<Vec<u8>, SeriesError> {
    let channel_count = u32::try_from(channels.len()).map_err(|_| SeriesError::InvalidChannelCount)?;
    let mut writer = BlockWriter::new_f32(channel_count, block_samples)?;
    writer.push_columns_f32(timestamps, channels)?;
    writer.finish()
}

/// Stateless decoder for individual `SSP1` block payloads.
pub struct BlockReader;

impl BlockReader {
    /// Decodes a single `f64` block payload into timestamps and all channels.
    pub fn decode_block_f64(
        block_bytes: &[u8],
        channel_count: u32,
    ) -> Result<DecodedSeriesF64, SeriesError> {
        let (sample_count, timestamps, mut pos) = decode_block_timestamps(block_bytes)?;
        let n = sample_count as usize;
        let ch_count = channel_count as usize;
        let mut channels = Vec::with_capacity(ch_count);

        for _ in 0..ch_count {
            if block_bytes.len().saturating_sub(pos) < 12 {
                return Err(SeriesError::UnexpectedEof);
            }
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
            let byte_len = (bit_len as usize).div_ceil(8);
            let end = pos.checked_add(byte_len).ok_or(SeriesError::Overflow)?;
            if end > block_bytes.len() {
                return Err(SeriesError::UnexpectedEof);
            }
            let mut vals = Vec::with_capacity(n);
            vals.push(f64::from_bits(first_bits));
            if n > 1 {
                let mut reader =
                    SliceBitReader::with_bit_len(&block_bytes[pos..end], bit_len as u64)?;
                let mut state = DeXorValueStateF64::new();
                state.init_first(first_bits);
                for _ in 1..n {
                    vals.push(state.decode_next(&mut reader)?);
                }
                if reader.bits_remaining() != 0 {
                    return Err(SeriesError::CorruptedStream(
                        "trailing bits in F64 channel payload",
                    ));
                }
            } else if bit_len != 0 {
                return Err(SeriesError::CorruptedStream(
                    "non-zero channel bits for single-sample block",
                ));
            }
            pos = end;
            channels.push(vals);
        }

        if pos != block_bytes.len() {
            return Err(SeriesError::CorruptedStream("trailing bytes in block payload"));
        }

        Ok(DecodedSeriesF64 {
            timestamps,
            channels,
        })
    }

    /// Decodes a single `f32` block payload into timestamps and all channels.
    pub fn decode_block_f32(
        block_bytes: &[u8],
        channel_count: u32,
    ) -> Result<DecodedSeriesF32, SeriesError> {
        let (sample_count, timestamps, mut pos) = decode_block_timestamps(block_bytes)?;
        let n = sample_count as usize;
        let ch_count = channel_count as usize;
        let mut channels = Vec::with_capacity(ch_count);

        for _ in 0..ch_count {
            if block_bytes.len().saturating_sub(pos) < 8 {
                return Err(SeriesError::UnexpectedEof);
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
            let byte_len = (bit_len as usize).div_ceil(8);
            let end = pos.checked_add(byte_len).ok_or(SeriesError::Overflow)?;
            if end > block_bytes.len() {
                return Err(SeriesError::UnexpectedEof);
            }
            let mut vals = Vec::with_capacity(n);
            vals.push(f32::from_bits(first_bits));
            if n > 1 {
                let mut reader =
                    SliceBitReader::with_bit_len(&block_bytes[pos..end], bit_len as u64)?;
                let mut state = DeXorValueStateF32::new();
                state.init_first(first_bits);
                for _ in 1..n {
                    vals.push(state.decode_next(&mut reader)?);
                }
                if reader.bits_remaining() != 0 {
                    return Err(SeriesError::CorruptedStream(
                        "trailing bits in F32 channel payload",
                    ));
                }
            } else if bit_len != 0 {
                return Err(SeriesError::CorruptedStream(
                    "non-zero channel bits for single-sample block",
                ));
            }
            pos = end;
            channels.push(vals);
        }

        if pos != block_bytes.len() {
            return Err(SeriesError::CorruptedStream("trailing bytes in block payload"));
        }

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
        if channel >= channel_count as usize {
            return Err(SeriesError::InvalidChannelCount);
        }
        let (sample_count, timestamps, mut pos) = decode_block_timestamps(block_bytes)?;
        let n = sample_count as usize;
        let first_width = value_type.byte_width();
        let mut out_vals = Vec::new();

        for ch_idx in 0..(channel_count as usize) {
            let hdr_bytes = first_width + 4;
            if block_bytes.len().saturating_sub(pos) < hdr_bytes {
                return Err(SeriesError::UnexpectedEof);
            }
            let first_pos = pos;
            pos += first_width;
            let bit_len = u32::from_le_bytes([
                block_bytes[pos],
                block_bytes[pos + 1],
                block_bytes[pos + 2],
                block_bytes[pos + 3],
            ]);
            pos += 4;
            let byte_len = (bit_len as usize).div_ceil(8);
            let end = pos.checked_add(byte_len).ok_or(SeriesError::Overflow)?;
            if end > block_bytes.len() {
                return Err(SeriesError::UnexpectedEof);
            }

            if ch_idx == channel {
                out_vals.reserve_exact(n);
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
                        out_vals.push(f64::from_bits(first_bits));
                        if n > 1 {
                            let mut reader = SliceBitReader::with_bit_len(
                                &block_bytes[pos..end],
                                bit_len as u64,
                            )?;
                            let mut state = DeXorValueStateF64::new();
                            state.init_first(first_bits);
                            for _ in 1..n {
                                out_vals.push(state.decode_next(&mut reader)?);
                            }
                            if reader.bits_remaining() != 0 {
                                return Err(SeriesError::CorruptedStream(
                                    "trailing bits in F64 channel payload",
                                ));
                            }
                        } else if bit_len != 0 {
                            return Err(SeriesError::CorruptedStream(
                                "non-zero channel bits for single-sample block",
                            ));
                        }
                    }
                    ValueType::F32 => {
                        let first_bits = u32::from_le_bytes([
                            block_bytes[first_pos],
                            block_bytes[first_pos + 1],
                            block_bytes[first_pos + 2],
                            block_bytes[first_pos + 3],
                        ]);
                        out_vals.push(f32::from_bits(first_bits) as f64);
                        if n > 1 {
                            let mut reader = SliceBitReader::with_bit_len(
                                &block_bytes[pos..end],
                                bit_len as u64,
                            )?;
                            let mut state = DeXorValueStateF32::new();
                            state.init_first(first_bits);
                            for _ in 1..n {
                                out_vals.push(state.decode_next(&mut reader)? as f64);
                            }
                            if reader.bits_remaining() != 0 {
                                return Err(SeriesError::CorruptedStream(
                                    "trailing bits in F32 channel payload",
                                ));
                            }
                        } else if bit_len != 0 {
                            return Err(SeriesError::CorruptedStream(
                                "non-zero channel bits for single-sample block",
                            ));
                        }
                    }
                }
            }
            pos = end;
        }

        if pos != block_bytes.len() {
            return Err(SeriesError::CorruptedStream("trailing bytes in block payload"));
        }

        Ok((timestamps, out_vals))
    }
}

fn decode_block_timestamps(block_bytes: &[u8]) -> Result<(u32, Vec<i64>, usize), SeriesError> {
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
    let ts_byte_len = (ts_bit_len as usize).div_ceil(8);
    let ts_end = MIN_BLOCK_PAYLOAD_HEADER
        .checked_add(ts_byte_len)
        .ok_or(SeriesError::Overflow)?;
    if ts_end > block_bytes.len() {
        return Err(SeriesError::UnexpectedEof);
    }

    let n = sample_count as usize;
    let mut timestamps = Vec::with_capacity(n);
    timestamps.push(t0);
    if n >= 2 {
        timestamps.push(t0.wrapping_add(dt0));
    }
    if n > 2 {
        let mut reader = SliceBitReader::with_bit_len(
            &block_bytes[MIN_BLOCK_PAYLOAD_HEADER..ts_end],
            ts_bit_len as u64,
        )?;
        let mut ts_dec = TimestampDecoder::from_block_header(t0, dt0, 2);
        for _ in 2..n {
            timestamps.push(ts_dec.next_block_ts(&mut reader)?);
        }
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

    Ok((sample_count, timestamps, ts_end))
}

/// Read-only view over a seekable `SSP1` archive slice.
#[derive(Debug, Clone)]
pub struct SspArchive<'a> {
    data: &'a [u8],
    header: SspHeader,
    blocks: Vec<BlockIndexEntry>,
    monotonic: bool,
}

impl<'a> SspArchive<'a> {
    /// Opens and validates the 40-byte `SSP1` header and Block Directory footer.
    ///
    /// Runs in `O(B)` over the directory (without decompressing any block payloads),
    /// validating CRC-32C of the header, exact index size, monotonic non-overlapping
    /// block offsets, and total sample count consistency.
    pub fn open(data: &'a [u8]) -> Result<Self, SeriesError> {
        let header = SspHeader::decode(data)?;
        if (header.flags & FLAG_HAS_FOOTER_INDEX) == 0 {
            return Err(SeriesError::CorruptedStream("missing footer index flag"));
        }
        let file_len = data.len() as u64;
        if header.index_offset < (SSP1_HEADER_LEN as u64) || header.index_offset > file_len {
            return Err(SeriesError::CorruptedStream("index_offset out of bounds"));
        }
        let index_end = header
            .index_offset
            .checked_add(header.index_byte_len as u64)
            .ok_or(SeriesError::Overflow)?;
        if index_end != file_len {
            return Err(SeriesError::CorruptedStream(
                "index_offset + index_byte_len != archive length",
            ));
        }

        let entry_len = SspHeader::directory_entry_len(header.channel_count)
            .ok_or(SeriesError::Overflow)?;
        let expected_index_len = entry_len
            .checked_mul(header.block_count as u64)
            .ok_or(SeriesError::Overflow)?;
        if expected_index_len != header.index_byte_len as u64 {
            return Err(SeriesError::CorruptedStream(
                "index_byte_len does not match block_count * entry_size",
            ));
        }

        let per_ch_min = (header.value_type.byte_width() as u64) + 4;
        let min_block_bytes = (MIN_BLOCK_PAYLOAD_HEADER as u64)
            .checked_add(
                (header.channel_count as u64)
                    .checked_mul(per_ch_min)
                    .ok_or(SeriesError::Overflow)?,
            )
            .ok_or(SeriesError::Overflow)?;

        let mut cursor = &data[(header.index_offset as usize)..];
        let mut blocks = Vec::with_capacity(header.block_count as usize);
        let mut expected_min_offset = SSP1_HEADER_LEN as u64;
        let mut sample_sum = 0u64;
        let mut monotonic = true;
        let mut prev_t_last: Option<i64> = None;

        for _ in 0..header.block_count {
            let (entry, rest) = BlockIndexEntry::decode_from(cursor, header.channel_count)?;
            cursor = rest;

            if entry.sample_count == 0 || entry.sample_count > MAX_BLOCK_SAMPLES {
                return Err(SeriesError::CorruptedStream("invalid block sample_count"));
            }
            if entry.t_first_ms > entry.t_last_ms {
                return Err(SeriesError::CorruptedStream(
                    "block t_first_ms > t_last_ms",
                ));
            }
            if (entry.byte_len as u64) < min_block_bytes {
                return Err(SeriesError::CorruptedStream("block byte_len too small"));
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

        Ok(Self {
            data,
            header,
            blocks,
            monotonic,
        })
    }

    /// Returns the validated 40-byte archive header.
    #[inline]
    pub const fn header(&self) -> &SspHeader {
        &self.header
    }

    /// Returns the parsed Block Directory entries.
    #[inline]
    pub fn blocks(&self) -> &[BlockIndexEntry] {
        &self.blocks
    }

    /// Returns `true` if block time ranges are monotonically non-decreasing (enabling `O(log B)` seeking).
    #[inline]
    pub const fn is_monotonic(&self) -> bool {
        self.monotonic
    }

    /// Verifies CRC-32C and full decodability of every block in the archive.
    pub fn verify(&self) -> Result<(), SeriesError> {
        for (idx, entry) in self.blocks.iter().enumerate() {
            let block_bytes = self.verified_block_slice(idx)?;
            match self.header.value_type {
                ValueType::F64 => {
                    let dec = BlockReader::decode_block_f64(block_bytes, self.header.channel_count)?;
                    if dec.timestamps.len() != entry.sample_count as usize {
                        return Err(SeriesError::CorruptedStream(
                            "decoded sample count mismatch",
                        ));
                    }
                }
                ValueType::F32 => {
                    let dec = BlockReader::decode_block_f32(block_bytes, self.header.channel_count)?;
                    if dec.timestamps.len() != entry.sample_count as usize {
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
            // Count t0 (64b) + dt0 (64b if n >= 2) + DoD payload bits.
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
                    .checked_add(first_width)
                    .and_then(|p| p.checked_add(4))
                    .ok_or(SeriesError::Overflow)?;
                if hdr_end > block.len() {
                    return Err(SeriesError::UnexpectedEof);
                }
                let bit_len_pos = pos + first_width;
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

    /// Decodes the entire archive as `f64` (fails with `InvalidValueType` if archive is `F32`).
    pub fn decode_all_f64(&self) -> Result<DecodedSeriesF64, SeriesError> {
        if self.header.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        // Cap pre-CRC initial capacity so unverified adversarial archives cannot trigger OOM.
        let init_cap = usize::try_from(self.header.total_samples.min(65_536))
            .unwrap_or(65_536)
            .min(65_536);
        let ch_count = self.header.channel_count as usize;
        let mut timestamps = Vec::with_capacity(init_cap);
        let mut channels: Vec<Vec<f64>> = (0..ch_count).map(|_| Vec::with_capacity(init_cap)).collect();

        for idx in 0..self.blocks.len() {
            let block_bytes = self.verified_block_slice(idx)?;
            let dec = BlockReader::decode_block_f64(block_bytes, self.header.channel_count)?;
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

    /// Decodes the entire archive as `f32` (fails with `InvalidValueType` if archive is `F64`).
    pub fn decode_all_f32(&self) -> Result<DecodedSeriesF32, SeriesError> {
        if self.header.value_type != ValueType::F32 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let init_cap = usize::try_from(self.header.total_samples.min(65_536))
            .unwrap_or(65_536)
            .min(65_536);
        let ch_count = self.header.channel_count as usize;
        let mut timestamps = Vec::with_capacity(init_cap);
        let mut channels: Vec<Vec<f32>> = (0..ch_count).map(|_| Vec::with_capacity(init_cap)).collect();

        for idx in 0..self.blocks.len() {
            let block_bytes = self.verified_block_slice(idx)?;
            let dec = BlockReader::decode_block_f32(block_bytes, self.header.channel_count)?;
            timestamps.extend_from_slice(&dec.timestamps);
            for (dst, src) in channels.iter_mut().zip(dec.channels.iter()) {
                dst.extend_from_slice(src);
            }
        }

        Ok(DecodedSeriesF32 {
            timestamps,
            channels,
        })
    }

    /// Seeks and decodes all `f64` rows with timestamps in inclusive `[t_start_ms, t_end_ms]`.
    ///
    /// Uses `O(log B)` binary search on monotonic archives so skipped blocks are never decoded.
    pub fn decode_range_f64(
        &self,
        t_start_ms: i64,
        t_end_ms: i64,
    ) -> Result<DecodedSeriesF64, SeriesError> {
        if self.header.value_type != ValueType::F64 {
            return Err(SeriesError::InvalidValueType(self.header.value_type as u8));
        }
        let ch_count = self.header.channel_count as usize;
        let mut timestamps = Vec::new();
        let mut channels: Vec<Vec<f64>> = (0..ch_count).map(|_| Vec::new()).collect();

        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok(DecodedSeriesF64 {
                timestamps,
                channels,
            });
        }

        for idx in self.overlapping_block_indices(t_start_ms, t_end_ms) {
            let entry = &self.blocks[idx];
            let block_bytes = self.verified_block_slice(idx)?;
            let dec = BlockReader::decode_block_f64(block_bytes, self.header.channel_count)?;

            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                timestamps.extend_from_slice(&dec.timestamps);
                for (dst, src) in channels.iter_mut().zip(dec.channels.iter()) {
                    dst.extend_from_slice(src);
                }
            } else {
                for (i, &t) in dec.timestamps.iter().enumerate() {
                    if t >= t_start_ms && t <= t_end_ms {
                        timestamps.push(t);
                        for c in 0..ch_count {
                            channels[c].push(dec.channels[c][i]);
                        }
                    }
                }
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
        let mut timestamps = Vec::new();
        let mut channels: Vec<Vec<f32>> = (0..ch_count).map(|_| Vec::new()).collect();

        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok(DecodedSeriesF32 {
                timestamps,
                channels,
            });
        }

        for idx in self.overlapping_block_indices(t_start_ms, t_end_ms) {
            let entry = &self.blocks[idx];
            let block_bytes = self.verified_block_slice(idx)?;
            let dec = BlockReader::decode_block_f32(block_bytes, self.header.channel_count)?;

            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                timestamps.extend_from_slice(&dec.timestamps);
                for (dst, src) in channels.iter_mut().zip(dec.channels.iter()) {
                    dst.extend_from_slice(src);
                }
            } else {
                for (i, &t) in dec.timestamps.iter().enumerate() {
                    if t >= t_start_ms && t <= t_end_ms {
                        timestamps.push(t);
                        for c in 0..ch_count {
                            channels[c].push(dec.channels[c][i]);
                        }
                    }
                }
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
        let mut timestamps = Vec::new();
        let mut values = Vec::new();
        if t_start_ms > t_end_ms || self.blocks.is_empty() {
            return Ok((timestamps, values));
        }

        for idx in self.overlapping_block_indices(t_start_ms, t_end_ms) {
            let entry = &self.blocks[idx];
            let block_bytes = self.verified_block_slice(idx)?;
            let (ts, vals) = BlockReader::decode_block_channel_as_f64(
                block_bytes,
                self.header.value_type,
                self.header.channel_count,
                channel,
            )?;
            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                timestamps.extend_from_slice(&ts);
                values.extend_from_slice(&vals);
            } else {
                for (t, v) in ts.into_iter().zip(vals) {
                    if t >= t_start_ms && t <= t_end_ms {
                        timestamps.push(t);
                        values.push(v);
                    }
                }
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

        let indices = self.overlapping_block_indices(t_start_ms, t_end_ms);
        if indices.is_empty() {
            return Ok(Vec::new());
        }

        let mut raw_bins = Vec::with_capacity(indices.len());
        for idx in indices {
            let entry = &self.blocks[idx];
            if entry.t_first_ms >= t_start_ms && entry.t_last_ms <= t_end_ms {
                // Zero-decode fast path directly from Block Directory!
                let (v_min, v_max) = entry.channel_minmax[channel];
                raw_bins.push(MinMaxBin {
                    t_start_ms: entry.t_first_ms,
                    t_end_ms: entry.t_last_ms,
                    v_min,
                    v_max,
                    sample_count: entry.sample_count as u64,
                });
            } else {
                // Partial boundary block: decode only this block & selected channel.
                let block_bytes = self.verified_block_slice(idx)?;
                let (ts, vals) = BlockReader::decode_block_channel_as_f64(
                    block_bytes,
                    self.header.value_type,
                    self.header.channel_count,
                    channel,
                )?;
                let mut t_lo = i64::MAX;
                let mut t_hi = i64::MIN;
                let mut v_min = f64::NAN;
                let mut v_max = f64::NAN;
                let mut has_val = false;
                let mut count = 0u64;
                for (t, v) in ts.into_iter().zip(vals) {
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

        // Merge `raw_bins` evenly into `target` output bins.
        let total = raw_bins.len();
        let mut merged = Vec::with_capacity(target);
        for b in 0..target {
            let start = (b * total) / target;
            let end = ((b + 1) * total) / target;
            if start >= end {
                continue;
            }
            let mut acc = raw_bins[start];
            for item in &raw_bins[(start + 1)..end] {
                acc = merge_bins(acc, *item);
            }
            merged.push(acc);
        }
        Ok(merged)
    }

    fn overlapping_block_indices(&self, t_start_ms: i64, t_end_ms: i64) -> Vec<usize> {
        if self.monotonic {
            // O(log B) binary search for first block with t_last_ms >= t_start_ms.
            let first = self
                .blocks
                .partition_point(|entry| entry.t_last_ms < t_start_ms);
            let mut out = Vec::new();
            for (idx, entry) in self.blocks.iter().enumerate().skip(first) {
                if entry.t_first_ms > t_end_ms {
                    break;
                }
                out.push(idx);
            }
            out
        } else {
            let mut out = Vec::new();
            for (idx, entry) in self.blocks.iter().enumerate() {
                if entry.t_last_ms >= t_start_ms && entry.t_first_ms <= t_end_ms {
                    out.push(idx);
                }
            }
            out
        }
    }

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
