//! Zero-`alloc` `O(1)`-SRAM streaming DeXOR + DoD encoders and decoders for MCUs and firmware.
//!
//! All four streaming structs (`DeXorEncoderF64`, `DeXorDecoderF64`, `DeXorEncoderF32`,
//! `DeXorDecoderF32`) are `Copy + Clone`, perform zero heap allocations, zero recursion,
//! and are compile-time verified to fit within `<= 128 bytes` of SRAM.

use crate::bits::{BitReader, BitWriter};
use crate::dexor::{DeXorValueStateF32, DeXorValueStateF64};
use crate::error::SeriesError;
use crate::timestamp::{decode_dod_or_eof, encode_dod, encode_dod_eof};

/// Streaming `O(1)`-SRAM encoder for `(timestamp_ms: i64, value: f64)` samples.
#[derive(Debug, Clone, Copy)]
pub struct DeXorEncoderF64 {
    val_state: DeXorValueStateF64,
    prev_ts: i64,
    prev_delta: i64,
    count: u64,
    finished: bool,
}

/// Streaming `O(1)`-SRAM decoder for `(timestamp_ms: i64, value: f64)` samples.
#[derive(Debug, Clone, Copy)]
pub struct DeXorDecoderF64 {
    val_state: DeXorValueStateF64,
    prev_ts: i64,
    prev_delta: i64,
    count: u64,
    done: bool,
}

/// Streaming `O(1)`-SRAM encoder for `(timestamp_ms: i64, value: f32)` samples.
#[derive(Debug, Clone, Copy)]
pub struct DeXorEncoderF32 {
    val_state: DeXorValueStateF32,
    prev_ts: i64,
    prev_delta: i64,
    count: u64,
    finished: bool,
}

/// Streaming `O(1)`-SRAM decoder for `(timestamp_ms: i64, value: f32)` samples.
#[derive(Debug, Clone, Copy)]
pub struct DeXorDecoderF32 {
    val_state: DeXorValueStateF32,
    prev_ts: i64,
    prev_delta: i64,
    count: u64,
    done: bool,
}

// Compile-time O(1) SRAM footprint assertions (Section 5.1 gate).
const _: () = assert!(core::mem::size_of::<DeXorEncoderF64>() <= 128);
const _: () = assert!(core::mem::size_of::<DeXorDecoderF64>() <= 128);
const _: () = assert!(core::mem::size_of::<DeXorEncoderF32>() <= 128);
const _: () = assert!(core::mem::size_of::<DeXorDecoderF32>() <= 128);

impl DeXorEncoderF64 {
    /// Creates a new `f64` streaming encoder with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            val_state: DeXorValueStateF64::new(),
            prev_ts: 0,
            prev_delta: 0,
            count: 0,
            finished: false,
        }
    }

    /// Number of samples pushed so far.
    #[inline]
    pub const fn sample_count(&self) -> u64 {
        self.count
    }

    /// Encodes a single `(ts_ms, val)` sample into `out`.
    #[inline]
    pub fn push<W: BitWriter>(
        &mut self,
        ts_ms: i64,
        val: f64,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        if self.finished {
            return Err(SeriesError::AlreadyFinished);
        }
        match self.count {
            0 => {
                // Present flag `1`, raw t0 (64b), raw v0 (64b).
                out.write_bit(true)?;
                out.write_bits(ts_ms as u64, 64)?;
                let bits = val.to_bits();
                out.write_bits(bits, 64)?;
                self.val_state.init_first_encoder(bits);
                self.prev_ts = ts_ms;
                self.count = 1;
            }
            1 => {
                // Present flag `1`, raw dt0 (64b wrapping delta), DeXOR v1.
                out.write_bit(true)?;
                let dt0 = ts_ms.wrapping_sub(self.prev_ts);
                out.write_bits(dt0 as u64, 64)?;
                self.val_state.encode_next(val, out)?;
                self.prev_ts = ts_ms;
                self.prev_delta = dt0;
                self.count = 2;
            }
            _ => {
                let delta = ts_ms.wrapping_sub(self.prev_ts);
                let dod = delta.wrapping_sub(self.prev_delta);
                encode_dod(dod, out)?;
                self.val_state.encode_next(val, out)?;
                self.prev_ts = ts_ms;
                self.prev_delta = delta;
                self.count += 1;
            }
        }
        Ok(())
    }

    /// Writes the self-delimiting end-of-stream marker and flushes `out` to a byte boundary.
    #[inline]
    pub fn finish<W: BitWriter>(&mut self, out: &mut W) -> Result<(), SeriesError> {
        if self.finished {
            return Err(SeriesError::AlreadyFinished);
        }
        self.finished = true;
        match self.count {
            0 | 1 => out.write_bit(false)?,
            _ => encode_dod_eof(out)?,
        }
        out.flush()
    }
}

impl Default for DeXorEncoderF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DeXorDecoderF64 {
    /// Creates a new `f64` streaming decoder with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            val_state: DeXorValueStateF64::new(),
            prev_ts: 0,
            prev_delta: 0,
            count: 0,
            done: false,
        }
    }

    /// Number of samples decoded so far.
    #[inline]
    pub const fn sample_count(&self) -> u64 {
        self.count
    }

    /// Decodes the next `(ts_ms, val)` sample from `inp`, returning `Ok(None)` at the
    /// end-of-stream marker written by [`DeXorEncoderF64::finish`].
    #[inline]
    pub fn next<R: BitReader>(&mut self, inp: &mut R) -> Result<Option<(i64, f64)>, SeriesError> {
        if self.done {
            return Ok(None);
        }
        match self.count {
            0 => {
                if !inp.read_bit()? {
                    self.done = true;
                    return Ok(None);
                }
                let ts = inp.read_bits(64)? as i64;
                let bits = inp.read_bits(64)?;
                self.val_state.init_first(bits);
                self.prev_ts = ts;
                self.count = 1;
                Ok(Some((ts, f64::from_bits(bits))))
            }
            1 => {
                if !inp.read_bit()? {
                    self.done = true;
                    return Ok(None);
                }
                let dt0 = inp.read_bits(64)? as i64;
                let ts = self.prev_ts.wrapping_add(dt0);
                let val = self.val_state.decode_next(inp)?;
                self.prev_ts = ts;
                self.prev_delta = dt0;
                self.count = 2;
                Ok(Some((ts, val)))
            }
            _ => {
                let Some(dod) = decode_dod_or_eof(inp)? else {
                    self.done = true;
                    return Ok(None);
                };
                let delta = self.prev_delta.wrapping_add(dod);
                let ts = self.prev_ts.wrapping_add(delta);
                let val = self.val_state.decode_next(inp)?;
                self.prev_ts = ts;
                self.prev_delta = delta;
                self.count += 1;
                Ok(Some((ts, val)))
            }
        }
    }
}

impl Default for DeXorDecoderF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DeXorEncoderF32 {
    /// Creates a new `f32` streaming encoder with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            val_state: DeXorValueStateF32::new(),
            prev_ts: 0,
            prev_delta: 0,
            count: 0,
            finished: false,
        }
    }

    /// Number of samples pushed so far.
    #[inline]
    pub const fn sample_count(&self) -> u64 {
        self.count
    }

    /// Encodes a single `(ts_ms, val)` sample into `out`.
    #[inline]
    pub fn push<W: BitWriter>(
        &mut self,
        ts_ms: i64,
        val: f32,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        if self.finished {
            return Err(SeriesError::AlreadyFinished);
        }
        match self.count {
            0 => {
                out.write_bit(true)?;
                out.write_bits(ts_ms as u64, 64)?;
                let bits = val.to_bits();
                out.write_bits(bits as u64, 32)?;
                self.val_state.init_first(bits);
                self.prev_ts = ts_ms;
                self.count = 1;
            }
            1 => {
                out.write_bit(true)?;
                let dt0 = ts_ms.wrapping_sub(self.prev_ts);
                out.write_bits(dt0 as u64, 64)?;
                self.val_state.encode_next(val, out)?;
                self.prev_ts = ts_ms;
                self.prev_delta = dt0;
                self.count = 2;
            }
            _ => {
                let delta = ts_ms.wrapping_sub(self.prev_ts);
                let dod = delta.wrapping_sub(self.prev_delta);
                encode_dod(dod, out)?;
                self.val_state.encode_next(val, out)?;
                self.prev_ts = ts_ms;
                self.prev_delta = delta;
                self.count += 1;
            }
        }
        Ok(())
    }

    /// Writes the self-delimiting end-of-stream marker and flushes `out` to a byte boundary.
    #[inline]
    pub fn finish<W: BitWriter>(&mut self, out: &mut W) -> Result<(), SeriesError> {
        if self.finished {
            return Err(SeriesError::AlreadyFinished);
        }
        self.finished = true;
        match self.count {
            0 | 1 => out.write_bit(false)?,
            _ => encode_dod_eof(out)?,
        }
        out.flush()
    }
}

impl Default for DeXorEncoderF32 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DeXorDecoderF32 {
    /// Creates a new `f32` streaming decoder with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            val_state: DeXorValueStateF32::new(),
            prev_ts: 0,
            prev_delta: 0,
            count: 0,
            done: false,
        }
    }

    /// Number of samples decoded so far.
    #[inline]
    pub const fn sample_count(&self) -> u64 {
        self.count
    }

    /// Decodes the next `(ts_ms, val)` sample from `inp`, returning `Ok(None)` at EOF.
    #[inline]
    pub fn next<R: BitReader>(&mut self, inp: &mut R) -> Result<Option<(i64, f32)>, SeriesError> {
        if self.done {
            return Ok(None);
        }
        match self.count {
            0 => {
                if !inp.read_bit()? {
                    self.done = true;
                    return Ok(None);
                }
                let ts = inp.read_bits(64)? as i64;
                let bits = inp.read_bits(32)? as u32;
                self.val_state.init_first(bits);
                self.prev_ts = ts;
                self.count = 1;
                Ok(Some((ts, f32::from_bits(bits))))
            }
            1 => {
                if !inp.read_bit()? {
                    self.done = true;
                    return Ok(None);
                }
                let dt0 = inp.read_bits(64)? as i64;
                let ts = self.prev_ts.wrapping_add(dt0);
                let val = self.val_state.decode_next(inp)?;
                self.prev_ts = ts;
                self.prev_delta = dt0;
                self.count = 2;
                Ok(Some((ts, val)))
            }
            _ => {
                let Some(dod) = decode_dod_or_eof(inp)? else {
                    self.done = true;
                    return Ok(None);
                };
                let delta = self.prev_delta.wrapping_add(dod);
                let ts = self.prev_ts.wrapping_add(delta);
                let val = self.val_state.decode_next(inp)?;
                self.prev_ts = ts;
                self.prev_delta = delta;
                self.count += 1;
                Ok(Some((ts, val)))
            }
        }
    }
}

impl Default for DeXorDecoderF32 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// FFI-friendly fixed-buffer streaming encoder combining [`DeXorEncoderF64`] and an internal
/// byte-slice cursor (`O(1)` stack/static state, zero heap allocation).
///
/// Useful for C/C++ firmware wrappers that pass an output pointer + capacity once at `init`.
#[derive(Debug, Clone, Copy)]
pub struct FixedBufStreamStateF64 {
    encoder: DeXorEncoderF64,
    pos: usize,
    acc: u64,
    acc_bits: u8,
    total_bits: u64,
}

impl FixedBufStreamStateF64 {
    /// Creates a new fixed-buffer stream encoder state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            encoder: DeXorEncoderF64::new(),
            pos: 0,
            acc: 0,
            acc_bits: 0,
            total_bits: 0,
        }
    }

    /// Number of samples pushed so far.
    #[inline]
    pub const fn sample_count(&self) -> u64 {
        self.encoder.sample_count()
    }

    /// Number of flushed bytes written to the external buffer so far.
    #[inline]
    pub const fn bytes_written(&self) -> usize {
        self.pos
    }

    /// Number of payload bits written so far.
    #[inline]
    pub const fn bits_written(&self) -> u64 {
        self.total_bits
    }

    /// Pushes one sample into `out_buf` without allocating.
    #[inline]
    pub fn push(&mut self, ts_ms: i64, val: f64, out_buf: &mut [u8]) -> Result<(), SeriesError> {
        let mut cursor = ExternalSliceBitWriter {
            buf: out_buf,
            pos: &mut self.pos,
            acc: &mut self.acc,
            acc_bits: &mut self.acc_bits,
            total_bits: &mut self.total_bits,
        };
        self.encoder.push(ts_ms, val, &mut cursor)
    }

    /// Finishes and flushes into `out_buf`, returning total bytes written.
    #[inline]
    pub fn finish(&mut self, out_buf: &mut [u8]) -> Result<usize, SeriesError> {
        let mut cursor = ExternalSliceBitWriter {
            buf: out_buf,
            pos: &mut self.pos,
            acc: &mut self.acc,
            acc_bits: &mut self.acc_bits,
            total_bits: &mut self.total_bits,
        };
        self.encoder.finish(&mut cursor)?;
        Ok(self.pos)
    }
}

impl Default for FixedBufStreamStateF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// FFI-friendly fixed-buffer streaming decoder combining [`DeXorDecoderF64`] and an internal
/// byte-slice read cursor (`O(1)` stack/static state, zero heap allocation).
#[derive(Debug, Clone, Copy)]
pub struct FixedBufDecodeStateF64 {
    decoder: DeXorDecoderF64,
    byte_pos: usize,
    acc: u64,
    acc_bits: u8,
    bits_read: u64,
}

impl FixedBufDecodeStateF64 {
    /// Creates a new fixed-buffer stream decoder state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            decoder: DeXorDecoderF64::new(),
            byte_pos: 0,
            acc: 0,
            acc_bits: 0,
            bits_read: 0,
        }
    }

    /// Number of samples decoded so far.
    #[inline]
    pub const fn sample_count(&self) -> u64 {
        self.decoder.sample_count()
    }

    /// Decodes the next `(ts_ms, val)` sample from `in_buf`.
    #[inline]
    pub fn next(&mut self, in_buf: &[u8]) -> Result<Option<(i64, f64)>, SeriesError> {
        let mut cursor = ExternalSliceBitReader {
            buf: in_buf,
            byte_pos: &mut self.byte_pos,
            acc: &mut self.acc,
            acc_bits: &mut self.acc_bits,
            bits_read: &mut self.bits_read,
            total_bits: (in_buf.len() as u64).saturating_mul(8),
        };
        self.decoder.next(&mut cursor)
    }
}

impl Default for FixedBufDecodeStateF64 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

struct ExternalSliceBitWriter<'a, 'b> {
    buf: &'a mut [u8],
    pos: &'b mut usize,
    acc: &'b mut u64,
    acc_bits: &'b mut u8,
    total_bits: &'b mut u64,
}

impl BitWriter for ExternalSliceBitWriter<'_, '_> {
    #[inline]
    fn write_bits(&mut self, value: u64, count: u8) -> Result<(), SeriesError> {
        if count == 0 {
            return Ok(());
        }
        if count > 64 {
            return Err(SeriesError::CorruptedStream("bit count > 64"));
        }
        let masked = if count == 64 {
            value
        } else {
            value & ((1u64 << count) - 1)
        };
        let total = *self.acc_bits + count;
        if total < 64 {
            *self.acc |= masked << (64 - total);
            *self.acc_bits = total;
        } else {
            let spill = total - 64;
            let word = *self.acc | (masked >> spill);
            let end = self.pos.checked_add(8).ok_or(SeriesError::BufferTooSmall)?;
            if end > self.buf.len() {
                return Err(SeriesError::BufferTooSmall);
            }
            self.buf[*self.pos..end].copy_from_slice(&word.to_be_bytes());
            *self.pos = end;
            if spill == 0 {
                *self.acc = 0;
                *self.acc_bits = 0;
            } else {
                *self.acc = masked << (64 - spill);
                *self.acc_bits = spill;
            }
        }
        *self.total_bits = self
            .total_bits
            .checked_add(count as u64)
            .ok_or(SeriesError::Overflow)?;
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> Result<(), SeriesError> {
        if *self.acc_bits == 0 {
            return Ok(());
        }
        let nbytes = (*self.acc_bits as usize).div_ceil(8);
        let end = self
            .pos
            .checked_add(nbytes)
            .ok_or(SeriesError::BufferTooSmall)?;
        if end > self.buf.len() {
            return Err(SeriesError::BufferTooSmall);
        }
        let bytes = self.acc.to_be_bytes();
        self.buf[*self.pos..end].copy_from_slice(&bytes[..nbytes]);
        *self.pos = end;
        *self.acc = 0;
        *self.acc_bits = 0;
        Ok(())
    }

    #[inline]
    fn bits_written(&self) -> u64 {
        *self.total_bits
    }
}

struct ExternalSliceBitReader<'a, 'b> {
    buf: &'a [u8],
    byte_pos: &'b mut usize,
    acc: &'b mut u64,
    acc_bits: &'b mut u8,
    bits_read: &'b mut u64,
    total_bits: u64,
}

impl ExternalSliceBitReader<'_, '_> {
    #[inline(always)]
    fn refill(&mut self) {
        while *self.acc_bits <= 56 && *self.byte_pos < self.buf.len() {
            let b = self.buf[*self.byte_pos] as u64;
            *self.acc |= b << (56 - *self.acc_bits);
            *self.acc_bits += 8;
            *self.byte_pos += 1;
        }
    }
}

impl BitReader for ExternalSliceBitReader<'_, '_> {
    #[inline]
    fn read_bits(&mut self, count: u8) -> Result<u64, SeriesError> {
        if count == 0 {
            return Ok(0);
        }
        if count > 64 {
            return Err(SeriesError::CorruptedStream("bit count > 64"));
        }
        let need = count as u64;
        if need > self.total_bits.saturating_sub(*self.bits_read) {
            return Err(SeriesError::UnexpectedEof);
        }
        *self.bits_read += need;

        if *self.acc_bits >= count {
            let val = *self.acc >> (64 - count);
            if count == 64 {
                *self.acc = 0;
                *self.acc_bits = 0;
            } else {
                *self.acc <<= count;
                *self.acc_bits -= count;
            }
            return Ok(val);
        }

        if *self.acc_bits == 0 {
            self.refill();
            if *self.acc_bits >= count {
                let val = *self.acc >> (64 - count);
                if count == 64 {
                    *self.acc = 0;
                    *self.acc_bits = 0;
                } else {
                    *self.acc <<= count;
                    *self.acc_bits -= count;
                }
                return Ok(val);
            }
        }

        let first_bits = *self.acc_bits;
        let rem_bits = count - first_bits;
        let high = if first_bits == 0 {
            0
        } else {
            *self.acc >> (64 - first_bits)
        };
        *self.acc = 0;
        *self.acc_bits = 0;
        self.refill();
        if *self.acc_bits < rem_bits {
            return Err(SeriesError::UnexpectedEof);
        }
        let low = *self.acc >> (64 - rem_bits);
        if rem_bits == 64 {
            *self.acc = 0;
            *self.acc_bits = 0;
        } else {
            *self.acc <<= rem_bits;
            *self.acc_bits -= rem_bits;
        }
        if first_bits == 0 {
            Ok(low)
        } else {
            Ok((high << rem_bits) | low)
        }
    }

    #[inline(always)]
    fn read_bit(&mut self) -> Result<bool, SeriesError> {
        if *self.bits_read >= self.total_bits {
            return Err(SeriesError::UnexpectedEof);
        }
        if *self.acc_bits == 0 {
            self.refill();
            if *self.acc_bits == 0 {
                return Err(SeriesError::UnexpectedEof);
            }
        }
        *self.bits_read += 1;
        let bit = (*self.acc >> 63) != 0;
        *self.acc <<= 1;
        *self.acc_bits -= 1;
        Ok(bit)
    }

    #[inline]
    fn bits_read(&self) -> u64 {
        *self.bits_read
    }

    #[inline]
    fn bits_remaining(&self) -> u64 {
        self.total_bits.saturating_sub(*self.bits_read)
    }
}
