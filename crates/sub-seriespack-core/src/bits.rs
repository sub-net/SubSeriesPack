//! Zero-allocation MSB-first bit I/O traits and high-throughput adapters.
//!
//! `SliceBitReader` uses a branchless 56-bit `u64::from_be_bytes` peek/refill strategy
//! indexed directly by `bits_read`, enabling single-instruction `(!peek).leading_zeros()`
//! prefix dispatch in DeXOR and Delta-of-Delta decoders with zero `unsafe`.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::error::SeriesError;

/// Trait for writing packed MSB-first bit sequences without requiring heap allocation.
pub trait BitWriter {
    /// Writes the lowest `count` bits of `value` in MSB-first order (`0 <= count <= 64`).
    fn write_bits(&mut self, value: u64, count: u8) -> Result<(), SeriesError>;

    /// Writes a single bit.
    #[inline(always)]
    fn write_bit(&mut self, bit: bool) -> Result<(), SeriesError> {
        self.write_bits(bit as u64, 1)
    }

    /// Pads any partial trailing byte with zero bits and flushes buffered bytes to the sink.
    fn flush(&mut self) -> Result<(), SeriesError>;

    /// Total number of payload bits written so far (excluding trailing flush padding).
    fn bits_written(&self) -> u64;
}

/// Trait for reading packed MSB-first bit sequences without requiring heap allocation.
pub trait BitReader {
    /// Reads `count` bits in MSB-first order into the lowest `count` bits of the returned `u64`
    /// (`0 <= count <= 64`).
    fn read_bits(&mut self, count: u8) -> Result<u64, SeriesError>;

    /// Reads a single bit.
    #[inline(always)]
    fn read_bit(&mut self) -> Result<bool, SeriesError> {
        Ok(self.read_bits(1)? != 0)
    }

    /// Number of payload bits read so far.
    fn bits_read(&self) -> u64;

    /// Number of remaining unread bits available in this reader.
    fn bits_remaining(&self) -> u64;
}

/// Left-align the low 0..=63 bits after emitting a complete word.
/// Splitting off one shift also clears an exactly aligned accumulator
/// without branching or shifting a u64 by 64.
#[inline(always)]
pub(crate) fn spill_bits(value: u64, spill: u8) -> u64 {
    debug_assert!(spill < 64);
    (value << 1) << (63 - spill)
}

#[cold]
#[inline(never)]
fn err_bit_count() -> SeriesError {
    SeriesError::CorruptedStream("bit count > 64")
}

#[cold]
#[inline(never)]
fn err_buffer_too_small() -> SeriesError {
    SeriesError::BufferTooSmall
}

#[cold]
#[inline(never)]
fn err_unexpected_eof() -> SeriesError {
    SeriesError::UnexpectedEof
}

/// Zero-allocation bit writer targeting a caller-provided mutable byte slice.
pub struct SliceBitWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    acc: u64,
    acc_bits: u8,
    pad_bits: u64,
}

impl<'a> SliceBitWriter<'a> {
    /// Creates a new `SliceBitWriter` over `buf`.
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            acc: 0,
            acc_bits: 0,
            pad_bits: 0,
        }
    }

    /// Number of complete bytes already committed to the underlying slice.
    /// Call [`BitWriter::flush`] before reading this for the final encoded byte length.
    #[inline]
    pub const fn bytes_written(&self) -> usize {
        self.pos
    }

    /// Returns the slice of bytes written so far (call [`BitWriter::flush`] first to include
    /// any partial trailing byte).
    #[inline]
    pub fn as_written(&self) -> &[u8] {
        &self.buf[..self.pos]
    }

    /// Flushes any partial byte and returns the total number of bytes written.
    #[inline]
    pub fn finish(mut self) -> Result<usize, SeriesError> {
        self.flush()?;
        Ok(self.pos)
    }

    #[inline(always)]
    fn emit_u64_be(&mut self, word: u64) -> Result<(), SeriesError> {
        let bytes = word.to_be_bytes();
        let Some(end) = self.pos.checked_add(8) else {
            return Err(err_buffer_too_small());
        };
        if end > self.buf.len() {
            return Err(err_buffer_too_small());
        }
        self.buf[self.pos..end].copy_from_slice(&bytes);
        self.pos = end;
        Ok(())
    }
}

impl BitWriter for SliceBitWriter<'_> {
    #[inline]
    fn write_bits(&mut self, value: u64, count: u8) -> Result<(), SeriesError> {
        if count == 0 {
            return Ok(());
        }
        if count > 64 {
            return Err(err_bit_count());
        }
        let masked = value & (u64::MAX >> (64 - count));
        let total = self.acc_bits + count;
        if total < 64 {
            self.acc |= masked << (64 - total);
            self.acc_bits = total;
        } else {
            let spill = total - 64;
            let word = self.acc | (masked >> spill);
            self.emit_u64_be(word)?;
            self.acc = spill_bits(masked, spill);
            self.acc_bits = spill;
        }
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> Result<(), SeriesError> {
        if self.acc_bits == 0 {
            return Ok(());
        }
        let nbytes = (self.acc_bits as usize).div_ceil(8);
        let Some(end) = self.pos.checked_add(nbytes) else {
            return Err(err_buffer_too_small());
        };
        if end > self.buf.len() {
            return Err(err_buffer_too_small());
        }
        let bytes = self.acc.to_be_bytes();
        self.buf[self.pos..end].copy_from_slice(&bytes[..nbytes]);
        self.pos = end;
        self.pad_bits += ((nbytes * 8) - (self.acc_bits as usize)) as u64;
        self.acc = 0;
        self.acc_bits = 0;
        Ok(())
    }

    #[inline]
    fn bits_written(&self) -> u64 {
        ((self.pos as u64) << 3) + (self.acc_bits as u64) - self.pad_bits
    }
}

/// Zero-allocation bit reader over an immutable byte slice with 56-bit `u64::from_be_bytes`
/// peek/refill acceleration.
pub struct SliceBitReader<'a> {
    buf: &'a [u8],
    acc: u64,
    acc_bits: u8,
    bits_read: u64,
    total_bits: u64,
}

impl<'a> SliceBitReader<'a> {
    /// Creates a new `SliceBitReader` covering all bits of `buf`.
    #[inline]
    pub fn new(buf: &'a [u8]) -> Self {
        let mut r = Self {
            buf,
            acc: 0,
            acc_bits: 0,
            bits_read: 0,
            total_bits: (buf.len() as u64).saturating_mul(8),
        };
        r.refill();
        r
    }

    /// Creates a new `SliceBitReader` bounded to `bit_len` valid bits within `buf`.
    #[inline]
    pub fn with_bit_len(buf: &'a [u8], bit_len: u64) -> Result<Self, SeriesError> {
        let max_bits = (buf.len() as u64)
            .checked_mul(8)
            .ok_or(SeriesError::Overflow)?;
        if bit_len > max_bits {
            return Err(SeriesError::UnexpectedEof);
        }
        let mut r = Self {
            buf,
            acc: 0,
            acc_bits: 0,
            bits_read: 0,
            total_bits: bit_len,
        };
        r.refill();
        Ok(r)
    }

    /// Reloads `acc` directly at the current `bits_read` bit position.
    ///
    /// Whenever at least 8 bytes remain from `bits_read >> 3`, this performs a single
    /// `u64::from_be_bytes` load and left-shift by `bits_read & 7`, guaranteeing
    /// `acc_bits >= 57` in branchless O(1) time.
    #[inline(always)]
    pub(crate) fn refill(&mut self) {
        let byte_idx = (self.bits_read >> 3) as usize;
        let bit_off = (self.bits_read & 7) as u32;
        if self.buf.len().saturating_sub(byte_idx) >= 8 {
            let s = &self.buf[byte_idx..byte_idx + 8];
            let word = u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
            self.acc = word << bit_off;
            self.acc_bits = (64 - bit_off) as u8;
        } else {
            self.refill_tail(byte_idx, bit_off);
        }
    }

    #[cold]
    fn refill_tail(&mut self, byte_idx: usize, bit_off: u32) {
        let mut word = 0u64;
        let rem = self.buf.len().saturating_sub(byte_idx);
        let mut i = 0usize;
        while i < rem {
            word |= (self.buf[byte_idx + i] as u64) << (56 - (i * 8));
            i += 1;
        }
        let avail_bits = (rem * 8).saturating_sub(bit_off as usize);
        self.acc = word << bit_off;
        self.acc_bits = avail_bits as u8;
    }

    /// Returns the number of currently buffered valid bits in `acc` (`0..=64`).
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn acc_bits(&self) -> u8 {
        self.acc_bits
    }

    /// Ensures `acc` holds at least `min_bits` valid bits (up to 56) whenever enough bits
    /// remain in the buffer, then returns the MSB-aligned `u64` peek window.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn peek_u64(&mut self, min_bits: u8) -> u64 {
        if self.acc_bits < min_bits {
            self.refill();
        }
        self.acc
    }

    /// Try four independent fixed-width `10` reuse codes. All
    /// offsets are known before the first load, so the four reads do not
    /// serialize through the bit accumulator. On a miss nothing is consumed.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn read_reuse_four(&mut self, width: u8) -> Option<[u64; 4]> {
        // A 64-bit load at any byte offset has at least 57 usable bits.
        if !(3..=57).contains(&width) || self.bits_remaining() < 4 * u64::from(width) {
            return None;
        }
        let bit = (self.bits_read & 7) as usize;
        let step = usize::from(width);
        let start = (self.bits_read >> 3) as usize;
        let bytes = self.buf.get(start..start + ((bit + 3 * step) >> 3) + 8)?;
        let load = |offset: usize| {
            let b = offset >> 3;
            u64::from_be_bytes(bytes[b..b + 8].try_into().unwrap()) << (offset & 7)
        };
        let codes = [
            load(bit),
            load(bit + step),
            load(bit + 2 * step),
            load(bit + 3 * step),
        ];
        let tags = codes.iter().fold(0, |diff, &c| diff | (c ^ (1 << 63)));
        if tags >> 62 != 0 {
            return None;
        }
        self.bits_read += 4 * u64::from(width);
        self.acc_bits = 0;
        self.acc = 0;
        Some(codes.map(|v| (v << 2) >> (66 - width)))
    }

    /// Returns the total valid bit length configured for this reader.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn total_bits(&self) -> u64 {
        self.total_bits
    }

    /// Consumes `count` (`1..=56`) bits that were already peeked from [`Self::peek_u64`],
    /// returning `Err(UnexpectedEof)` if consuming would pass `total_bits`.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn consume(&mut self, count: u8) -> Result<(), SeriesError> {
        let next_read = self.bits_read + (count as u64);
        if next_read > self.total_bits {
            return Err(err_unexpected_eof());
        }
        self.bits_read = next_read;
        if count == 64 {
            self.acc = 0;
            self.acc_bits = 0;
        } else {
            self.acc <<= count;
            self.acc_bits = self.acc_bits.saturating_sub(count);
        }
        Ok(())
    }

    /// Fast unchecked-EOF consume for hot loops that guarantee `count <= self.acc_bits` and
    /// `self.bits_read + count <= self.total_bits` (verified via [`Self::check_eof`] or
    /// `count < 64`). Pure safe Rust; zero panics.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn consume_buffered(&mut self, count: u8) {
        self.bits_read += count as u64;
        self.acc <<= count;
        self.acc_bits -= count;
    }

    /// Verifies that `bits_read` has not exceeded `total_bits`.
    #[cfg(feature = "alloc")]
    #[inline(always)]
    pub(crate) fn check_eof(&self) -> Result<(), SeriesError> {
        if self.bits_read > self.total_bits {
            Err(err_unexpected_eof())
        } else {
            Ok(())
        }
    }
}

impl BitReader for SliceBitReader<'_> {
    #[inline(always)]
    fn read_bits(&mut self, count: u8) -> Result<u64, SeriesError> {
        if count == 0 {
            return Ok(0);
        }
        if count > 64 {
            return Err(err_bit_count());
        }
        let need = count as u64;
        if need > self.total_bits.saturating_sub(self.bits_read) {
            return Err(err_unexpected_eof());
        }
        if self.acc_bits < count {
            self.refill();
        }
        if self.acc_bits >= count {
            let val = self.acc >> (64 - count);
            self.bits_read += need;
            if count == 64 {
                self.acc = 0;
                self.acc_bits = 0;
            } else {
                self.acc <<= count;
                self.acc_bits -= count;
            }
            return Ok(val);
        }

        // Only reachable when `count > 56` and `bit_off != 0` (split across two 64-bit refills).
        self.read_bits_split(count)
    }

    #[inline(always)]
    fn read_bit(&mut self) -> Result<bool, SeriesError> {
        if self.bits_read >= self.total_bits {
            return Err(err_unexpected_eof());
        }
        if self.acc_bits == 0 {
            self.refill();
            if self.acc_bits == 0 {
                return Err(err_unexpected_eof());
            }
        }
        self.bits_read += 1;
        let bit = (self.acc >> 63) != 0;
        self.acc <<= 1;
        self.acc_bits -= 1;
        Ok(bit)
    }

    #[inline]
    fn bits_read(&self) -> u64 {
        self.bits_read
    }

    #[inline]
    fn bits_remaining(&self) -> u64 {
        self.total_bits.saturating_sub(self.bits_read)
    }
}

impl SliceBitReader<'_> {
    #[cold]
    fn read_bits_split(&mut self, count: u8) -> Result<u64, SeriesError> {
        let first_bits = self.acc_bits;
        let rem_bits = count - first_bits;
        let high = if first_bits == 0 {
            0
        } else {
            self.acc >> (64 - first_bits)
        };
        self.bits_read += first_bits as u64;
        self.acc = 0;
        self.acc_bits = 0;
        self.refill();
        if self.acc_bits < rem_bits {
            return Err(err_unexpected_eof());
        }
        let low = self.acc >> (64 - rem_bits);
        self.bits_read += rem_bits as u64;
        if rem_bits == 64 {
            self.acc = 0;
            self.acc_bits = 0;
        } else {
            self.acc <<= rem_bits;
            self.acc_bits -= rem_bits;
        }
        if first_bits == 0 {
            Ok(low)
        } else {
            Ok((high << rem_bits) | low)
        }
    }
}

/// Heap-backed MSB-first bit writer (available under the `alloc` feature).
#[cfg(feature = "alloc")]
#[derive(Debug, Default, Clone)]
pub struct VecBitWriter {
    buf: Vec<u8>,
    acc: u64,
    acc_bits: u8,
    pad_bits: u64,
}

#[cfg(feature = "alloc")]
impl VecBitWriter {
    /// Creates an empty `VecBitWriter`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            acc_bits: 0,
            pad_bits: 0,
        }
    }

    /// Creates a `VecBitWriter` with preallocated byte capacity.
    #[inline]
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
            acc: 0,
            acc_bits: 0,
            pad_bits: 0,
        }
    }

    /// Clears the writer while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.acc_bits = 0;
        self.pad_bits = 0;
    }

    /// Flushes and returns the encoded byte vector.
    #[inline]
    pub fn finish(mut self) -> Vec<u8> {
        let _ = self.flush();
        self.buf
    }

    /// Borrows the flushed byte buffer.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    /// Infallible hot-path bit writer for crate-internal codecs where the caller guarantees
    /// `1 <= count <= 64` and all upper `64 - count` bits of `value` are already zero.
    #[inline(always)]
    pub(crate) fn write_bits_masked(&mut self, value: u64, count: u8) {
        debug_assert!((1..=64).contains(&count));
        debug_assert!(count == 64 || (value >> count) == 0);
        let total = self.acc_bits + count;
        if total < 64 {
            self.acc |= value << (64 - total);
            self.acc_bits = total;
        } else {
            let spill = total - 64;
            let word = self.acc | (value >> spill);
            self.buf.extend_from_slice(&word.to_be_bytes());
            self.acc = spill_bits(value, spill);
            self.acc_bits = spill;
        }
    }
}

#[cfg(feature = "alloc")]
impl BitWriter for VecBitWriter {
    #[inline(always)]
    fn write_bits(&mut self, value: u64, count: u8) -> Result<(), SeriesError> {
        if count == 0 {
            return Ok(());
        }
        if count > 64 {
            return Err(err_bit_count());
        }
        let masked = value & (u64::MAX >> (64 - count));
        self.write_bits_masked(masked, count);
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> Result<(), SeriesError> {
        if self.acc_bits == 0 {
            return Ok(());
        }
        let nbytes = (self.acc_bits as usize).div_ceil(8);
        let bytes = self.acc.to_be_bytes();
        self.buf.extend_from_slice(&bytes[..nbytes]);
        self.pad_bits += ((nbytes * 8) - (self.acc_bits as usize)) as u64;
        self.acc = 0;
        self.acc_bits = 0;
        Ok(())
    }

    #[inline]
    fn bits_written(&self) -> u64 {
        ((self.buf.len() as u64) << 3) + (self.acc_bits as u64) - self.pad_bits
    }
}
