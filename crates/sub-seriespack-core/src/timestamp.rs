//! Gorilla-style Delta-of-Delta (DoD) codec for `i64` UTC millisecond timestamps.
//!
//! All arithmetic wraps modulo `2^64` so arbitrary `i64` jumps (including `i64::MIN <-> i64::MAX`,
//! negative deltas, out-of-order samples, and multi-day outages) round-trip losslessly without
//! signed overflow.

#[cfg(feature = "alloc")]
use crate::bits::SliceBitReader;
use crate::bits::{BitReader, BitWriter};
use crate::error::SeriesError;

/// ZigZag maps signed `i64` bijectively to unsigned `u64` (small magnitudes -> small integers).
#[inline(always)]
pub const fn zigzag_encode_i64(v: i64) -> u64 {
    ((v as u64) << 1) ^ ((v >> 63) as u64)
}

/// Inverse of [`zigzag_encode_i64`].
#[inline(always)]
pub const fn zigzag_decode_i64(u: u64) -> i64 {
    ((u >> 1) ^ 0u64.wrapping_sub(u & 1)) as i64
}

/// Encodes a single delta-of-delta value `dod` using compact prefix buckets:
/// - `D == 0`: `0` (1 bit)
/// - `D in -63..=64`: `10` + 7 bits
/// - `D in -255..=256`: `110` + 9 bits
/// - `D in -2047..=2048`: `1110` + 12 bits
/// - Else: `1111` + 6-bit `(bit_len - 12)` (`1..=52` -> `13..=64` bits) + `bit_len` bits of `zigzag(D)`
///
/// The `1111_000000` code (`k = 0`) is reserved as the streaming end-of-stream sentinel.
#[inline(always)]
pub fn encode_dod<W: BitWriter>(dod: i64, out: &mut W) -> Result<(), SeriesError> {
    if dod == 0 {
        out.write_bits(0, 1)
    } else if (-63..=64).contains(&dod) {
        let payload = (dod + 63) as u64;
        out.write_bits((0b10u64 << 7) | payload, 9)
    } else if (-255..=256).contains(&dod) {
        let payload = (dod + 255) as u64;
        out.write_bits((0b110u64 << 9) | payload, 12)
    } else if (-2047..=2048).contains(&dod) {
        let payload = (dod + 2047) as u64;
        out.write_bits((0b1110u64 << 12) | payload, 16)
    } else {
        let zz = zigzag_encode_i64(dod);
        // For `dod == -2048`, `zz == 4095` (12 bits); clamp to `>= 13` so `(bit_len - 12) >= 1`
        // and never collides with the reserved `1111_000000` streaming EOF sentinel.
        let bit_len = ((64 - zz.leading_zeros()) as u8).max(13);
        let tag = (0b1111u64 << 6) | ((bit_len - 12) as u64);
        if bit_len <= 54 {
            out.write_bits((tag << bit_len) | zz, 10 + bit_len)
        } else {
            out.write_bits(tag, 10)?;
            out.write_bits(zz, bit_len)
        }
    }
}

/// Writes the streaming end-of-stream sentinel in the DoD escape namespace (`1111_000000`).
#[inline]
pub fn encode_dod_eof<W: BitWriter>(out: &mut W) -> Result<(), SeriesError> {
    out.write_bits(0b1111_000000u64, 10)
}

/// Decodes one DoD value from any [`BitReader`], returning `Ok(None)` if the streaming EOF
/// sentinel (`1111_000000`) is encountered.
#[inline]
pub fn decode_dod_or_eof<R: BitReader>(inp: &mut R) -> Result<Option<i64>, SeriesError> {
    if !inp.read_bit()? {
        return Ok(Some(0));
    }
    if !inp.read_bit()? {
        let payload = inp.read_bits(7)? as i64;
        return Ok(Some(payload - 63));
    }
    if !inp.read_bit()? {
        let payload = inp.read_bits(9)? as i64;
        return Ok(Some(payload - 255));
    }
    if !inp.read_bit()? {
        let payload = inp.read_bits(12)? as i64;
        return Ok(Some(payload - 2047));
    }
    let code = inp.read_bits(6)? as u8;
    if code == 0 {
        return Ok(None);
    }
    if code > 52 {
        return Err(SeriesError::CorruptedStream(
            "invalid DoD escape bit length",
        ));
    }
    let bit_len = code + 12;
    let zz = inp.read_bits(bit_len)?;
    Ok(Some(zigzag_decode_i64(zz)))
}

/// Decodes one DoD value where EOF is not expected (fixed-count block payloads).
#[inline]
pub fn decode_dod<R: BitReader>(inp: &mut R) -> Result<i64, SeriesError> {
    match decode_dod_or_eof(inp)? {
        Some(v) => Ok(v),
        None => Err(SeriesError::CorruptedStream("unexpected DoD EOF sentinel")),
    }
}

/// Cold escape path for `decode_dod_slice_fast` when 4+ leading ones (`1111` escape code).
#[cfg(feature = "alloc")]
#[cold]
fn decode_dod_escape_fast(inp: &mut SliceBitReader<'_>, peek: u64) -> Result<i64, SeriesError> {
    inp.consume(10)?;
    let code = ((peek >> 54) & 0x3F) as u8;
    if code == 0 {
        return Err(SeriesError::CorruptedStream("unexpected DoD EOF sentinel"));
    }
    if code > 52 {
        return Err(SeriesError::CorruptedStream(
            "invalid DoD escape bit length",
        ));
    }
    let bit_len = code + 12;
    let zz = inp.read_bits(bit_len)?;
    Ok(zigzag_decode_i64(zz))
}

#[cfg(feature = "alloc")]
#[cold]
#[inline(never)]
fn err_dod_eof() -> SeriesError {
    SeriesError::UnexpectedEof
}

/// Burst-decodes `count` DoD timestamps directly into `dst[..count]` starting from
/// `(prev_ts, prev_delta)`.
///
/// Consecutive `0` bits (`D == 0`, constant cadence) are burst-decoded via
/// `peek.leading_zeros()` into a tight arithmetic-progression fill loop with a single
/// bit-reader advance per burst; non-zero DoD buckets decode directly from the already-loaded
/// `peek` window without redundant refills.
#[cfg(feature = "alloc")]
pub(crate) fn decode_dod_slice_fast(
    inp: &mut SliceBitReader<'_>,
    mut prev_ts: i64,
    mut prev_delta: i64,
    dst: &mut [i64],
) -> Result<(), SeriesError> {
    let total = dst.len();
    let mut i = 0usize;
    while i < total {
        let peek = inp.peek_u64(16);
        let avail = inp.acc_bits() as usize;
        if avail == 0 {
            return Err(err_dod_eof());
        }
        // Fast burst path for consecutive `0` (`dod == 0`) bits!
        if (peek as i64) >= 0 {
            let zeros = (peek.leading_zeros() as usize)
                .min(total - i)
                .min(avail)
                .min(inp.bits_remaining() as usize);
            if zeros == 0 {
                return Err(err_dod_eof());
            }
            if zeros == 64 {
                inp.consume(64)?;
            } else {
                inp.consume_buffered(zeros as u8);
            }
            let slice = &mut dst[i..i + zeros];
            #[cfg(feature = "simd")]
            {
                if zeros >= 8 {
                    prev_ts = crate::simd::fill_arithmetic_i64(slice, prev_ts, prev_delta);
                } else {
                    for slot in slice.iter_mut() {
                        prev_ts = prev_ts.wrapping_add(prev_delta);
                        *slot = prev_ts;
                    }
                }
            }
            #[cfg(not(feature = "simd"))]
            {
                for slot in slice.iter_mut() {
                    prev_ts = prev_ts.wrapping_add(prev_delta);
                    *slot = prev_ts;
                }
            }
            i += zeros;
            continue;
        }

        // Non-zero DoD: dispatch directly from already-loaded `peek` (zero redundant refill).
        let ones = (!peek).leading_zeros();
        let dod = if ones == 1 {
            if avail < 9 {
                return Err(err_dod_eof());
            }
            inp.consume_buffered(9);
            (((peek >> 55) & 0x7F) as i64) - 63
        } else if ones == 2 {
            if avail < 12 {
                return Err(err_dod_eof());
            }
            inp.consume_buffered(12);
            (((peek >> 52) & 0x1FF) as i64) - 255
        } else if ones == 3 {
            if avail < 16 {
                return Err(err_dod_eof());
            }
            inp.consume_buffered(16);
            (((peek >> 48) & 0xFFF) as i64) - 2047
        } else {
            decode_dod_escape_fast(inp, peek)?
        };
        prev_delta = prev_delta.wrapping_add(dod);
        prev_ts = prev_ts.wrapping_add(prev_delta);
        dst[i] = prev_ts;
        i += 1;
    }
    inp.check_eof()
}

/// Stateful `O(1)` Delta-of-Delta timestamp encoder.
#[derive(Debug, Clone, Copy, Default)]
pub struct TimestampEncoder {
    prev_ts: i64,
    prev_delta: i64,
    count: u64,
}

impl TimestampEncoder {
    /// Creates a new `TimestampEncoder`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_ts: 0,
            prev_delta: 0,
            count: 0,
        }
    }

    /// Initializes the encoder state after writing `t0` and `dt0` out-of-band (block format).
    #[inline]
    pub const fn from_block_header(t0_ms: i64, dt0_ms: i64, initial_count: u64) -> Self {
        Self {
            prev_ts: if initial_count >= 2 {
                t0_ms.wrapping_add(dt0_ms)
            } else {
                t0_ms
            },
            prev_delta: dt0_ms,
            count: initial_count,
        }
    }

    /// Encodes the next timestamp `ts_ms` for block mode (where `t0` and `dt0` are in the header
    /// and `count >= 2`).
    #[inline(always)]
    pub fn push_block_next<W: BitWriter>(
        &mut self,
        ts_ms: i64,
        out: &mut W,
    ) -> Result<(), SeriesError> {
        let delta = ts_ms.wrapping_sub(self.prev_ts);
        let dod = delta.wrapping_sub(self.prev_delta);
        encode_dod(dod, out)?;
        self.prev_ts = ts_ms;
        self.prev_delta = delta;
        self.count += 1;
        Ok(())
    }
}

/// Stateful `O(1)` Delta-of-Delta timestamp decoder.
#[derive(Debug, Clone, Copy, Default)]
pub struct TimestampDecoder {
    prev_ts: i64,
    prev_delta: i64,
    count: u64,
}

impl TimestampDecoder {
    /// Creates a new `TimestampDecoder`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            prev_ts: 0,
            prev_delta: 0,
            count: 0,
        }
    }

    /// Initializes decoder state from a block header's `t0_ms` and `dt0_ms`.
    #[inline]
    pub const fn from_block_header(t0_ms: i64, dt0_ms: i64, initial_count: u64) -> Self {
        Self {
            prev_ts: if initial_count >= 2 {
                t0_ms.wrapping_add(dt0_ms)
            } else {
                t0_ms
            },
            prev_delta: dt0_ms,
            count: initial_count,
        }
    }

    /// Decodes the next timestamp in block mode (`sample_index >= 2`).
    #[inline]
    pub fn next_block_ts<R: BitReader>(&mut self, inp: &mut R) -> Result<i64, SeriesError> {
        let dod = decode_dod(inp)?;
        let delta = self.prev_delta.wrapping_add(dod);
        let ts = self.prev_ts.wrapping_add(delta);
        self.prev_ts = ts;
        self.prev_delta = delta;
        self.count += 1;
        Ok(ts)
    }
}
