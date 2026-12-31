//! `SSP1` binary wire format constants, header, and block directory serialization.
//!
//! All integers on the wire are little-endian. Integrity is protected with CRC-32C.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::crc32::crc32c;
use crate::error::SeriesError;

/// Four-byte `SSP1` file magic.
pub const SSP1_MAGIC: [u8; 4] = *b"SSP1";
/// Supported `SSP1` container format version.
pub const SSP1_VERSION: u8 = 1;
/// Fixed header size in bytes.
pub const SSP1_HEADER_LEN: usize = 40;

/// Header flag bit 0: set when `channel_count > 1`.
pub const FLAG_MULTI_CHANNEL: u8 = 1 << 0;
/// Header flag bit 1: set when a footer Block Directory is present at `index_offset`.
pub const FLAG_HAS_FOOTER_INDEX: u8 = 1 << 1;
/// Header flag bit 2: set when each block channel header begins with a 1-byte `codec_id`
/// (`0 = DeXOR`, `1 = Gorilla Binary-XOR`). Older archives with bit 2 clear decode seamlessly
/// as `codec_id = 0`.
pub const FLAG_ADAPTIVE_XOR: u8 = 1 << 2;
/// Header flag bit 3: additive bounded-error and alert-threshold-preserving block mode
/// (`codec_id` in `0..=3`, followed by a trailing `ALRT` v1 manifest after the Block Directory).
pub const FLAG_BOUNDED_ALERT: u8 = 1 << 3;
/// Mask of all recognized header flag bits for zero-`alloc` lossless decoders.
pub const KNOWN_FLAGS_MASK: u8 = FLAG_MULTI_CHANNEL | FLAG_HAS_FOOTER_INDEX | FLAG_ADAPTIVE_XOR;

/// Per-channel codec identifier: DeXOR decimal-space XOR (`arxiv:2601.00695`).
pub const CODEC_DEXOR: u8 = 0;
/// Per-channel codec identifier: Gorilla `u64` Binary-XOR (used adaptively on high-precision streams).
pub const CODEC_BINARY_XOR: u8 = 1;
/// Per-channel codec identifier: alert-threshold-preserving predictive range coder (`FLAG_BOUNDED_ALERT`).
pub const CODEC_ALERT_BOUNDED: u8 = 2;
/// Per-channel codec identifier: uniform absolute-error-bounded predictive range coder (`FLAG_BOUNDED_ALERT`).
pub const CODEC_UNIFORM_BOUNDED: u8 = 3;

/// Default sample count per independently decodable block.
pub const DEFAULT_BLOCK_SAMPLES: u32 = 1024;
/// Minimum permitted `block_samples` setting.
pub const MIN_BLOCK_SAMPLES: u32 = 64;
/// Maximum permitted `block_samples` setting.
pub const MAX_BLOCK_SAMPLES: u32 = 65_536;
/// Safety cap on channel count per archive to prevent memory exhaustion on adversarial headers.
pub const MAX_CHANNELS: u32 = 4096;

/// Sample value representation stored in an `SSP1` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ValueType {
    /// 64-bit IEEE-754 binary64 (`value_type = 0`).
    F64 = 0,
    /// 32-bit IEEE-754 binary32 (`value_type = 1`).
    F32 = 1,
}

impl ValueType {
    /// Parses a wire `value_type` tag.
    #[inline]
    pub const fn from_u8(v: u8) -> Result<Self, SeriesError> {
        match v {
            0 => Ok(Self::F64),
            1 => Ok(Self::F32),
            other => Err(SeriesError::InvalidValueType(other)),
        }
    }

    /// Raw byte size of one uncompressed value (`8` for F64, `4` for F32).
    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 => 4,
        }
    }
}

/// Fixed 40-byte `SSP1` container header (little-endian).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SspHeader {
    /// Format version (`1`).
    pub version: u8,
    /// Sample scalar type (`F64` or `F32`).
    pub value_type: ValueType,
    /// Header flags (`FLAG_MULTI_CHANNEL`, `FLAG_HAS_FOOTER_INDEX`).
    pub flags: u8,
    /// Number of sensor channels (`>= 1`).
    pub channel_count: u32,
    /// Number of independently decodable blocks in the archive.
    pub block_count: u32,
    /// Total number of timestamped rows across all blocks.
    pub total_samples: u64,
    /// Byte offset of the Block Directory from the start of the archive.
    pub index_offset: u64,
    /// Exact byte length of the Block Directory.
    pub index_byte_len: u32,
    /// CRC-32C checksum over header bytes `[0..36]`.
    pub header_crc32: u32,
}

impl SspHeader {
    /// Serializes this header into a fixed 40-byte little-endian buffer, computing `header_crc32`.
    pub fn encode(&self) -> [u8; SSP1_HEADER_LEN] {
        let mut out = [0u8; SSP1_HEADER_LEN];
        out[0..4].copy_from_slice(&SSP1_MAGIC);
        out[4] = self.version;
        out[5] = self.value_type as u8;
        out[6] = self.flags;
        out[7] = 0; // reserved
        out[8..12].copy_from_slice(&self.channel_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.block_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.total_samples.to_le_bytes());
        out[24..32].copy_from_slice(&self.index_offset.to_le_bytes());
        out[32..36].copy_from_slice(&self.index_byte_len.to_le_bytes());
        let crc = crc32c(&out[0..36]);
        out[36..40].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parses and validates a 40-byte `SSP1` header including its CRC-32C checksum.
    pub fn decode(bytes: &[u8]) -> Result<Self, SeriesError> {
        if bytes.len() < SSP1_HEADER_LEN {
            return Err(SeriesError::UnexpectedEof);
        }
        if bytes[0..4] != SSP1_MAGIC {
            return Err(SeriesError::InvalidMagic);
        }
        let version = bytes[4];
        if version != SSP1_VERSION {
            return Err(SeriesError::UnsupportedVersion(version));
        }
        let value_type = ValueType::from_u8(bytes[5])?;
        let flags = bytes[6];
        #[cfg(feature = "alloc")]
        let allowed_flags = KNOWN_FLAGS_MASK | FLAG_BOUNDED_ALERT;
        #[cfg(not(feature = "alloc"))]
        let allowed_flags = KNOWN_FLAGS_MASK;
        if (flags & !allowed_flags) != 0 {
            return Err(SeriesError::InvalidFlags(flags));
        }
        let reserved = bytes[7];
        if reserved != 0 {
            return Err(SeriesError::CorruptedStream(
                "non-zero reserved header byte",
            ));
        }
        let stored_crc = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
        let computed_crc = crc32c(&bytes[0..36]);
        if stored_crc != computed_crc {
            return Err(SeriesError::CrcMismatch {
                expected: stored_crc,
                actual: computed_crc,
            });
        }
        let channel_count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if channel_count == 0 || channel_count > MAX_CHANNELS {
            return Err(SeriesError::InvalidChannelCount);
        }
        let block_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let total_samples = u64::from_le_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let index_offset = u64::from_le_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        let index_byte_len = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]);

        Ok(Self {
            version,
            value_type,
            flags,
            channel_count,
            block_count,
            total_samples,
            index_offset,
            index_byte_len,
            header_crc32: stored_crc,
        })
    }

    /// Exact byte size of one Block Directory entry for `channel_count` channels:
    /// `t_first(8) + t_last(8) + byte_offset(8) + byte_len(4) + sample_count(4) + ch*16 + crc(4)`.
    #[inline]
    pub const fn directory_entry_len(channel_count: u32) -> Option<u64> {
        match (channel_count as u64).checked_mul(16) {
            Some(ch_bytes) => 36u64.checked_add(ch_bytes),
            None => None,
        }
    }
}

/// Flat, `Copy` per-block metadata parsed from the `SSP1` Block Directory without per-block
/// heap allocations. Per-channel `(v_min, v_max)` summaries remain zero-copy in the archive slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMeta {
    /// Minimum timestamp (`i64` UTC ms) present in this block.
    pub t_first_ms: i64,
    /// Maximum timestamp (`i64` UTC ms) present in this block.
    pub t_last_ms: i64,
    /// Byte offset of this block payload from the start of the archive.
    pub byte_offset: u64,
    /// Byte length of this block payload.
    pub byte_len: u32,
    /// Number of samples stored in this block (`>= 1`).
    pub sample_count: u32,
    /// CRC-32C checksum over the raw block payload bytes.
    pub block_crc32: u32,
}

impl BlockMeta {
    /// Parses one flat [`BlockMeta`] from a directory entry slice of exact size `entry_len`.
    #[cfg(feature = "alloc")]
    #[inline]
    pub(crate) fn decode_from_entry(entry: &[u8]) -> Result<Self, SeriesError> {
        if entry.len() < 36 {
            return Err(SeriesError::UnexpectedEof);
        }
        let t_first_ms = i64::from_le_bytes([
            entry[0], entry[1], entry[2], entry[3], entry[4], entry[5], entry[6], entry[7],
        ]);
        let t_last_ms = i64::from_le_bytes([
            entry[8], entry[9], entry[10], entry[11], entry[12], entry[13], entry[14], entry[15],
        ]);
        let byte_offset = u64::from_le_bytes([
            entry[16], entry[17], entry[18], entry[19], entry[20], entry[21], entry[22], entry[23],
        ]);
        let byte_len = u32::from_le_bytes([entry[24], entry[25], entry[26], entry[27]]);
        let sample_count = u32::from_le_bytes([entry[28], entry[29], entry[30], entry[31]]);
        let crc_off = entry.len() - 4;
        let block_crc32 = u32::from_le_bytes([
            entry[crc_off],
            entry[crc_off + 1],
            entry[crc_off + 2],
            entry[crc_off + 3],
        ]);
        Ok(Self {
            t_first_ms,
            t_last_ms,
            byte_offset,
            byte_len,
            sample_count,
            block_crc32,
        })
    }
}

/// One full entry in the `SSP1` Block Directory footer (including owned per-channel min/max).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct BlockIndexEntry {
    /// Minimum timestamp (`i64` UTC ms) present in this block (equals first timestamp on monotonic streams).
    pub t_first_ms: i64,
    /// Maximum timestamp (`i64` UTC ms) present in this block (equals last timestamp on monotonic streams).
    pub t_last_ms: i64,
    /// Byte offset of this block payload from the start of the archive.
    pub byte_offset: u64,
    /// Byte length of this block payload.
    pub byte_len: u32,
    /// Number of samples stored in this block (`>= 1`).
    pub sample_count: u32,
    /// Per-channel `(v_min, v_max)` summaries (`NaN` if all samples in the block are `NaN`).
    pub channel_minmax: Vec<(f64, f64)>,
    /// CRC-32C checksum over the raw block payload bytes.
    pub block_crc32: u32,
}

#[cfg(feature = "alloc")]
impl BlockIndexEntry {
    /// Appends the little-endian wire encoding of this directory entry to `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.t_first_ms.to_le_bytes());
        out.extend_from_slice(&self.t_last_ms.to_le_bytes());
        out.extend_from_slice(&self.byte_offset.to_le_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        out.extend_from_slice(&self.sample_count.to_le_bytes());
        for &(vmin, vmax) in &self.channel_minmax {
            out.extend_from_slice(&vmin.to_bits().to_le_bytes());
            out.extend_from_slice(&vmax.to_bits().to_le_bytes());
        }
        out.extend_from_slice(&self.block_crc32.to_le_bytes());
    }

    /// Parses one directory entry for `channel_count` channels from `slice`, returning
    /// `(entry, remaining_slice)`.
    pub fn decode_from(slice: &[u8], channel_count: u32) -> Result<(Self, &[u8]), SeriesError> {
        let entry_len = SspHeader::directory_entry_len(channel_count)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(SeriesError::Overflow)?;
        if slice.len() < entry_len {
            return Err(SeriesError::UnexpectedEof);
        }
        let meta = BlockMeta::decode_from_entry(&slice[..entry_len])?;
        let mut pos = 32usize;
        let mut channel_minmax = Vec::with_capacity(channel_count as usize);
        for _ in 0..channel_count {
            let vmin = f64::from_bits(u64::from_le_bytes([
                slice[pos],
                slice[pos + 1],
                slice[pos + 2],
                slice[pos + 3],
                slice[pos + 4],
                slice[pos + 5],
                slice[pos + 6],
                slice[pos + 7],
            ]));
            pos += 8;
            let vmax = f64::from_bits(u64::from_le_bytes([
                slice[pos],
                slice[pos + 1],
                slice[pos + 2],
                slice[pos + 3],
                slice[pos + 4],
                slice[pos + 5],
                slice[pos + 6],
                slice[pos + 7],
            ]));
            pos += 8;
            channel_minmax.push((vmin, vmax));
        }

        Ok((
            Self {
                t_first_ms: meta.t_first_ms,
                t_last_ms: meta.t_last_ms,
                byte_offset: meta.byte_offset,
                byte_len: meta.byte_len,
                sample_count: meta.sample_count,
                channel_minmax,
                block_crc32: meta.block_crc32,
            },
            &slice[entry_len..],
        ))
    }
}
