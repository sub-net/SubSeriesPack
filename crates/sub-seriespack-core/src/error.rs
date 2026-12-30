use core::fmt;

/// Errors returned by SubSeriesPack streaming and archive operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeriesError {
    /// Destination byte buffer did not have enough space for the encoded bits.
    BufferTooSmall,
    /// Input bitstream or slice ended before the expected data could be read.
    UnexpectedEof,
    /// Archive header magic bytes did not match `SSP1`.
    InvalidMagic,
    /// Archive format version is not supported by this decoder.
    UnsupportedVersion(u8),
    /// Header value type tag is unrecognized (expected `0` for F64 or `1` for F32).
    InvalidValueType(u8),
    /// Header flags contain unknown or unsupported bits.
    InvalidFlags(u8),
    /// Channel count must be at least 1 and match the provided channel slices.
    InvalidChannelCount,
    /// Block sample count must be within `64..=65536`.
    InvalidBlockSamples,
    /// Input slice lengths did not match (e.g. timestamps vs. channel values).
    LengthMismatch,
    /// CRC-32C integrity check failed.
    CrcMismatch {
        /// Expected checksum stored in the header or block directory.
        expected: u32,
        /// Checksum computed from the payload bytes.
        actual: u32,
    },
    /// Bitstream or container metadata failed structural validation.
    CorruptedStream(&'static str),
    /// Encoder or writer has already been finalized.
    AlreadyFinished,
    /// Arithmetic or container size overflow.
    Overflow,
}

impl fmt::Display for SeriesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall => f.write_str("output buffer too small"),
            Self::UnexpectedEof => f.write_str("unexpected end of input stream"),
            Self::InvalidMagic => f.write_str("invalid SSP1 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SSP version: {v}"),
            Self::InvalidValueType(t) => write!(f, "invalid value type tag: {t}"),
            Self::InvalidFlags(fl) => write!(f, "invalid header flags: 0x{fl:02x}"),
            Self::InvalidChannelCount => f.write_str("invalid channel count"),
            Self::InvalidBlockSamples => f.write_str("block_samples must be in 64..=65536"),
            Self::LengthMismatch => f.write_str("input slice lengths do not match"),
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "CRC-32C mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
                )
            }
            Self::CorruptedStream(msg) => write!(f, "corrupted stream: {msg}"),
            Self::AlreadyFinished => f.write_str("encoder already finished"),
            Self::Overflow => f.write_str("arithmetic or length overflow"),
        }
    }
}

impl core::error::Error for SeriesError {}
