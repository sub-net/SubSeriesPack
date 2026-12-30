//! `sub-seriespack-core`: `#![no_std]` lossless streaming DeXOR (`arxiv:2601.00695`)
//! decimal-space XOR floating-point time-series codec + Gorilla-style Delta-of-Delta timestamps
//! + seekable `SSP1` block archive format.
//!
//! - Compile with `--no-default-features` for zero-heap-allocation `O(1)`-SRAM MCU streaming
//!   (`DeXorEncoderF64`, `DeXorDecoderF64`, `DeXorEncoderF32`, `DeXorDecoderF32`, `SliceBitWriter`,
//!   `SliceBitReader`, `FixedBufStreamStateF64`, `FixedBufDecodeStateF64`).
//! - Enable the default `alloc` feature for the seekable `SSP1` multi-block container
//!   (`BlockWriter`, `BlockReader`, `SspArchive`, `pack_f64`, `pack_f32`).

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "parallel")]
extern crate std;

pub mod bits;
pub mod crc32;
pub mod decimal;
pub mod dexor;
pub mod error;
pub mod stream;
pub mod timestamp;
pub mod wire;

#[cfg(feature = "alloc")]
pub mod archive;

// Re-export primary public API at crate root for ergonomic consumption.
pub use bits::{BitReader, BitWriter, SliceBitReader, SliceBitWriter};
pub use crc32::{crc32c, Crc32cHasher};
pub use dexor::{DeXorValueStateF32, DeXorValueStateF64};
pub use error::SeriesError;
pub use stream::{
    DeXorDecoderF32, DeXorDecoderF64, DeXorEncoderF32, DeXorEncoderF64, FixedBufDecodeStateF64,
    FixedBufStreamStateF64,
};
pub use timestamp::{
    decode_dod, decode_dod_or_eof, encode_dod, encode_dod_eof, zigzag_decode_i64,
    zigzag_encode_i64, TimestampDecoder, TimestampEncoder,
};
pub use wire::{
    BlockMeta, SspHeader, ValueType, DEFAULT_BLOCK_SAMPLES, FLAG_HAS_FOOTER_INDEX,
    FLAG_MULTI_CHANNEL, MAX_BLOCK_SAMPLES, MAX_CHANNELS, MIN_BLOCK_SAMPLES, SSP1_HEADER_LEN,
    SSP1_MAGIC, SSP1_VERSION,
};

#[cfg(feature = "alloc")]
pub use archive::{
    flatten_minmax_bins, pack_f32, pack_f64, ArchiveBitStats, BlockReader, BlockWriter,
    DecodedSeriesF32, DecodedSeriesF64, MinMaxBin, SspArchive,
};
#[cfg(feature = "parallel")]
pub use archive::pack_f64_parallel;
#[cfg(feature = "alloc")]
pub use bits::VecBitWriter;
#[cfg(feature = "alloc")]
pub use wire::BlockIndexEntry;

// Verify FFI fixed-buffer streaming helper states fit within <= 104 B (leaving >= 24 B for C ABI
// wrapper metadata inside the 128-byte opaque struct).
const _: () = assert!(core::mem::size_of::<FixedBufStreamStateF64>() <= 104);
const _: () = assert!(core::mem::size_of::<FixedBufDecodeStateF64>() <= 104);
