//! `sub-seriespack-core`: `#![no_std]` lossless streaming DeXOR (`arxiv:2601.00695`)
//! decimal-space XOR floating-point time-series codec + Gorilla-style Delta-of-Delta timestamps
//! + seekable `SSP1` block archive format.
//!
//! - Compile with `--no-default-features` for zero-heap-allocation `O(1)`-SRAM MCU streaming
//!   with `#![forbid(unsafe_code)]` (`DeXorEncoderF64`, `DeXorDecoderF64`, `DeXorEncoderF32`,
//!   `DeXorDecoderF32`, `SliceBitWriter`, `SliceBitReader`, `FixedBufStreamStateF64`,
//!   `FixedBufDecodeStateF64`).
//! - Enable the default `alloc` feature for the seekable `SSP1` multi-block container
//!   (`BlockWriter`, `BlockReader`, `SspArchive`, `pack_f64`, `pack_f32`).
//! - Enable optional `simd` (and `avx512`) for zero-dependency explicit SIMD acceleration
//!   (SSE4.2 / AArch64 hardware CRC-32C, AVX2 / AVX-512 / NEON / WASM `simd128` kernels).
//! - Enable optional `parallel` (`alloc` + `std`) for zero-dependency multi-core block codec.

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod bits;
pub mod crc32;
pub mod decimal;
pub mod dexor;
pub mod error;
#[cfg(feature = "simd")]
pub mod simd;
pub mod stream;
pub mod timestamp;
pub mod wire;

#[cfg(feature = "alloc")]
pub mod archive;
#[cfg(feature = "alloc")]
pub mod bounded;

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
    BlockMeta, SspHeader, ValueType, CODEC_ALERT_BOUNDED, CODEC_BINARY_XOR, CODEC_DEXOR,
    CODEC_UNIFORM_BOUNDED, DEFAULT_BLOCK_SAMPLES, FLAG_ADAPTIVE_XOR, FLAG_BOUNDED_ALERT,
    FLAG_HAS_FOOTER_INDEX, FLAG_MULTI_CHANNEL, MAX_BLOCK_SAMPLES, MAX_CHANNELS, MIN_BLOCK_SAMPLES,
    SSP1_HEADER_LEN, SSP1_MAGIC, SSP1_VERSION,
};

#[cfg(feature = "parallel")]
pub use archive::pack_f64_parallel;
#[cfg(feature = "alloc")]
pub use archive::{
    flatten_minmax_bins, pack_f32, pack_f64, ArchiveBitStats, BlockChannelSlice, BlockReader,
    BlockTsSlice, BlockWriter, DecodedSeriesF32, DecodedSeriesF64, MinMaxBin, SspArchive,
};
#[cfg(feature = "alloc")]
pub use bits::VecBitWriter;
#[cfg(feature = "alloc")]
pub use bounded::{
    evaluate_alert_states, pack_f64_bounded, read_alert_manifest, verify_archive_alerts, AggKind,
    AlertManifest, AlertRule, AlertState, ChannelBound, ChannelSpec, CmpOp, ALRT_CHANNEL_SPEC_LEN,
    ALRT_HEADER_LEN, ALRT_MAGIC, ALRT_RULE_LEN, ALRT_VERSION, CHANNEL_MODE_ALERT,
    CHANNEL_MODE_LOSSLESS, CHANNEL_MODE_UNIFORM, MAX_ALERT_RULES, MAX_REPAIR_PASSES,
};
#[cfg(feature = "alloc")]
pub use wire::BlockIndexEntry;

// Verify FFI fixed-buffer streaming helper states fit within <= 104 B (leaving >= 24 B for C ABI
// wrapper metadata inside the 128-byte opaque struct) and core streaming types stay <= 128 B.
const _: () = assert!(core::mem::size_of::<FixedBufStreamStateF64>() <= 104);
const _: () = assert!(core::mem::size_of::<FixedBufDecodeStateF64>() <= 104);
const _: () = assert!(core::mem::size_of::<DeXorEncoderF64>() <= 128);
const _: () = assert!(core::mem::size_of::<DeXorDecoderF64>() <= 128);
