# SubSeriesPack

**SubSeriesPack** is a pure-Rust `#![no_std]` + `alloc` streaming decimal-XOR (DeXOR) and seekable block codec for sensor telemetry and floating-point time-series data.

- **Canonical repository:** <https://git.exil.es/algo/SubSeriesPack>

## Overview

Sensor telemetry streams typically carry fixed-precision decimal measurements encoded as IEEE-754 floats alongside near-periodic timestamps. SubSeriesPack delivers compact streaming compression with fast random access:

- **Decimal-XOR (DeXOR) float compression** preserving lossless values while exploiting decimal scaling and shared leading/trailing bit prefixes.
- **Delta-of-delta timestamp coding** for regular and jittered sampling intervals.
- **Seekable block container format** allowing O(1) or binary-searched time-range reads without scanning an entire archive from the start.
- **Pure-Rust `#![no_std]` + `alloc` core** suitable for microcontrollers, edge loggers, server ingestion, and browser analytics.

## Target Crate Structure

- **`sub-seriespack-core`** (`sub_seriespack_core`): `#![no_std]` + `alloc` streaming DeXOR encoder/decoder, timestamp coder, and seekable block index.
- **`sub-seriespack-cli`** (`sub-seriespack`): command-line tool for compressing, decompressing, time-range seeking, and verifying telemetry streams.
- **`sub-seriespack-ffi`** (`libsub_seriespack`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) with C header and `pkg-config` metadata.
- **`sub-seriespack-wasm`** (`sub_seriespack_wasm`): `wasm-bindgen` bindings for client-side time-series decoding and range queries.

## Status

Initial repository bootstrap. Wire format specification and crate implementation are in progress.

## License

MIT — see [LICENSE](LICENSE).
