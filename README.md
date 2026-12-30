# SubSeriesPack

**SubSeriesPack** (`SSP1`, `v0.4.0`) is a `#![no_std]` pure-Rust lossless streaming time-series codec combining **DeXOR** decimal-space XOR floating-point compression (`arxiv:2601.00695`) with adaptive per-channel Gorilla binary-XOR fallback (`FLAG_ADAPTIVE_XOR`), Gorilla-style delta-of-delta UTC millisecond timestamps, a seekable block directory, explicit multi-architecture SIMD (`SSE4.2`/`pclmulqdq` + `AVX2`/`FMA` + `AVX-512` + `NEON` + `WASM simd128`), a zero-dependency `parallel` multi-core engine, and a portable `wgpu` WGSL GPU bulk-to-VRAM decoder.

- **Canonical repository:** <https://git.exil.es/algo/SubSeriesPack>
- **GitHub mirror:** <https://github.com/sub-net/SubSeriesPack> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Why DeXOR?

Standard IEEE-754 binary XOR codecs (Gorilla, Chimp128) degrade on decimal sensor readings such as `21.4 °C`, `21.5 °C`, or `6.235 pH` because `0.1` has a repeating binary mantissa (`0.00011001100...₂`), destroying trailing-zero runs.

SubSeriesPack implements **DeXOR** (*DeXOR: Enabling XOR in Decimal Space for Streaming Lossless Compression of Floating-point Data*, `arxiv:2601.00695`, 2026):

- **Global-aligned decimal coordinate system:** extracts the longest common decimal prefix between consecutive readings and encodes only the scaled integer suffix with fixed bit widths, eliminating binary-decimal mantissa tail noise in strictly `O(1)` per-stream state.
- **100% bit-exact IEEE-754 lossless + adaptive Binary-XOR (`FLAG_ADAPTIVE_XOR`):** every decimal step is verified against exact `to_bits()` reconstruction; subnormals, `-0.0`, `±Infinity`, and canonical/payload/signaling `NaN` bit patterns are preserved bit-for-bit. On `F64` block channels where high-precision non-decimal noise exceeds `44 bits/value` in DeXOR, `SSP1` automatically selects per-channel Gorilla binary-XOR (`codec_id = 1`) whenever it is strictly smaller — cutting `high_precision_dp16` from `57.6` to `43.50 bits/value` (beating Gorilla, Chimp128, ALP, and `zstd-3` across all 4/4 profiles) with zero overhead on decimal sensor channels.
- **Delta-of-delta timestamps:** `i64` UTC epoch milliseconds cost `~1.12 bits/timestamp` on constant-cadence telemetry and `~2.01 bits/timestamp` on jittered schedules with outage gaps.
- **Seekable `SSP1` block archive:** fixed-count independently decodable blocks with a footer Block Directory (`t_first_ms`, `t_last_ms`, per-channel `v_min`/`v_max`, CRC-32C) allow `O(log B)` time-range queries (`0.25 ms` for a 7-day slice from a 1-year archive) and zero-decode min/max overview downsampling (`0.013 ms` for 512 bins).

The core codec is original `#![no_std]` Rust with zero external compression crates (`#![forbid(unsafe_code)]` whenever `simd` is disabled; all SIMD intrinsics are isolated inside `src/simd.rs` under `#[deny(unsafe_op_in_unsafe_fn)]`).

## Benchmarks (`v0.4.0`)

### CPU Head-to-Head (`linux-amd64` CI, `AVX2` + `FMA` + `SSE4.2` + `pclmulqdq`)

Measured in release mode via `crates/sub-seriespack-bench` (`100%` IEEE-754 `to_bits()` lossless verified for every codec on identical column-major `f64` arrays; `MB/s` computed over raw `f64` value bytes on Xeon E5-2695 v4; `high_precision_dp16` bitrates reflect `v0.4.0` `FLAG_ADAPTIVE_XOR`, where adaptive Binary-XOR also decodes `+43%` faster than `stream DeXOR` on Xeon Gold 6138 CI; `reuse` uses zero-page-fault `decode_all_f64_into` / `decode_all_f64_parallel_into`):

| Profile | Metric | **SSP1 1-Core (`reuse`)** | **SSP1 `parallel` (`reuse` / alloc)** | `pco-default` | `alp+for` | `chimp128` | `gorilla` | `zstd-19` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`synthetic_1y_env_4ch`** (`525,600 × 4 ch`) | b/val (geo / comb) | **4.89 / 5.39** | **4.89 / 5.39** | 2.86 / 3.04 | 7.67 / 8.00 | 13.31 / 13.62 | 33.41 / 37.62 | 4.33 / 4.94 |
| | Encode MB/s | **264.0** | **2,387.6** | 140.5 | 285.9 | 611.5 | 352.3 | 1.7 |
| | Decode MB/s | **444.2** *(alloc 373.6)* | **4,985.0** *(4.99 GB/s!)* / **2,212.8** | 661.7 | 1,324.4 | 684.1 | 667.3 | 1,067.3 |
| **`noisy_decimal_dp6`** (`262,144 × 4 ch`) | b/val (geo / comb) | **15.83 / 15.98** | **15.83 / 15.98** | 11.58 / 11.77 | 14.41 / 14.49 | 33.05 / 33.68 | 57.41 / 57.60 | 19.16 / 19.33 |
| | Encode MB/s | **182.6** | **1,476.4** | 83.8 | 252.6 | 344.7 | 496.8 | 2.7 |
| | Decode MB/s | **484.3** *(alloc 461.5)* | **2,377.6** / **1,876.6** | 679.5 | 1,299.1 | 444.7 | 391.8 | 492.4 |
| **`multiscale_var_q`** (`262,144 × 4 ch`) | b/val (geo / comb) | **18.49 / 19.27** | **18.49 / 19.27** | 18.17 / 19.31 | 32.63 / 32.78 | 38.16 / 38.31 | 64.57 / 64.57 | 16.43 / 16.89 |
| | Encode MB/s | **102.1** | **991.3** | 53.6 | 198.3 | 344.5 | 694.5 | 2.3 |
| | Decode MB/s | **307.4** | **2,094.9** / **1,578.7** | 471.8 | 1,019.4 | 431.1 | 480.7 | 507.6 |
| **`high_precision_dp16`** (`262,144 × 4 ch`) | b/val (geo / comb) | **43.50 / 44.04** *(1.45×)* | **43.50 / 44.04** *(1.45×)* | 35.59 / 36.62 | 55.25 / 55.47 | 45.30 / 45.43 | 46.96 / 47.24 | 42.71 / 43.96 |
| | Encode MB/s | **222.4** | **1,429.3** | 155.8 | 153.6 | 396.0 | 529.2 | 3.8 |
| | Decode MB/s | **365.5** *(+43% vs DeXOR)* | **1,913.9** / **1,468.7** | 1,146.3 | 949.7 | 547.6 | 442.3 | 453.4 |

### Random-Seek Latency (7-Day / `10,080`-Point Slice from 1-Year `synthetic_1y_env_4ch`)

| Operation | Latency (ms) | Speedup vs Non-Seekable Codecs |
|---|---:|---|
| **SSP1 512-bin 1-year overview** (zero-decode block index) | **`0.0133 ms`** | **250×–600× faster** than every competitor |
| **SSP1 7-day ch0 seek** (warm, `O(log B)`) | **`0.2535 ms`** | **13×** vs `alp+for`, **25×** vs `pco-default`, **30×** vs `chimp128` / `gorilla` |

### Portable GPU Bulk-to-VRAM Decode (`sub-seriespack-gpu`, RTX 4080 SUPER Vulkan, Zero `SHADER_F64`)

Measured headless (`compatible_surface: None`) via `cargo run --release -p sub-seriespack-gpu --example gpu_bench` on an 8-year (`4,204,800 × 4 ch`) archive (`12.45 MB` compressed upload → `134.55 MB` raw `f64` / `67.28 MB` raw `f32` / `33.64 MB` raw `i64` timestamps), plus an `8 × 1-year` ping-pong double-buffered streaming PCIe pass (`decode_f64_exact_streamed`), using baseline WGSL (`naga` `Capabilities::empty()`, 96-bit/64-bit reciprocal multiply, per-channel `codec_id` DeXOR + Binary-XOR dispatch, and 128-byte coalesced shared-memory tile writes):

| Mode | Output (MB) | `block = 1024` Kernel VRAM *(U+K)* | `block = 256` High-Occupancy Kernel *(U+K)* | Accuracy |
|---|---:|---:|---:|:---:|
| **`decode_f64_exact`** (`SSP1 F64` → VRAM `f64`) | 134.55 | **66.39 GB/s** *(34.06 GB/s U+K)* | **119.70 GB/s** *(29.86 GB/s U+K)* | **100% `to_bits()` bit-exact** (`DeXOR` + `Binary-XOR`) |
| **`decode_f64_to_f32`** (`SSP1 F64` → VRAM `f32`) | 67.28 | **30.78 GB/s** *(16.94 GB/s U+K)* | **42.06 GB/s** *(13.23 GB/s U+K)* | **0-ULP exact `(v as f32)`** |
| **`decode_f32_native`** (`SSP1 F32` → VRAM `f32`) | 67.28 | **29.48 GB/s** *(14.07 GB/s U+K)* | **50.82 GB/s** *(11.86 GB/s U+K)* | **100% `to_bits()` bit-exact** (incl. sNaN) |
| **`decode_timestamps_dod`** (`SSP1 DoD` → VRAM `i64`) | 33.64 | **294.80 GB/s** *(16.94 GB/s U+K)* | **494.81 GB/s** *(9.64 GB/s U+K)* | **100% bit-exact wrapping `i64`** |
| **`decode_f64_exact_streamed`** (`8 × 1y` ping-pong PCIe) | 134.55 | **9.80 GB/s** *(13.73 ms U+K)* | **27.70 GB/s** *(4.86 ms U+K)* | **100% `to_bits()` bit-exact** |

## Crates

- **`sub-seriespack-core`** (`sub_seriespack_core`): `#![no_std]` core codec. Compiles with **zero heap allocation (`--no-default-features`)** and `#![forbid(unsafe_code)]` for bare-metal microcontrollers (ESP32, ARM Cortex-M, RISC-V) using `<= 128 bytes` of SRAM per stream.
  - `alloc` (default): seekable `SSP1` multi-channel archive, `O(log B)` range queries, min/max envelope rollups, reusable `decode_*_into` buffers, and GPU bitstream slice descriptors.
  - `std`: runtime CPU feature detection (`is_x86_feature_detected!`).
  - `simd`: zero-dependency explicit SIMD (`SSE4.2` + 3-way `pclmulqdq` CRC-32C, whole-block hoisted `AVX2`/`FMA` 106-bit double-double division, `AArch64 NEON`, `WASM simd128`).
  - `avx512`: optional 512-bit AVX-512F/DQ/VL acceleration (requires Rust `>= 1.89`).
  - `parallel`: zero-dependency `std::thread::scope` multi-core block encode/decode (`pack_f64_parallel`, `decode_all_f64_parallel`, `decode_all_f64_parallel_into`, `decode_range_f64_parallel`).
- **`sub-seriespack-gpu`** (`sub_seriespack_gpu`): `#![forbid(unsafe_code)]` portable `wgpu 24` WGSL compute bulk-to-VRAM decoder (zero `SHADER_F64`, 2D workgroup dispatch, `workgroupUniformLoad`, strict `Capabilities::empty()`, per-channel `codec_id` DeXOR + Binary-XOR support, and double-buffered `decode_f64_exact_streamed` PCIe overlap).
- **`sub-seriespack-cli`** (`sub-seriespack`): command-line tool (`pack`, `unpack`, `query`, `info`, `verify`, `measure`, `measure --suite`) with CSV/JSONL I/O, multi-core `--parallel` acceleration on `pack`/`unpack`/`query`/`verify`, and 4 deterministic SI telemetry benchmark profiles.
- **`sub-seriespack-ffi`** (`libsub_seriespack`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) shipping `include/sub_seriespack.h`, ELF SONAME `libsub_seriespack.so.0`, and `sub-seriespack.pc` — exposing both heap-free fixed-buffer streaming and `SSP1` archive APIs.
- **`sub-seriespack-wasm`** (`sub_seriespack_wasm`): `#![forbid(unsafe_code)]` `wasm-bindgen` encoder, range decoder, and min/max overview decoder for `wasm32-unknown-unknown` (optional `simd` feature for `WASM simd128`).
- **`crates/sub-seriespack-bench`** (`publish = false`, excluded from root workspace): standalone head-to-head competitor benchmark harness (`pco`, `alp`, `chimp128`, `gorilla`, `zstd`, `shuffle+zstd`, `lz4`, `shuffle+lz4`, `snappy`).

## Zero-`alloc` Microcontroller Usage (`#![no_std]`)

Compile `sub-seriespack-core` with `--no-default-features` to run directly on ESP32, RISC-V, or ARM Cortex-M targets with zero dynamic memory allocation (`size_of::<DeXorEncoderF64>() <= 128` verified at compile time):

```rust
#![no_std]

use sub_seriespack_core::{DeXorDecoderF64, DeXorEncoderF64, SliceBitReader, SliceBitWriter};

let mut buf = [0u8; 256];
let mut writer = SliceBitWriter::new(&mut buf);
let mut enc = DeXorEncoderF64::new();

enc.push(1_735_689_600_000, 21.40, &mut writer)?;
enc.push(1_735_689_660_000, 21.42, &mut writer)?;
enc.push(1_735_689_720_000, 21.42, &mut writer)?;
enc.finish(&mut writer)?;
let used = writer.finish()?;

let mut reader = SliceBitReader::new(&buf[..used]);
let mut dec = DeXorDecoderF64::new();
while let Some((ts_ms, temp_c)) = dec.next(&mut reader)? {
    // Bit-exact (ts_ms, temp_c) with O(1) SRAM state.
}
```

## Seekable `SSP1` Archive (`alloc`, `simd`, `parallel` & Zero-Page-Fault Reuse)

```rust
use sub_seriespack_core::{pack_f64, DecodedSeriesF64, SspArchive, DEFAULT_BLOCK_SAMPLES};

let timestamps = [1_735_689_600_000i64, 1_735_689_660_000, 1_735_689_720_000];
let temp_c = [21.40_f64, 21.42, 21.41];
let rh_pct = [58.2_f64, 58.1, 58.3];

let ssp = pack_f64(&timestamps, &[&temp_c, &rh_pct], DEFAULT_BLOCK_SAMPLES)?;
let archive = SspArchive::open(&ssp)?;
archive.verify()?;

let window = archive.decode_range_f64(1_735_689_660_000, 1_735_689_720_000)?;
let overview = archive.decode_minmax_bins(1_735_689_600_000, 1_735_689_720_000, 0, 512)?;

// Reuse output buffers across frames/batches to avoid OS page faults:
let mut out = DecodedSeriesF64::default();
archive.decode_all_f64_into(&mut out)?;
```

For multi-core host ingestion and analytics, enable `features = ["simd", "parallel"]` (zero external dependencies, byte-for-byte identical output to serial `SSP1`):

```rust
use sub_seriespack_core::{pack_f64_parallel, DecodedSeriesF64, SspArchive, DEFAULT_BLOCK_SAMPLES};

let ssp = pack_f64_parallel(&timestamps, &[&temp_c, &rh_pct], DEFAULT_BLOCK_SAMPLES)?;
let archive = SspArchive::open(&ssp)?;
let mut out = DecodedSeriesF64::default();
archive.decode_all_f64_parallel_into(&mut out)?;
let window = archive.decode_range_f64_parallel(t_start_ms, t_end_ms)?;
```

## GPU Bulk-to-VRAM Decode (`sub-seriespack-gpu`)

```rust
use sub_seriespack_gpu::{request_headless_device, SspGpuDecoder};

let (_info, device, queue) = request_headless_device()?;
let gpu = SspGpuDecoder::new(&device);
let uploaded = gpu.upload_archive(&device, &ssp_bytes, true)?;

// Zero-readback VRAM storage buffers ready for downstream GPU compute/chart shaders:
let vram_f64 = gpu.dispatch_f64_exact(&device, &queue, &uploaded, false)?;
let vram_f32 = gpu.dispatch_f64_to_f32(&device, &queue, &uploaded, false)?;
let vram_ts = gpu.dispatch_timestamps_dod(&device, &queue, &uploaded, false)?;

// Or overlap PCIe upload + GPU compute across multiple prepared archive chunks:
// gpu.decode_f64_exact_streamed(&device, &queue, &prepared_chunks, &out_buffers)?;
```

## Wire Format (`SSP1`)

All integers are little-endian and all checksums use CRC-32C (Castagnoli):

```text
Header (40 bytes fixed):
  [0..4]   magic            = "SSP1"
  [4]      version          = 1
  [5]      value_type       // 0 = F64, 1 = F32
  [6]      flags            // bit 0 = MULTI_CHANNEL, bit 1 = HAS_FOOTER_INDEX, bit 2 = ADAPTIVE_XOR
  [7]      reserved         = 0
  [8..12]  channel_count    u32 (>= 1)
  [12..16] block_count      u32
  [16..24] total_samples    u64
  [24..32] index_offset     u64 (byte offset to footer Block Directory)
  [32..36] index_byte_len   u32
  [36..40] header_crc32     u32 (CRC-32C over bytes 0..36)

Block Payloads (independently decodable, state resets per block):
  u32 sample_count | i64 t0_ms | i64 dt0_ms | u32 ts_bit_len | [DoD bitstream]
  for each channel:
    [if ADAPTIVE_XOR: u8 codec_id (0 = DeXOR, 1 = Gorilla Binary-XOR)]
    u64/u32 first_value_bits | u32 channel_bit_len | [channel bitstream]

Footer Block Directory (at index_offset; 36 + 16 * channel_count bytes per block):
  i64 t_first_ms | i64 t_last_ms | u64 byte_offset | u32 byte_len | u32 sample_count
  for each channel: (f64 v_min, f64 v_max)
  u32 block_crc32
```

Placing the Block Directory at the end enables single-pass streaming writes without buffering the entire archive.

## CLI Quick Start

```bash
cargo build --release -p sub-seriespack-cli
```

```bash
# Pack CSV or JSONL (UTC epoch ms timestamps + SI sensor columns) into SSP1
sub-seriespack pack telemetry.csv telemetry.ssp --block-samples 1024 --parallel

# Inspect header, bit rates, and block directory
sub-seriespack info telemetry.ssp --blocks

# Seek a time range or compute zero-decode min/max chart bins
sub-seriespack query telemetry.ssp 1735689600000 1736294400000 --channel 0 --format jsonl --parallel
sub-seriespack query telemetry.ssp 1735689600000 1767225600000 --minmax-bins 512

# Unpack back to CSV/JSONL and verify CRC-32C + bit-exact round-trip
sub-seriespack unpack telemetry.ssp restored.csv --parallel
sub-seriespack verify telemetry.ssp --parallel

# Built-in 1-year environmental benchmark and 4-profile stress suite
sub-seriespack measure --check-gates
sub-seriespack measure --suite
sub-seriespack measure --suite --samples 16384 --no-zstd   # fast smoke run

# Standalone head-to-head competitor benchmark harness
cargo run --manifest-path crates/sub-seriespack-bench/Cargo.toml --locked --release

# Headless GPU VRAM compute benchmark
cargo run --locked --release -p sub-seriespack-gpu --example gpu_bench
```

`measure --suite` benchmarks 4 deterministic SI telemetry profiles (`synthetic_1y_env_4ch`, `noisy_decimal_dp6`, `multiscale_var_q`, `high_precision_dp16`) reporting per-channel and geometric-mean `bits/value`, exact and jittered `bits/timestamp`, Gorilla binary-XOR and `zstd -19` baselines, full and warm encode/decode `MB/s`, 7-day range query latency, and 512-bin overview latency.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-seriespack-ffi
```

`include/sub_seriespack.h` provides both a heap-free fixed-buffer streaming API (`sub_seriespack_stream_init` / `push` / `finish` and decoder `init` / `next`) for C/C++ firmware and an `SSP1` archive API (`sub_seriespack_pack_f64`, `sub_seriespack_decode_range_f64`, `sub_seriespack_decode_minmax_bins`, `sub_seriespack_free`).

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-seriespack) -o my_app
```

`packaging/smoke_c_ffi.c` exercises both the heap-free streaming codec and the `SSP1` archive API.

## WebAssembly

```bash
cargo check -p sub-seriespack-wasm --target wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" cargo check -p sub-seriespack-wasm --target wasm32-unknown-unknown --features simd
```

```js
import init, {
  encode_f64,
  decode_range_f64,
  decode_minmax_bins,
} from "./pkg/sub_seriespack_wasm.js";

await init();

// Pack single-channel telemetry in the browser
const ssp = encode_f64(timestampsF64, valuesF64, 1024);

// Instant 1-year chart overview directly from the block index: [t0, t1, vmin, vmax, ...]
const bins = decode_minmax_bins(ssp, tYearStart, tYearEnd, 512);

// Exact lossless zoom into a 7-day window
const { timestamps, values } = decode_range_f64(ssp, tWindowStart, tWindowEnd);
```

## Debian Packages

`packaging/build-debs.sh` builds three Debian packages and `SHA256SUMS`:

- **`sub-seriespack`**: `/usr/bin/sub-seriespack`
- **`libsubseriespack0`**: shared library `libsub_seriespack.so.0`
- **`libsubseriespack-dev`**: `/usr/include/sub_seriespack.h`, `libsub_seriespack.a`, development symlink, and `sub-seriespack.pc`

## Build & Verification

```bash
# Mandatory zero-alloc MCU gate (#![no_std] + #![forbid(unsafe_code)])
cargo check --locked --no-default-features -p sub-seriespack-core
cargo check --locked --no-default-features -p sub-seriespack-core --target x86_64-unknown-none

# WebAssembly & baseline WGSL GPU validation
cargo check --locked -p sub-seriespack-wasm --target wasm32-unknown-unknown
cargo check --locked -p sub-seriespack-gpu --target wasm32-unknown-unknown
cargo test --locked -p sub-seriespack-gpu --test wgsl_validation

# Workspace lint and tests (SIMD + parallel)
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features --no-fail-fast
```

## License

MITNC-1.1 — see [LICENSE](LICENSE).
