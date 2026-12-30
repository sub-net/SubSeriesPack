# SubSeriesPack

**SubSeriesPack** (`SSP1`, `v0.2.0`) is a `#![no_std]` pure-Rust lossless streaming time-series codec combining **DeXOR** decimal-space XOR floating-point compression (`arxiv:2601.00695`) with Gorilla-style delta-of-delta UTC millisecond timestamps, a seekable block directory, and an opt-in zero-dependency `parallel` multi-core block engine.

- **Canonical repository:** <https://git.exil.es/algo/SubSeriesPack>
- **GitHub mirror:** <https://github.com/sub-net/SubSeriesPack> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Why DeXOR?

Standard IEEE-754 binary XOR codecs (Gorilla, Chimp128) degrade on decimal sensor readings such as `21.4 °C`, `21.5 °C`, or `6.235 pH` because `0.1` has a repeating binary mantissa (`0.00011001100...₂`), destroying trailing-zero runs.

SubSeriesPack implements **DeXOR** (*DeXOR: Enabling XOR in Decimal Space for Streaming Lossless Compression of Floating-point Data*, `arxiv:2601.00695`, 2026):

- **Global-aligned decimal coordinate system:** extracts the longest common decimal prefix between consecutive readings and encodes only the scaled integer suffix with fixed bit widths, eliminating binary-decimal mantissa tail noise in strictly `O(1)` per-stream state.
- **100% bit-exact IEEE-754 lossless:** every decimal step is verified against exact `to_bits()` reconstruction; high-precision non-decimal values, subnormals, `-0.0`, `±Infinity`, and canonical/payload `NaN` bit patterns fall back to an exponential-subtraction exception handler.
- **Delta-of-delta timestamps:** `i64` UTC epoch milliseconds cost `~1.12 bits/timestamp` on constant-cadence telemetry and `~2.01 bits/timestamp` on jittered schedules with outage gaps.
- **Seekable `SSP1` block archive:** fixed-count independently decodable blocks with a footer Block Directory (`t_first_ms`, `t_last_ms`, per-channel `v_min`/`v_max`, CRC-32C) allow `O(log B)` time-range queries (`0.27 ms` for a 7-day slice from a 1-year archive) and zero-decode min/max overview downsampling (`0.0125 ms` for 512 bins).

The core codec is original `#![no_std]`, `#![forbid(unsafe_code)]` Rust with zero external compression crates.

## Benchmarks (`v0.2.0`, `linux-amd64` CI)

Measured in release mode on the `linux-amd64` CI runner via `crates/sub-seriespack-bench` (`100%` IEEE-754 `to_bits()` lossless verified for every codec on identical column-major `f64` arrays; `MB/s` computed over raw `f64` value bytes):

### Head-to-Head Values-Only Compression & Throughput

| Profile | Metric | **SSP1 1-Core** | **SSP1 `parallel`** | `pco-default` | `alp+for` | `chimp128` | `gorilla` | `zstd-19` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`synthetic_1y_env_4ch`** (`525,600 × 4 ch`) | b/val (geo / comb) | **4.89 / 5.39** | **4.89 / 5.39** | 2.86 / 3.04 | 7.67 / 8.00 | 13.31 / 13.62 | 33.41 / 37.62 | 4.33 / 4.94 |
| | Encode MB/s | **238.9** | **2,462.6** | 140.5 | 285.9 | 611.5 | 352.3 | 1.7 |
| | Decode MB/s | **373.1** *(stream **517.4**)* | **2,078.9** | 661.7 | 1,276.2 | 684.1 | 413.0 | 1,067.3 |
| **`noisy_decimal_dp6`** (`262,144 × 4 ch`) | b/val (geo / comb) | **15.83 / 15.98** | **15.83 / 15.98** | 11.58 / 11.77 | 14.41 / 14.49 | 33.05 / 33.68 | 57.41 / 57.60 | 19.16 / 19.33 |
| | Encode MB/s | **162.8** | **1,324.5** | 83.8 | 252.6 | 344.7 | 496.8 | 2.7 |
| | Decode MB/s | **450.5** | **1,846.8** | 679.5 | 1,299.1 | 444.7 | 391.8 | 492.4 |
| **`multiscale_var_q`** (`262,144 × 4 ch`) | b/val (geo / comb) | **18.49 / 19.27** | **18.49 / 19.27** | 18.17 / 19.31 | 32.63 / 32.78 | 38.16 / 38.31 | 64.57 / 64.57 | 16.43 / 16.89 |
| | Encode MB/s | **106.7** | **1,056.8** | 53.6 | 198.3 | 344.5 | 694.5 | 2.3 |
| | Decode MB/s | **326.4** | **1,482.5** | 471.8 | 1,019.4 | 431.1 | 480.7 | 507.6 |
| **`high_precision_dp16`** (`262,144 × 4 ch`) | b/val (geo / comb) | 57.64 / 57.65 | 57.64 / 57.65 | 35.59 / 36.62 | 55.25 / 55.47 | 45.30 / 45.43 | 46.96 / 47.24 | 42.71 / 43.96 |
| | Encode MB/s | **248.6** *(stream **341.5**)* | **1,547.4** | 155.8 | 153.6 | 396.0 | 529.2 | 3.8 |
| | Decode MB/s | **312.4** *(stream **379.4**)* | **1,452.1** | 1,146.3 | 949.7 | 547.6 | 442.3 | 453.4 |

### Random-Seek Latency (7-Day / `10,080`-Point Slice from 1-Year `synthetic_1y_env_4ch`)

| Operation | Latency (ms) | Speedup vs Non-Seekable Codecs |
|---|---:|---|
| **SSP1 512-bin 1-year overview** (zero-decode block index) | **`0.0125 ms`** | **268×–637× faster** than every competitor |
| **SSP1 7-day ch0 seek** (warm / open+seek, `O(log B)`) | **`0.2663 ms`** / **`0.2924 ms`** | **12.6×** vs `alp+for` (`3.35 ms`), **24×** vs `pco-default` (`6.49 ms`), **29×** vs `chimp128` (`7.84 ms`), **30×** vs `gorilla` (`7.96 ms`) |

## Crates

- **`sub-seriespack-core`** (`sub_seriespack_core`): `#![no_std]`, `#![forbid(unsafe_code)]`. Compiles with **zero heap allocation (`--no-default-features`)** for bare-metal microcontrollers (ESP32, ARM Cortex-M, RISC-V) using `<= 128 bytes` of SRAM per stream. Default `alloc` adds the seekable `SSP1` multi-channel archive, `O(log B)` range queries, and min/max envelope rollups. Opt-in `parallel` (`features = ["parallel"]`) adds zero-dependency `std::thread::scope` multi-core block encode/decode.
- **`sub-seriespack-cli`** (`sub-seriespack`): command-line tool (`pack`, `unpack`, `query`, `info`, `verify`, `measure`, `measure --suite`) with CSV/JSONL I/O and 4 deterministic SI telemetry benchmark profiles.
- **`sub-seriespack-ffi`** (`libsub_seriespack`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) shipping `include/sub_seriespack.h`, ELF SONAME `libsub_seriespack.so.0`, and `sub-seriespack.pc` — exposing both heap-free fixed-buffer streaming and `SSP1` archive APIs.
- **`sub-seriespack-wasm`** (`sub_seriespack_wasm`): `#![forbid(unsafe_code)]` `wasm-bindgen` encoder, range decoder, and min/max overview decoder for `wasm32-unknown-unknown`.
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

## Seekable `SSP1` Archive (`alloc` & Opt-In `parallel`)

```rust
use sub_seriespack_core::{pack_f64, SspArchive, DEFAULT_BLOCK_SAMPLES};

let timestamps = [1_735_689_600_000i64, 1_735_689_660_000, 1_735_689_720_000];
let temp_c = [21.40_f64, 21.42, 21.41];
let rh_pct = [58.2_f64, 58.1, 58.3];

let ssp = pack_f64(&timestamps, &[&temp_c, &rh_pct], DEFAULT_BLOCK_SAMPLES)?;
let archive = SspArchive::open(&ssp)?;
archive.verify()?;

let window = archive.decode_range_f64(1_735_689_660_000, 1_735_689_720_000)?;
let overview = archive.decode_minmax_bins(1_735_689_600_000, 1_735_689_720_000, 0, 512)?;
```

For multi-core host ingestion and analytics, enable `features = ["parallel"]` (zero external dependencies, `#![forbid(unsafe_code)]`, byte-for-byte identical output to serial `SSP1`):

```rust
use sub_seriespack_core::{pack_f64_parallel, SspArchive, DEFAULT_BLOCK_SAMPLES};

let ssp = pack_f64_parallel(&timestamps, &[&temp_c, &rh_pct], DEFAULT_BLOCK_SAMPLES)?;
let archive = SspArchive::open(&ssp)?;
let full = archive.decode_all_f64_parallel()?;
let window = archive.decode_range_f64_parallel(t_start_ms, t_end_ms)?;
```

## Wire Format (`SSP1`)

All integers are little-endian and all checksums use CRC-32C (Castagnoli):

```text
Header (40 bytes fixed):
  [0..4]   magic            = "SSP1"
  [4]      version          = 1
  [5]      value_type       // 0 = F64, 1 = F32
  [6]      flags            // bit 0 = MULTI_CHANNEL, bit 1 = HAS_FOOTER_INDEX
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
    u64/u32 first_value_bits | u32 channel_bit_len | [DeXOR bitstream]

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
sub-seriespack pack telemetry.csv telemetry.ssp --block-samples 1024

# Inspect header, bit rates, and block directory
sub-seriespack info telemetry.ssp --blocks

# Seek a time range or compute zero-decode min/max chart bins
sub-seriespack query telemetry.ssp 1735689600000 1736294400000 --channel 0 --format jsonl
sub-seriespack query telemetry.ssp 1735689600000 1767225600000 --minmax-bins 512

# Unpack back to CSV/JSONL and verify CRC-32C + bit-exact round-trip
sub-seriespack unpack telemetry.ssp restored.csv
sub-seriespack verify telemetry.ssp

# Built-in 1-year environmental benchmark and 4-profile stress suite
sub-seriespack measure --check-gates
sub-seriespack measure --suite
sub-seriespack measure --suite --samples 16384 --no-zstd   # fast smoke run

# Standalone head-to-head competitor benchmark harness
cargo run --manifest-path crates/sub-seriespack-bench/Cargo.toml --locked --release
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
# Mandatory zero-alloc MCU gate
cargo check --locked --no-default-features -p sub-seriespack-core
cargo check --locked --no-default-features -p sub-seriespack-core --target x86_64-unknown-none

# WebAssembly target check
cargo check --locked -p sub-seriespack-wasm --target wasm32-unknown-unknown

# Workspace lint and tests (including opt-in `parallel` feature)
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features --no-fail-fast
```

## License

MIT-NC — see [LICENSE](LICENSE).
