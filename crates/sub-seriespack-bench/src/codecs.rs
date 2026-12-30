//! Bit-exact competitor codecs for head-to-head benchmarking against SubSeriesPack.
//!
//! All codecs operate on `&[f64]` column slices and guarantee 100% IEEE-754 `to_bits()`
//! lossless reconstruction.

use sub_seriespack_core::{
    BitReader, BitWriter, DeXorValueStateF64, SliceBitReader, VecBitWriter,
};

/// Shared codec trait for column-wise `f64` value compression benchmarks.
pub trait ValueCodec {
    fn name(&self) -> &'static str;
    fn is_no_std(&self) -> &'static str;
    fn is_o1_sram(&self) -> &'static str;
    fn is_streaming(&self) -> &'static str;
    fn is_seekable(&self) -> &'static str;

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String>;
    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String>;
}

// ============================================================================
// 1. SubSeriesPack raw `#![no_std]` streaming DeXOR (values only, no container)
// ============================================================================

pub struct StreamDeXorCodec;

impl ValueCodec for StreamDeXorCodec {
    fn name(&self) -> &'static str {
        "SubSeriesPack (stream DeXOR)"
    }
    fn is_no_std(&self) -> &'static str {
        "yes (0-alloc)"
    }
    fn is_o1_sram(&self) -> &'static str {
        "yes (<=128 B)"
    }
    fn is_streaming(&self) -> &'static str {
        "yes"
    }
    fn is_seekable(&self) -> &'static str {
        "via SSP1"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(values.len() * 2 + 12);
        let first_bits = values[0].to_bits();
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());
        out.extend_from_slice(&first_bits.to_le_bytes());

        let mut bw = VecBitWriter::with_capacity(values.len() * 2);
        let mut state = DeXorValueStateF64::new();
        state.init_first_encoder(first_bits);
        for &v in &values[1..] {
            state.encode_next(v, &mut bw).map_err(|e| e.to_string())?;
        }
        let payload = bw.finish();
        out.extend_from_slice(&payload);
        Ok(out)
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        if encoded.len() < 12 {
            return Err("stream-dexor buffer too short".into());
        }
        let count = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
        if count != expected_len {
            return Err(format!("stream-dexor count mismatch: {count} vs {expected_len}"));
        }
        let first_bits = u64::from_le_bytes([
            encoded[4], encoded[5], encoded[6], encoded[7], encoded[8], encoded[9], encoded[10],
            encoded[11],
        ]);
        let mut out = Vec::with_capacity(count);
        out.push(f64::from_bits(first_bits));

        let mut br = SliceBitReader::new(&encoded[12..]);
        let mut state = DeXorValueStateF64::new();
        state.init_first(first_bits);
        for _ in 1..count {
            let v = state.decode_next(&mut br).map_err(|e| e.to_string())?;
            out.push(v);
        }
        Ok(out)
    }
}

// ============================================================================
// 2. Pcodec (`pco` 1.1.0): default level and level=0 fast
// ============================================================================

pub struct PcoCodec {
    pub label: &'static str,
    pub level: usize,
}

impl ValueCodec for PcoCodec {
    fn name(&self) -> &'static str {
        self.label
    }
    fn is_no_std(&self) -> &'static str {
        "no"
    }
    fn is_o1_sram(&self) -> &'static str {
        "no (chunked)"
    }
    fn is_streaming(&self) -> &'static str {
        "chunked"
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        let cfg = pco::ChunkConfig::default().with_compression_level(self.level);
        pco::standalone::simple_compress(values, &cfg).map_err(|e| e.to_string())
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        let out = pco::standalone::simple_decompress::<f64>(encoded).map_err(|e| e.to_string())?;
        if out.len() != expected_len {
            return Err(format!("pco decoded len {} != {expected_len}", out.len()));
        }
        Ok(out)
    }
}

// ============================================================================
// 3. ALP (`alp` 0.0.6) + tight Frame-of-Reference bitpacking + exact patches
// ============================================================================

pub struct AlpForCodec;

impl ValueCodec for AlpForCodec {
    fn name(&self) -> &'static str {
        "alp+for"
    }
    fn is_no_std(&self) -> &'static str {
        "no"
    }
    fn is_o1_sram(&self) -> &'static str {
        "no (1024-vec)"
    }
    fn is_streaming(&self) -> &'static str {
        "chunked"
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        let chunk_sz = alp::ENCODE_CHUNK_SIZE;
        let mut out = Vec::with_capacity(values.len() * 3 + 16);
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());

        for chunk in values.chunks(chunk_sz) {
            let (exp, encoded_ints, patch_indices, patch_values, _chunk_offsets) =
                alp::encode(chunk, None);

            // Frame-of-Reference bounds on the 1024-element i64 vector.
            let mut min_v = i64::MAX;
            let mut max_v = i64::MIN;
            for &v in &encoded_ints {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let span: u64 = (max_v as u64).wrapping_sub(min_v as u64);
            let bit_width: u8 = if span == 0 {
                0
            } else {
                (64 - span.leading_zeros()) as u8
            };

            out.push(exp.e);
            out.push(exp.f);
            out.push(bit_width);
            out.push(0); // reserved
            out.extend_from_slice(&min_v.to_le_bytes());
            out.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
            out.extend_from_slice(&(patch_indices.len() as u16).to_le_bytes());

            // Tightly bit-pack `encoded_ints[i] - min_v` at `bit_width` bits each.
            if bit_width > 0 {
                let packed_bytes = (chunk.len() * (bit_width as usize)).div_ceil(8);
                let mut bw = VecBitWriter::with_capacity(packed_bytes);
                for &v in &encoded_ints {
                    let delta = (v as u64).wrapping_sub(min_v as u64);
                    bw.write_bits(delta, bit_width).map_err(|e| e.to_string())?;
                }
                let bytes = bw.finish();
                out.extend_from_slice(&bytes);
            }

            // Patch table: local u16 index + exact raw f64 bits.
            for (&idx, &val) in patch_indices.iter().zip(patch_values.iter()) {
                out.extend_from_slice(&(idx as u16).to_le_bytes());
                out.extend_from_slice(&val.to_bits().to_le_bytes());
            }
        }
        Ok(out)
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        if encoded.len() < 4 {
            return Err("alp+for buffer too short".into());
        }
        let total = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
        if total != expected_len {
            return Err(format!("alp+for length mismatch: {total} vs {expected_len}"));
        }
        let mut out = vec![0.0f64; total];
        let mut int_scratch = Vec::with_capacity(alp::ENCODE_CHUNK_SIZE);
        let mut pos = 4usize;
        let mut written = 0usize;

        while written < total {
            if pos + 16 > encoded.len() {
                return Err("alp+for truncated chunk header".into());
            }
            let exp = alp::Exponents {
                e: encoded[pos],
                f: encoded[pos + 1],
            };
            let bit_width = encoded[pos + 2];
            let min_v = i64::from_le_bytes([
                encoded[pos + 4],
                encoded[pos + 5],
                encoded[pos + 6],
                encoded[pos + 7],
                encoded[pos + 8],
                encoded[pos + 9],
                encoded[pos + 10],
                encoded[pos + 11],
            ]);
            let chunk_len = u16::from_le_bytes([encoded[pos + 12], encoded[pos + 13]]) as usize;
            let patch_count = u16::from_le_bytes([encoded[pos + 14], encoded[pos + 15]]) as usize;
            pos += 16;

            if written + chunk_len > total {
                return Err("alp+for chunk length overflow".into());
            }

            int_scratch.clear();
            if bit_width == 0 {
                int_scratch.resize(chunk_len, min_v);
            } else {
                let packed_bytes = (chunk_len * (bit_width as usize)).div_ceil(8);
                if pos + packed_bytes > encoded.len() {
                    return Err("alp+for truncated bitpacked payload".into());
                }
                let mut br = SliceBitReader::new(&encoded[pos..pos + packed_bytes]);
                pos += packed_bytes;
                for _ in 0..chunk_len {
                    let delta = br.read_bits(bit_width).map_err(|e| e.to_string())?;
                    int_scratch.push((min_v as u64).wrapping_add(delta) as i64);
                }
            }

            let out_slice = &mut out[written..written + chunk_len];
            alp::decode_into(&int_scratch, exp, out_slice);

            let patch_bytes = patch_count * 10;
            if pos + patch_bytes > encoded.len() {
                return Err("alp+for truncated patches".into());
            }
            for _ in 0..patch_count {
                let idx = u16::from_le_bytes([encoded[pos], encoded[pos + 1]]) as usize;
                let bits = u64::from_le_bytes([
                    encoded[pos + 2],
                    encoded[pos + 3],
                    encoded[pos + 4],
                    encoded[pos + 5],
                    encoded[pos + 6],
                    encoded[pos + 7],
                    encoded[pos + 8],
                    encoded[pos + 9],
                ]);
                pos += 10;
                if idx >= chunk_len {
                    return Err("alp+for patch index out of bounds".into());
                }
                out_slice[idx] = f64::from_bits(bits);
            }

            written += chunk_len;
        }
        Ok(out)
    }
}

// ============================================================================
// 4. Gorilla (Pelkonen et al., VLDB 2015) — bit-exact N=1 binary XOR reference
// ============================================================================

pub struct GorillaCodec;

impl ValueCodec for GorillaCodec {
    fn name(&self) -> &'static str {
        "gorilla"
    }
    fn is_no_std(&self) -> &'static str {
        "yes (0-alloc)"
    }
    fn is_o1_sram(&self) -> &'static str {
        "yes (<=64 B)"
    }
    fn is_streaming(&self) -> &'static str {
        "yes"
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(values.len() * 6 + 12);
        let first = values[0].to_bits();
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());
        out.extend_from_slice(&first.to_le_bytes());

        let mut bw = VecBitWriter::with_capacity(values.len() * 6);
        let mut prev = first;
        let mut prev_leading: u32 = u32::MAX;
        let mut prev_trailing: u32 = 0;

        for &v in &values[1..] {
            let cur = v.to_bits();
            let xor = cur ^ prev;
            if xor == 0 {
                bw.write_bit(false).map_err(|e| e.to_string())?;
            } else {
                let leading = xor.leading_zeros().min(31);
                let trailing = xor.trailing_zeros();
                if prev_leading != u32::MAX && leading >= prev_leading && trailing >= prev_trailing
                {
                    let meaningful = (64 - prev_leading - prev_trailing) as u8;
                    bw.write_bits(0b10, 2).map_err(|e| e.to_string())?;
                    bw.write_bits(xor >> prev_trailing, meaningful)
                        .map_err(|e| e.to_string())?;
                } else {
                    let meaningful = (64 - leading - trailing) as u8;
                    // Control `11` (2b) + leading (5b) + (meaningful - 1) (6b) = 13 bits.
                    let hdr = (0b11u64 << 11)
                        | (u64::from(leading) << 6)
                        | u64::from(meaningful - 1);
                    bw.write_bits(hdr, 13).map_err(|e| e.to_string())?;
                    bw.write_bits(xor >> trailing, meaningful)
                        .map_err(|e| e.to_string())?;
                    prev_leading = leading;
                    prev_trailing = trailing;
                }
            }
            prev = cur;
        }
        out.extend_from_slice(&bw.finish());
        Ok(out)
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        if encoded.len() < 12 {
            return Err("gorilla buffer too short".into());
        }
        let count = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
        if count != expected_len {
            return Err(format!("gorilla count mismatch: {count} vs {expected_len}"));
        }
        let first = u64::from_le_bytes([
            encoded[4], encoded[5], encoded[6], encoded[7], encoded[8], encoded[9], encoded[10],
            encoded[11],
        ]);
        let mut out = Vec::with_capacity(count);
        out.push(f64::from_bits(first));

        let mut br = SliceBitReader::new(&encoded[12..]);
        let mut prev = first;
        let mut prev_leading: u32 = 0;
        let mut prev_trailing: u32 = 0;

        for _ in 1..count {
            if !br.read_bit().map_err(|e| e.to_string())? {
                out.push(f64::from_bits(prev));
            } else {
                let new_window = br.read_bit().map_err(|e| e.to_string())?;
                if new_window {
                    let meta = br.read_bits(11).map_err(|e| e.to_string())?;
                    let leading = (meta >> 6) as u32;
                    let meaningful = ((meta & 0x3F) as u32) + 1;
                    prev_leading = leading;
                    prev_trailing = 64 - leading - meaningful;
                }
                let meaningful = (64 - prev_leading - prev_trailing) as u8;
                let sig = br.read_bits(meaningful).map_err(|e| e.to_string())?;
                let xor = sig << prev_trailing;
                prev ^= xor;
                out.push(f64::from_bits(prev));
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 5. Chimp128 (Liakos et al., VLDB 2022) — bit-exact N=128 sliding-window XOR
// ============================================================================

const CHIMP_LEADING_REP: [u8; 65] = [
    0, 0, 0, 0, 0, 0, 0, 0, // 0..7   -> 0 (0)
    1, 1, 1, 1, // 8..11  -> 1 (8)
    2, 2, 2, 2, // 12..15 -> 2 (12)
    3, 3, // 16..17 -> 3 (16)
    4, 4, // 18..19 -> 4 (18)
    5, 5, // 20..21 -> 5 (20)
    6, 6, // 22..23 -> 6 (22)
    7, 7, 7, 7, 7, 7, 7, 7, // 24..31 -> 7 (24)
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7,
];

const CHIMP_LEADING_ROUND: [u32; 8] = [0, 8, 12, 16, 18, 20, 22, 24];

/// Threshold from Chimp128 paper (`6 + log2(128) = 13` trailing zeros to justify 7-bit ring index + 6-bit len).
const CHIMP128_THRESHOLD: u32 = 13;
const CHIMP128_HASH_BITS: u32 = 14;
const CHIMP128_HASH_MASK: usize = (1 << CHIMP128_HASH_BITS) - 1;

pub struct Chimp128Codec;

impl ValueCodec for Chimp128Codec {
    fn name(&self) -> &'static str {
        "chimp128"
    }
    fn is_no_std(&self) -> &'static str {
        "yes (w/ ~33 KiB)"
    }
    fn is_o1_sram(&self) -> &'static str {
        "no (~33 KiB)"
    }
    fn is_streaming(&self) -> &'static str {
        "yes"
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(values.len() * 5 + 12);
        let first = values[0].to_bits();
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());
        out.extend_from_slice(&first.to_le_bytes());

        let mut bw = VecBitWriter::with_capacity(values.len() * 5);
        let mut ring = [0u64; 128];
        let mut indices = vec![u32::MAX; 1 << CHIMP128_HASH_BITS];
        ring[0] = first;
        indices[(first as usize) & CHIMP128_HASH_MASK] = 0;

        let mut prev_leading: u32 = u32::MAX;

        for (i, &v) in values.iter().enumerate().skip(1) {
            let cur = v.to_bits();
            let key = (cur as usize) & CHIMP128_HASH_MASK;
            let cand_idx = indices[key];

            let (best_idx, xor, trailing) = if cand_idx != u32::MAX && (i as u32) - cand_idx <= 128
            {
                let cand_val = ring[(cand_idx as usize) & 127];
                let x = cur ^ cand_val;
                let tz = x.trailing_zeros();
                if x == 0 || tz > CHIMP128_THRESHOLD {
                    (cand_idx as usize & 127, x, tz)
                } else {
                    let p_idx = (i - 1) & 127;
                    let px = cur ^ ring[p_idx];
                    (p_idx, px, px.trailing_zeros())
                }
            } else {
                let p_idx = (i - 1) & 127;
                let px = cur ^ ring[p_idx];
                (p_idx, px, px.trailing_zeros())
            };

            if xor == 0 {
                // Flag `00` (2b) + ring index (7b) = 9 bits.
                bw.write_bits(best_idx as u64, 9).map_err(|e| e.to_string())?;
                prev_leading = u32::MAX;
            } else {
                let lead_code = CHIMP_LEADING_REP[xor.leading_zeros() as usize];
                let lead_round = CHIMP_LEADING_ROUND[lead_code as usize];
                if trailing > CHIMP128_THRESHOLD {
                    let sig_bits = (64 - lead_round - trailing) as u8;
                    // Flag `01` (2b) + ring_idx (7b) + lead_code (3b) + (sig_bits - 1) (6b) = 18 bits.
                    let hdr = (0b01u64 << 16)
                        | ((best_idx as u64) << 9)
                        | (u64::from(lead_code) << 6)
                        | u64::from(sig_bits - 1);
                    bw.write_bits(hdr, 18).map_err(|e| e.to_string())?;
                    bw.write_bits(xor >> trailing, sig_bits)
                        .map_err(|e| e.to_string())?;
                    prev_leading = u32::MAX;
                } else {
                    // Use immediate previous value for cases `10` and `11` (saves 7-bit ring index).
                    let px = cur ^ ring[(i - 1) & 127];
                    let p_lead_code = CHIMP_LEADING_REP[px.leading_zeros() as usize];
                    let p_lead_round = CHIMP_LEADING_ROUND[p_lead_code as usize];
                    if p_lead_round == prev_leading {
                        let sig_bits = (64 - prev_leading) as u8;
                        bw.write_bits(0b10, 2).map_err(|e| e.to_string())?;
                        bw.write_bits(px, sig_bits).map_err(|e| e.to_string())?;
                    } else {
                        let sig_bits = (64 - p_lead_round) as u8;
                        let hdr = (0b11u64 << 3) | u64::from(p_lead_code);
                        bw.write_bits(hdr, 5).map_err(|e| e.to_string())?;
                        bw.write_bits(px, sig_bits).map_err(|e| e.to_string())?;
                        prev_leading = p_lead_round;
                    }
                }
            }

            ring[i & 127] = cur;
            indices[key] = i as u32;
        }
        out.extend_from_slice(&bw.finish());
        Ok(out)
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        if expected_len == 0 {
            return Ok(Vec::new());
        }
        if encoded.len() < 12 {
            return Err("chimp128 buffer too short".into());
        }
        let count = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) as usize;
        if count != expected_len {
            return Err(format!("chimp128 count mismatch: {count} vs {expected_len}"));
        }
        let first = u64::from_le_bytes([
            encoded[4], encoded[5], encoded[6], encoded[7], encoded[8], encoded[9], encoded[10],
            encoded[11],
        ]);
        let mut out = Vec::with_capacity(count);
        out.push(f64::from_bits(first));

        let mut br = SliceBitReader::new(&encoded[12..]);
        let mut ring = [0u64; 128];
        ring[0] = first;
        let mut prev_leading: u32 = 0;

        for i in 1..count {
            let flag = br.read_bits(2).map_err(|e| e.to_string())?;
            let val = match flag {
                0b00 => {
                    let idx = br.read_bits(7).map_err(|e| e.to_string())? as usize;
                    ring[idx]
                }
                0b01 => {
                    let meta = br.read_bits(16).map_err(|e| e.to_string())?;
                    let idx = ((meta >> 9) & 0x7F) as usize;
                    let lead_code = ((meta >> 6) & 0x7) as usize;
                    let sig_bits = ((meta & 0x3F) as u32) + 1;
                    let lead_round = CHIMP_LEADING_ROUND[lead_code];
                    let trailing = 64 - lead_round - sig_bits;
                    let sig = br.read_bits(sig_bits as u8).map_err(|e| e.to_string())?;
                    ring[idx] ^ (sig << trailing)
                }
                0b10 => {
                    let sig_bits = (64 - prev_leading) as u8;
                    let xor = br.read_bits(sig_bits).map_err(|e| e.to_string())?;
                    ring[(i - 1) & 127] ^ xor
                }
                0b11 => {
                    let lead_code = br.read_bits(3).map_err(|e| e.to_string())? as usize;
                    let lead_round = CHIMP_LEADING_ROUND[lead_code];
                    prev_leading = lead_round;
                    let sig_bits = (64 - lead_round) as u8;
                    let xor = br.read_bits(sig_bits).map_err(|e| e.to_string())?;
                    ring[(i - 1) & 127] ^ xor
                }
                _ => unreachable!(),
            };
            ring[i & 127] = val;
            out.push(f64::from_bits(val));
        }
        Ok(out)
    }
}

// ============================================================================
// 6. Byte helpers: raw LE f64 <-> byte slice & 8-byte Parquet BYTE_STREAM_SPLIT
// ============================================================================

fn f64_to_le_bytes(values: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn le_bytes_to_f64(bytes: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
    if bytes.len() != expected_len * 8 {
        return Err(format!(
            "raw byte length {} != expected {}",
            bytes.len(),
            expected_len * 8
        ));
    }
    let mut out = Vec::with_capacity(expected_len);
    let (chunks, _) = bytes.as_chunks::<8>();
    for &chunk in chunks {
        out.push(f64::from_bits(u64::from_le_bytes(chunk)));
    }
    Ok(out)
}

/// 8-byte transpose (`BYTE_STREAM_SPLIT`): groups byte `k` of all `N` floats contiguously.
fn byte_shuffle_f64(values: &[f64]) -> Vec<u8> {
    let n = values.len();
    let mut out = vec![0u8; n * 8];
    let (l0, rest) = out.split_at_mut(n);
    let (l1, rest) = rest.split_at_mut(n);
    let (l2, rest) = rest.split_at_mut(n);
    let (l3, rest) = rest.split_at_mut(n);
    let (l4, rest) = rest.split_at_mut(n);
    let (l5, rest) = rest.split_at_mut(n);
    let (l6, l7) = rest.split_at_mut(n);
    for (i, &v) in values.iter().enumerate() {
        let b = v.to_bits().to_le_bytes();
        l0[i] = b[0];
        l1[i] = b[1];
        l2[i] = b[2];
        l3[i] = b[3];
        l4[i] = b[4];
        l5[i] = b[5];
        l6[i] = b[6];
        l7[i] = b[7];
    }
    out
}

fn byte_unshuffle_f64(shuffled: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
    if shuffled.len() != expected_len * 8 {
        return Err(format!(
            "shuffled length {} != expected {}",
            shuffled.len(),
            expected_len * 8
        ));
    }
    let n = expected_len;
    let l0 = &shuffled[0..n];
    let l1 = &shuffled[n..2 * n];
    let l2 = &shuffled[2 * n..3 * n];
    let l3 = &shuffled[3 * n..4 * n];
    let l4 = &shuffled[4 * n..5 * n];
    let l5 = &shuffled[5 * n..6 * n];
    let l6 = &shuffled[6 * n..7 * n];
    let l7 = &shuffled[7 * n..8 * n];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bits = u64::from_le_bytes([l0[i], l1[i], l2[i], l3[i], l4[i], l5[i], l6[i], l7[i]]);
        out.push(f64::from_bits(bits));
    }
    Ok(out)
}

// ============================================================================
// 7. Zstd (`zstd` 0.14.6): raw levels 3/19 + shuffle+zstd-3
// ============================================================================

pub struct ZstdCodec {
    pub label: &'static str,
    pub level: i32,
    pub shuffle: bool,
}

impl ValueCodec for ZstdCodec {
    fn name(&self) -> &'static str {
        self.label
    }
    fn is_no_std(&self) -> &'static str {
        "no (C libzstd)"
    }
    fn is_o1_sram(&self) -> &'static str {
        "no (window)"
    }
    fn is_streaming(&self) -> &'static str {
        if self.shuffle { "block" } else { "yes" }
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        let raw = if self.shuffle {
            byte_shuffle_f64(values)
        } else {
            f64_to_le_bytes(values)
        };
        zstd::bulk::compress(&raw, self.level).map_err(|e| e.to_string())
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        let raw = zstd::bulk::decompress(encoded, expected_len * 8).map_err(|e| e.to_string())?;
        if self.shuffle {
            byte_unshuffle_f64(&raw, expected_len)
        } else {
            le_bytes_to_f64(&raw, expected_len)
        }
    }
}

// ============================================================================
// 8. LZ4 (`lz4_flex` 1.0.1): raw + shuffle+lz4
// ============================================================================

pub struct Lz4Codec {
    pub label: &'static str,
    pub shuffle: bool,
}

impl ValueCodec for Lz4Codec {
    fn name(&self) -> &'static str {
        self.label
    }
    fn is_no_std(&self) -> &'static str {
        "yes (alloc)"
    }
    fn is_o1_sram(&self) -> &'static str {
        "no (64 KiB)"
    }
    fn is_streaming(&self) -> &'static str {
        "block"
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        let raw = if self.shuffle {
            byte_shuffle_f64(values)
        } else {
            f64_to_le_bytes(values)
        };
        Ok(lz4_flex::block::compress_prepend_size(&raw))
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        let raw = lz4_flex::block::decompress_size_prepended(encoded).map_err(|e| e.to_string())?;
        if self.shuffle {
            byte_unshuffle_f64(&raw, expected_len)
        } else {
            le_bytes_to_f64(&raw, expected_len)
        }
    }
}

// ============================================================================
// 9. Snappy (`snap` 1.1.2): raw
// ============================================================================

pub struct SnappyCodec;

impl ValueCodec for SnappyCodec {
    fn name(&self) -> &'static str {
        "snappy"
    }
    fn is_no_std(&self) -> &'static str {
        "no"
    }
    fn is_o1_sram(&self) -> &'static str {
        "no (hash tbl)"
    }
    fn is_streaming(&self) -> &'static str {
        "block"
    }
    fn is_seekable(&self) -> &'static str {
        "no"
    }

    fn encode(&self, values: &[f64]) -> Result<Vec<u8>, String> {
        let raw = f64_to_le_bytes(values);
        let mut enc = snap::raw::Encoder::new();
        enc.compress_vec(&raw).map_err(|e| e.to_string())
    }

    fn decode(&self, encoded: &[u8], expected_len: usize) -> Result<Vec<f64>, String> {
        let mut dec = snap::raw::Decoder::new();
        let raw = dec.decompress_vec(encoded).map_err(|e| e.to_string())?;
        le_bytes_to_f64(&raw, expected_len)
    }
}

/// Returns the ordered list of all column-wise competitor codecs.
pub fn all_column_codecs() -> Vec<Box<dyn ValueCodec>> {
    vec![
        Box::new(StreamDeXorCodec),
        Box::new(PcoCodec {
            label: "pco-default",
            level: pco::DEFAULT_COMPRESSION_LEVEL,
        }),
        Box::new(PcoCodec {
            label: "pco-fast (L0)",
            level: 0,
        }),
        Box::new(AlpForCodec),
        Box::new(Chimp128Codec),
        Box::new(GorillaCodec),
        Box::new(ZstdCodec {
            label: "shuffle+zstd-3",
            level: 3,
            shuffle: true,
        }),
        Box::new(ZstdCodec {
            label: "zstd-3",
            level: 3,
            shuffle: false,
        }),
        Box::new(ZstdCodec {
            label: "zstd-19",
            level: 19,
            shuffle: false,
        }),
        Box::new(Lz4Codec {
            label: "shuffle+lz4",
            shuffle: true,
        }),
        Box::new(Lz4Codec {
            label: "lz4",
            shuffle: false,
        }),
        Box::new(SnappyCodec),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_codecs_bit_exact_on_decimal_and_edge_floats() {
        let mut vals: Vec<f64> = (0..1500)
            .map(|i| ((20.0 + ((i % 97) as f64) * 0.03) * 100.0).round() / 100.0)
            .collect();
        // Inject pathological IEEE-754 edge cases (except NaN for pco if needed — test finite extremes + -0.0).
        vals[10] = 0.0;
        vals[11] = -0.0;
        vals[12] = f64::MIN_POSITIVE;
        vals[13] = f64::from_bits(1); // smallest subnormal
        vals[14] = -1.2345678901234567e12;
        vals[15] = 987654.3210987654;

        for codec in all_column_codecs() {
            let encoded = codec.encode(&vals).unwrap_or_else(|e| {
                panic!("{} encode failed: {e}", codec.name());
            });
            let decoded = codec.decode(&encoded, vals.len()).unwrap_or_else(|e| {
                panic!("{} decode failed: {e}", codec.name());
            });
            assert_eq!(decoded.len(), vals.len(), "{}", codec.name());
            for (i, (&a, &b)) in vals.iter().zip(decoded.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{} mismatch at index {i}: {a} (0x{:016x}) != {b} (0x{:016x})",
                    codec.name(),
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
    }
}
