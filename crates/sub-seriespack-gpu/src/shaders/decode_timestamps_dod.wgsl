// Entry point: 100% bit-exact SSP1 Delta-of-Delta i64 UTC ms timestamps -> VRAM array<vec2<u32>>.
// Pure baseline WGSL (Capabilities::empty()), 1 thread per independent SSP1 block.

struct BlockTsDesc {
    payload_byte_off: u32,
    ts_bit_len: u32,
    t0_lo: u32,
    t0_hi: u32,
    dt0_lo: u32,
    dt0_hi: u32,
    out_offset: u32,
    sample_count: u32,
}

@group(0) @binding(0)
var<storage, read> ssp_words: array<u32>;

@group(0) @binding(1)
var<storage, read> descs: array<BlockTsDesc>;

@group(0) @binding(2)
var<storage, read_write> out_ts: array<vec2<u32>>;

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let c = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + c);
}

fn u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s < 32u) { return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s))); }
    if (s < 64u) { return vec2<u32>(0u, a.x << (s - 32u)); }
    return vec2<u32>(0u, 0u);
}

fn u64_shr1(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>((a.x >> 1u) | (a.y << 31u), a.y >> 1u);
}

fn i32_to_u64(v: i32) -> vec2<u32> {
    let lo = bitcast<u32>(v);
    let hi = select(0u, 0xFFFFFFFFu, v < 0);
    return vec2<u32>(lo, hi);
}

fn zigzag_decode_u64(zz: vec2<u32>) -> vec2<u32> {
    let shifted = u64_shr1(zz);
    let mask = select(0u, 0xFFFFFFFFu, (zz.x & 1u) != 0u);
    return vec2<u32>(shifted.x ^ mask, shifted.y ^ mask);
}

struct BitCursor {
    byte_pos: u32,
    word_len: u32,
    acc: vec2<u32>,
    acc_bits: u32,
}

fn bswap32(x: u32) -> u32 {
    return ((x & 0x000000FFu) << 24u)
        | ((x & 0x0000FF00u) << 8u)
        | ((x & 0x00FF0000u) >> 8u)
        | ((x & 0xFF000000u) >> 24u);
}

fn load_be_u32(byte_pos: u32, word_len: u32) -> u32 {
    let wi = byte_pos >> 2u;
    let rem = byte_pos & 3u;
    let w0 = select(0u, ssp_words[wi], wi < word_len);
    if (rem == 0u) {
        return bswap32(w0);
    }
    let w1 = select(0u, ssp_words[wi + 1u], wi + 1u < word_len);
    let sh = rem << 3u;
    return bswap32((w0 >> sh) | (w1 << (32u - sh)));
}

fn br_refill(c: ptr<function, BitCursor>) {
    if ((*c).acc_bits <= 32u) {
        let w = load_be_u32((*c).byte_pos, (*c).word_len);
        (*c).byte_pos += 4u;
        let shift = 32u - (*c).acc_bits;
        let added = u64_shl(vec2<u32>(w, 0u), shift);
        (*c).acc = vec2<u32>((*c).acc.x | added.x, (*c).acc.y | added.y);
        (*c).acc_bits += 32u;
    }
}

fn br_read_u32(c: ptr<function, BitCursor>, n: u32) -> u32 {
    if (n == 0u) { return 0u; }
    br_refill(c);
    let val = (*c).acc.y >> (32u - n);
    (*c).acc = u64_shl((*c).acc, n);
    (*c).acc_bits -= n;
    return val;
}

fn br_read_u64(c: ptr<function, BitCursor>, n: u32) -> vec2<u32> {
    if (n == 0u) { return vec2<u32>(0u, 0u); }
    if (n <= 32u) { return vec2<u32>(br_read_u32(c, n), 0u); }
    let hi = br_read_u32(c, n - 32u);
    let lo = br_read_u32(c, 32u);
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(64)
fn decode_timestamps_dod(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&descs)) {
        return;
    }
    let d = descs[idx];
    let n = d.sample_count;
    if (n == 0u) {
        return;
    }

    let base = d.out_offset;
    let t0 = vec2<u32>(d.t0_lo, d.t0_hi);
    out_ts[base] = t0;
    if (n == 1u) {
        return;
    }

    var delta = vec2<u32>(d.dt0_lo, d.dt0_hi);
    var ts = u64_add(t0, delta);
    out_ts[base + 1u] = ts;
    if (n == 2u) {
        return;
    }

    var br: BitCursor;
    br.byte_pos = d.payload_byte_off;
    br.word_len = arrayLength(&ssp_words);
    br.acc = vec2<u32>(0u, 0u);
    br.acc_bits = 0u;

    var i: u32 = 2u;
    while (i < n) {
        br_refill(&br);
        // Fast burst for consecutive `0` (dod == 0) bits in top 32 bits!
        let lz = countLeadingZeros(br.acc.y);
        let max_burst = min(n - i, min(lz, br.acc_bits));
        if (max_burst > 0u) {
            br.acc = u64_shl(br.acc, max_burst);
            br.acc_bits -= max_burst;
            for (var k: u32 = 0u; k < max_burst; k += 1u) {
                ts = u64_add(ts, delta);
                out_ts[base + i] = ts;
                i += 1u;
            }
            continue;
        }

        // First bit is 1: consume it and check prefix bucket.
        let _b0 = br_read_u32(&br, 1u);
        var dod = vec2<u32>(0u, 0u);
        if (br_read_u32(&br, 1u) == 0u) {
            let p = i32(br_read_u32(&br, 7u)) - 63;
            dod = i32_to_u64(p);
        } else if (br_read_u32(&br, 1u) == 0u) {
            let p = i32(br_read_u32(&br, 9u)) - 255;
            dod = i32_to_u64(p);
        } else if (br_read_u32(&br, 1u) == 0u) {
            let p = i32(br_read_u32(&br, 12u)) - 2047;
            dod = i32_to_u64(p);
        } else {
            let code = br_read_u32(&br, 6u);
            let bit_len = code + 12u;
            let zz = br_read_u64(&br, bit_len);
            dod = zigzag_decode_u64(zz);
        }
        delta = u64_add(delta, dod);
        ts = u64_add(ts, delta);
        out_ts[base + i] = ts;
        i += 1u;
    }
}
