// Entry point: 100% bit-exact SSP1 Delta-of-Delta i64 UTC ms timestamps -> VRAM array<vec2<u32>>.
// Pure baseline WGSL (Capabilities::empty()), aligned bitstream refills, and
// 128-byte coalesced GDDR6X shared-memory tile writes.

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

var<workgroup> tile_lo: array<u32, 1088>;
var<workgroup> tile_hi: array<u32, 1088>;
var<workgroup> wg_out_off: array<u32, 64>;
var<workgroup> wg_cnt: array<u32, 64>;
var<workgroup> wg_max: array<u32, 64>;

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
    word_pos: u32,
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

fn br_init(byte_offset: u32, bit_len: u32) -> BitCursor {
    var c: BitCursor;
    let byte_end = byte_offset + ((bit_len + 7u) >> 3u);
    let wl = min(arrayLength(&ssp_words), (byte_end + 3u) >> 2u);
    let wi = byte_offset >> 2u;
    let rem = byte_offset & 3u;
    var raw: u32 = 0u;
    if (wi < wl) {
        raw = ssp_words[wi];
    }
    let w0 = bswap32(raw);
    c.word_pos = wi + 1u;
    c.word_len = wl;
    c.acc = vec2<u32>(0u, w0 << (rem << 3u));
    c.acc_bits = (4u - rem) << 3u;
    return c;
}

fn br_refill(c: ptr<function, BitCursor>) {
    if ((*c).acc_bits <= 32u) {
        let wp = (*c).word_pos;
        var raw: u32 = 0u;
        if (wp < (*c).word_len) {
            raw = ssp_words[wp];
        }
        let w = bswap32(raw);
        (*c).word_pos = wp + 1u;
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
fn decode_timestamps_dod(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let idx = (wg_id.y * num_wgs.x + wg_id.x) * 64u + lid;
    let is_valid = idx < arrayLength(&descs);

    var n: u32 = 0u;
    var payload_off: u32 = 0u;
    var payload_bits: u32 = 0u;
    var t0 = vec2<u32>(0u, 0u);
    var delta = vec2<u32>(0u, 0u);

    if (is_valid) {
        let d = descs[idx];
        n = d.sample_count;
        payload_off = d.payload_byte_off;
        payload_bits = d.ts_bit_len;
        t0 = vec2<u32>(d.t0_lo, d.t0_hi);
        delta = vec2<u32>(d.dt0_lo, d.dt0_hi);
        wg_out_off[lid] = d.out_offset;
        wg_cnt[lid] = n;
        wg_max[lid] = n;
    } else {
        wg_out_off[lid] = 0u;
        wg_cnt[lid] = 0u;
        wg_max[lid] = 0u;
    }

    workgroupBarrier();
    if (lid < 32u) { wg_max[lid] = max(wg_max[lid], wg_max[lid + 32u]); }
    workgroupBarrier();
    if (lid < 16u) { wg_max[lid] = max(wg_max[lid], wg_max[lid + 16u]); }
    workgroupBarrier();
    if (lid < 8u) { wg_max[lid] = max(wg_max[lid], wg_max[lid + 8u]); }
    workgroupBarrier();
    if (lid < 4u) { wg_max[lid] = max(wg_max[lid], wg_max[lid + 4u]); }
    workgroupBarrier();
    if (lid < 2u) { wg_max[lid] = max(wg_max[lid], wg_max[lid + 2u]); }
    workgroupBarrier();
    if (lid == 0u) { wg_max[0] = max(wg_max[0], wg_max[1]); }
    let max_n = workgroupUniformLoad(&wg_max[0]);

    var br = br_init(payload_off, payload_bits);
    var ts = t0;

    let my_row = lid * 17u;
    let grp = lid >> 4u;
    let lane = lid & 15u;
    let row_start = grp * 16u;

    var i: u32 = 0u;
    for (var tile_base: u32 = 0u; tile_base < max_n; tile_base += 16u) {
        if (is_valid && i < n) {
            let tile_end = min(tile_base + 16u, n);
            if (i == 0u) {
                tile_lo[my_row] = ts.x;
                tile_hi[my_row] = ts.y;
                i = 1u;
            }
            if (i == 1u && i < tile_end) {
                ts = u64_add(t0, delta);
                tile_lo[my_row + 1u] = ts.x;
                tile_hi[my_row + 1u] = ts.y;
                i = 2u;
            }
            while (i < tile_end) {
                br_refill(&br);
                let lz = countLeadingZeros(br.acc.y);
                let max_burst = min(tile_end - i, min(lz, br.acc_bits));
                if (max_burst > 0u) {
                    br.acc = u64_shl(br.acc, max_burst);
                    br.acc_bits -= max_burst;
                    for (var k: u32 = 0u; k < max_burst; k += 1u) {
                        ts = u64_add(ts, delta);
                        let slot = my_row + (i - tile_base);
                        tile_lo[slot] = ts.x;
                        tile_hi[slot] = ts.y;
                        i += 1u;
                    }
                    continue;
                }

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
                    if (code == 0u || code > 52u) {
                        i = n;
                        break;
                    }
                    let bit_len = code + 12u;
                    let zz = br_read_u64(&br, bit_len);
                    dod = zigzag_decode_u64(zz);
                }
                delta = u64_add(delta, dod);
                ts = u64_add(ts, delta);
                let slot = my_row + (i - tile_base);
                tile_lo[slot] = ts.x;
                tile_hi[slot] = ts.y;
                i += 1u;
            }
        }

        workgroupBarrier();
        let g_idx = tile_base + lane;
        for (var k: u32 = 0u; k < 16u; k += 1u) {
            let row = row_start + k;
            if (g_idx < wg_cnt[row]) {
                let src = row * 17u + lane;
                out_ts[wg_out_off[row] + g_idx] = vec2<u32>(tile_lo[src], tile_hi[src]);
            }
        }
        workgroupBarrier();
    }
}
