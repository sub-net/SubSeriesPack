// Shared baseline-portable WGSL 64/128-bit integer, aligned bitstream reader, and exact
// IEEE-754 f64/f32 decimal-reconstruction math for SubSeriesPack (SSP1).
// Requires ZERO GPU extensions (passes naga Capabilities::empty()).

struct BlockChannelDesc {
    payload_byte_off: u32,
    bit_len: u32,
    first_lo: u32,
    first_hi: u32,
    out_offset: u32,
    sample_count: u32,
    flags: u32,
    _pad: u32,
}

@group(0) @binding(0)
var<storage, read> ssp_words: array<u32>;

@group(0) @binding(1)
var<storage, read> descs: array<BlockChannelDesc>;

var<private> L_BAR: array<u32, 16> = array<u32, 16>(
    0u, 4u, 7u, 10u, 14u, 17u, 20u, 24u,
    27u, 30u, 34u, 37u, 40u, 44u, 47u, 50u
);

var<private> POW10_LO: array<u32, 16> = array<u32, 16>(
    1u, 10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u,
    100000000u, 1000000000u, 1410065408u, 1215752192u, 3567587328u, 1316134912u, 276447232u, 2764472320u
);

var<private> POW10_HI: array<u32, 16> = array<u32, 16>(
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 2u, 23u, 232u, 2328u, 23283u, 232830u
);

var<private> POW5_LO: array<u32, 23> = array<u32, 23>(
    1u, 5u, 25u, 125u, 625u, 3125u, 15625u, 78125u,
    390625u, 1953125u, 9765625u, 48828125u, 244140625u, 1220703125u, 1808548329u, 452807053u,
    2264035265u, 2730241733u, 766306777u, 3831533885u, 1977800241u, 1299066613u, 2200365769u
);

var<private> POW5_HI: array<u32, 23> = array<u32, 23>(
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 1u, 7u,
    35u, 177u, 888u, 4440u, 22204u, 111022u, 555111u
);

var<private> POW5_BITS: array<u32, 23> = array<u32, 23>(
    1u, 3u, 5u, 7u, 10u, 12u, 14u, 17u,
    19u, 21u, 24u, 26u, 28u, 31u, 33u, 35u,
    38u, 40u, 42u, 45u, 47u, 49u, 52u
);

var<private> RECIP_LO: array<u32, 23> = array<u32, 23>(
    0u, 3435973836u, 1889785610u, 2370821947u, 3793315115u, 457671715u, 2943117749u, 3849994940u,
    2221002492u, 917808535u, 3186480574u, 3408177918u, 1867548875u, 1270091283u, 157079567u, 984657113u,
    3293438299u, 916763721u, 2451397895u, 3063243173u, 2450594538u, 1960475630u, 3136761009u
);

var<private> RECIP_HI: array<u32, 23> = array<u32, 23>(
    0u, 3435973836u, 2748779069u, 2199023255u, 3518437208u, 2814749767u, 2251799813u, 3602879701u,
    2882303761u, 2305843009u, 3689348814u, 2951479051u, 2361183241u, 3777893186u, 3022314549u, 2417851639u,
    3868562622u, 3094850098u, 2475880078u, 3961408125u, 3169126500u, 2535301200u, 4056481920u
);

// 96-bit ceiling reciprocals ceil(2^(96 + B - 1) / 5^k) for k in 1..=13:
// 3-multiply exact f64 division for all u32 |v_int| < 2^32 (zero remainder check needed).
var<private> R96_W0: array<u32, 14> = array<u32, 14>(
    0u, 3435973837u, 1030792152u, 1683627181u, 3552796948u, 265257181u, 2789186122u,
    1026723959u, 4257353004u, 828902025u, 3044230159u, 4153371046u, 4181690296u, 677750259u
);

var<private> R96_W1: array<u32, 14> = array<u32, 14>(
    0u, 3435973836u, 1889785610u, 2370821947u, 3793315115u, 457671715u, 2943117749u,
    3849994940u, 2221002492u, 917808535u, 3186480574u, 3408177918u, 1867548875u, 1270091283u
);

var<private> R96_W2: array<u32, 14> = array<u32, 14>(
    0u, 3435973836u, 2748779069u, 2199023255u, 3518437208u, 2814749767u, 2251799813u,
    3602879701u, 2882303761u, 2305843009u, 3689348814u, 2951479051u, 2361183241u, 3777893186u
);

// 64-bit ceiling reciprocals ceil(2^(64 + B - 1) / 5^k) for k in 1..=10:
// 2-multiply 0.5-ULP bit-exact f32 division for all |v_int| < 2^24.
var<private> R64_W0: array<u32, 11> = array<u32, 11>(
    0u, 3435973837u, 1889785611u, 2370821948u, 3793315116u, 457671716u,
    2943117750u, 3849994941u, 2221002493u, 917808536u, 3186480575u
);

var<private> R64_W1: array<u32, 11> = array<u32, 11>(
    0u, 3435973836u, 2748779069u, 2199023255u, 3518437208u, 2814749767u,
    2251799813u, 3602879701u, 2882303761u, 2305843009u, 3689348814u
);

var<private> POW10_F32: array<f32, 11> = array<f32, 11>(
    1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0,
    1000000.0, 10000000.0, 100000000.0, 1000000000.0, 10000000000.0
);

// --- 64-bit integer helpers (vec2<u32>: x = lo, y = hi) ---

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let c = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + c);
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x - b.x;
    let borrow = select(0u, 1u, a.x < b.x);
    return vec2<u32>(lo, a.y - b.y - borrow);
}

fn u64_neg(a: vec2<u32>) -> vec2<u32> {
    return u64_sub(vec2<u32>(0u, 0u), a);
}

fn u64_is_zero(a: vec2<u32>) -> bool {
    return (a.x | a.y) == 0u;
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.y < b.y) || (a.y == b.y && a.x < b.x);
}

fn u64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return !u64_lt(a, b);
}

fn u64_clz(a: vec2<u32>) -> u32 {
    if (a.y != 0u) {
        return countLeadingZeros(a.y);
    }
    return 32u + countLeadingZeros(a.x);
}

fn u64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
    }
    if (s < 64u) {
        return vec2<u32>(0u, a.x << (s - 32u));
    }
    return vec2<u32>(0u, 0u);
}

fn u64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) {
        return a;
    }
    if (s < 32u) {
        return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
    }
    if (s < 64u) {
        return vec2<u32>(a.y >> (s - 32u), 0u);
    }
    return vec2<u32>(0u, 0u);
}

fn u32_mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

// Exact 64x64 -> 128-bit product (vec4<u32>: x=w0, y=w1, z=w2, w=w3).
fn u64_mul_128(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let p00 = u32_mul_wide(a.x, b.x);
    let p01 = u32_mul_wide(a.x, b.y);
    let p10 = u32_mul_wide(a.y, b.x);
    let p11 = u32_mul_wide(a.y, b.y);

    let w0 = p00.x;
    let s1a = p00.y + p01.x;
    let c1a = select(0u, 1u, s1a < p00.y);
    let w1 = s1a + p10.x;
    let c1b = select(0u, 1u, w1 < s1a);

    let s2a = p01.y + p10.y;
    let c2a = select(0u, 1u, s2a < p01.y);
    let s2b = s2a + p11.x;
    let c2b = select(0u, 1u, s2b < s2a);
    let w2 = s2b + c1a + c1b;
    let c2c = select(0u, 1u, w2 < s2b);

    let w3 = p11.y + c2a + c2b + c2c;
    return vec4<u32>(w0, w1, w2, w3);
}

fn u128_sub(a: vec4<u32>, b: vec4<u32>) -> vec4<u32> {
    let w0 = a.x - b.x;
    let b0 = select(0u, 1u, a.x < b.x);
    let t1 = a.y - b.y;
    let b1a = select(0u, 1u, a.y < b.y);
    let w1 = t1 - b0;
    let b1b = select(0u, 1u, t1 < b0);
    let b1 = b1a + b1b;
    let t2 = a.z - b.z;
    let b2a = select(0u, 1u, a.z < b.z);
    let w2 = t2 - b1;
    let b2b = select(0u, 1u, t2 < b1);
    let b2 = b2a + b2b;
    let w3 = a.w - b.w - b2;
    return vec4<u32>(w0, w1, w2, w3);
}

fn u128_ge_u64(a: vec4<u32>, b: vec2<u32>) -> bool {
    if ((a.z | a.w) != 0u) {
        return true;
    }
    return u64_ge(vec2<u32>(a.x, a.y), b);
}

fn u128_shl_from_u64(a: vec2<u32>, s: u32) -> vec4<u32> {
    if (s == 0u) {
        return vec4<u32>(a.x, a.y, 0u, 0u);
    }
    if (s < 32u) {
        let rs = 32u - s;
        return vec4<u32>(a.x << s, (a.y << s) | (a.x >> rs), a.y >> rs, 0u);
    }
    if (s == 32u) {
        return vec4<u32>(0u, a.x, a.y, 0u);
    }
    if (s < 64u) {
        let ls = s - 32u;
        let rs = 32u - ls;
        return vec4<u32>(0u, a.x << ls, (a.y << ls) | (a.x >> rs), a.y >> rs);
    }
    if (s == 64u) {
        return vec4<u32>(0u, 0u, a.x, a.y);
    }
    if (s < 96u) {
        let ls = s - 64u;
        let rs = 32u - ls;
        return vec4<u32>(0u, 0u, a.x << ls, (a.y << ls) | (a.x >> rs));
    }
    let ls = s - 96u;
    return vec4<u32>(0u, 0u, 0u, a.x << ls);
}

fn u128_msb(a: vec4<u32>) -> u32 {
    if (a.w != 0u) { return 127u - countLeadingZeros(a.w); }
    if (a.z != 0u) { return 95u - countLeadingZeros(a.z); }
    if (a.y != 0u) { return 63u - countLeadingZeros(a.y); }
    return 31u - countLeadingZeros(a.x);
}

fn u128_bit(a: vec4<u32>, idx: u32) -> u32 {
    let w = idx >> 5u;
    let b = idx & 31u;
    if (w == 0u) { return (a.x >> b) & 1u; }
    if (w == 1u) { return (a.y >> b) & 1u; }
    if (w == 2u) { return (a.z >> b) & 1u; }
    return (a.w >> b) & 1u;
}

fn u128_any_low_bits(a: vec4<u32>, bit_count: u32) -> bool {
    if (bit_count == 0u) { return false; }
    if (bit_count < 32u) {
        return (a.x & ((1u << bit_count) - 1u)) != 0u;
    }
    if (bit_count == 32u) { return a.x != 0u; }
    if (bit_count < 64u) {
        let m = (1u << (bit_count - 32u)) - 1u;
        return a.x != 0u || (a.y & m) != 0u;
    }
    if (bit_count == 64u) { return (a.x | a.y) != 0u; }
    if (bit_count < 96u) {
        let m = (1u << (bit_count - 64u)) - 1u;
        return (a.x | a.y) != 0u || (a.z & m) != 0u;
    }
    if (bit_count == 96u) { return (a.x | a.y | a.z) != 0u; }
    let m = (1u << (bit_count - 96u)) - 1u;
    return (a.x | a.y | a.z) != 0u || (a.w & m) != 0u;
}

fn u128_shr_to_u64(a: vec4<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return vec2<u32>(a.x, a.y); }
    if (s < 32u) {
        let ls = 32u - s;
        return vec2<u32>((a.x >> s) | (a.y << ls), (a.y >> s) | (a.z << ls));
    }
    if (s == 32u) { return vec2<u32>(a.y, a.z); }
    if (s < 64u) {
        let rs = s - 32u;
        let ls = 32u - rs;
        return vec2<u32>((a.y >> rs) | (a.z << ls), (a.z >> rs) | (a.w << ls));
    }
    if (s == 64u) { return vec2<u32>(a.z, a.w); }
    let rs = s - 64u;
    let ls = 32u - rs;
    return vec2<u32>((a.z >> rs) | (a.w << ls), a.w >> rs);
}

// --- Aligned MSB-first Bitstream Reader over ssp_words (1 word load per refill) ---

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

fn br_read_u32(c: ptr<function, BitCursor>, n: u32) -> u32 {
    if (n == 0u) {
        return 0u;
    }
    br_refill(c);
    let val = (*c).acc.y >> (32u - n);
    (*c).acc = u64_shl((*c).acc, n);
    (*c).acc_bits -= n;
    return val;
}

fn br_read_u64(c: ptr<function, BitCursor>, n: u32) -> vec2<u32> {
    if (n == 0u) {
        return vec2<u32>(0u, 0u);
    }
    if (n <= 32u) {
        return vec2<u32>(br_read_u32(c, n), 0u);
    }
    let hi_bits = n - 32u;
    let hi = br_read_u32(c, hi_bits);
    let lo = br_read_u32(c, 32u);
    return vec2<u32>(lo, hi);
}

// --- Exact IEEE-754 f64/f32 arithmetic via u32 limbs (bit-identical to hardware divsd/mulsd) ---

// 3-multiply exact f64 division for u32 mag in 1..2^32 and k in 1..=13 (zero remainder check).
fn fast_f64_div_pow10_u32(sign: u32, mag_u32: u32, k: u32) -> vec2<u32> {
    let b = POW5_BITS[k];
    let lz = countLeadingZeros(mag_u32);
    let m_msb = 31u - lz;
    let m_norm = mag_u32 << lz;

    let p0 = u32_mul_wide(m_norm, R96_W0[k]);
    let p1 = u32_mul_wide(m_norm, R96_W1[k]);
    let p2 = u32_mul_wide(m_norm, R96_W2[k]);

    let w1 = p1.x + p0.y;
    let c1 = select(0u, 1u, w1 < p1.x);
    let s2 = p1.y + p2.x;
    let c2a = select(0u, 1u, s2 < p1.y);
    let w2 = s2 + c1;
    let c2b = select(0u, 1u, w2 < s2);
    let w3 = p2.y + c2a + c2b;

    var exp_unbiased = i32(m_msb) - i32(b - 1u) - i32(k);
    var sig: vec2<u32>;
    var rb: u32;
    if ((w3 & 0x80000000u) != 0u) {
        sig = vec2<u32>((w3 << 21u) | (w2 >> 11u), w3 >> 11u);
        rb = (w2 >> 10u) & 1u;
    } else {
        exp_unbiased -= 1;
        sig = vec2<u32>((w3 << 22u) | (w2 >> 10u), w3 >> 10u);
        rb = (w2 >> 9u) & 1u;
    }

    if (rb != 0u) {
        sig = u64_add(sig, vec2<u32>(1u, 0u));
        if (sig.y >= 0x00200000u) {
            sig = u64_shr(sig, 1u);
            exp_unbiased += 1;
        }
    }

    let exp_biased = u32(exp_unbiased + 1023);
    let hi = (sign << 31u) | ((exp_biased & 0x7FFu) << 20u) | (sig.y & 0x000FFFFFu);
    return vec2<u32>(sig.x, hi);
}

// 2-multiply 0.5-ULP exact f32 division for mag_u32 in 1..2^24 and k in 1..=10.
fn fast_f32_div_pow10_u32(sign: u32, mag_u32: u32, k: u32) -> u32 {
    let b = POW5_BITS[k];
    let lz = countLeadingZeros(mag_u32);
    let m_msb = 31u - lz;
    let m_norm = mag_u32 << lz;

    let p0 = u32_mul_wide(m_norm, R64_W0[k]);
    let p1 = u32_mul_wide(m_norm, R64_W1[k]);
    let w1 = p1.x + p0.y;
    let c1 = select(0u, 1u, w1 < p1.x);
    let w2 = p1.y + c1;

    var exp_unbiased = i32(m_msb) - i32(b - 1u) - i32(k);
    var sig: u32;
    var rb: u32;
    if ((w2 & 0x80000000u) != 0u) {
        sig = w2 >> 8u;
        rb = (w2 >> 7u) & 1u;
    } else {
        exp_unbiased -= 1;
        sig = w2 >> 7u;
        rb = (w2 >> 6u) & 1u;
    }

    if (rb != 0u) {
        sig += 1u;
        if (sig >= 0x01000000u) {
            sig = sig >> 1u;
            exp_unbiased += 1;
        }
    }

    let exp_biased = u32(exp_unbiased + 127);
    return (sign << 31u) | ((exp_biased & 0xFFu) << 23u) | (sig & 0x007FFFFFu);
}

// General exact IEEE-754 f64 bits for `(-1)^sign * (mag * 2^e2_offset) * 10^exp10`,
// `mag` in `1..2^53`, `exp10` in `-22..=22`.
fn exact_scale_pow10_f64(sign: u32, mag: vec2<u32>, e2_offset: i32, exp10: i32) -> vec2<u32> {
    if (u64_is_zero(mag)) {
        return vec2<u32>(0u, sign << 31u);
    }
    let m_msb = 63u - u64_clz(mag);
    if (m_msb >= 53u) {
        return vec2<u32>(0u, sign << 31u);
    }
    var sig: vec2<u32>;
    var exp_unbiased: i32;

    if (exp10 == 0) {
        exp_unbiased = i32(m_msb) + e2_offset;
        sig = u64_shl(mag, 52u - m_msb);
    } else if (exp10 > 0) {
        let k = u32(exp10);
        let p5 = vec2<u32>(POW5_LO[k], POW5_HI[k]);
        let prod = u64_mul_128(mag, p5);
        let p_msb = u128_msb(prod);
        exp_unbiased = i32(p_msb) + e2_offset + exp10;
        if (p_msb <= 52u) {
            sig = u64_shl(vec2<u32>(prod.x, prod.y), 52u - p_msb);
        } else {
            let sh = p_msb - 52u;
            sig = u128_shr_to_u64(prod, sh);
            let round_bit = u128_bit(prod, sh - 1u);
            let sticky = u128_any_low_bits(prod, sh - 1u);
            if (round_bit != 0u && (sticky || (sig.x & 1u) != 0u)) {
                sig = u64_add(sig, vec2<u32>(1u, 0u));
                if (sig.y >= 0x00200000u) {
                    sig = u64_shr(sig, 1u);
                    exp_unbiased += 1;
                }
            }
        }
    } else {
        let k = u32(-exp10);
        let d = vec2<u32>(POW5_LO[k], POW5_HI[k]);
        let b = POW5_BITS[k];
        let recip = vec2<u32>(RECIP_LO[k], RECIP_HI[k]);

        let m_norm = u64_shl(mag, 63u - m_msb);
        let d_norm = u64_shl(d, 63u - (b - 1u));
        let mr = u64_mul_128(m_norm, recip);
        let h = vec2<u32>(mr.z, mr.w);

        var s_shift: u32;
        var q_est: vec2<u32>;
        if (u64_ge(m_norm, d_norm)) {
            exp_unbiased = i32(m_msb) - i32(b - 1u) + e2_offset + exp10;
            s_shift = 53u + (b - 1u) - m_msb;
            q_est = u64_shr(h, 10u);
        } else {
            exp_unbiased = i32(m_msb) - i32(b - 1u) + e2_offset + exp10 - 1;
            s_shift = 54u + (b - 1u) - m_msb;
            q_est = u64_shr(h, 9u);
        }

        let num = u128_shl_from_u64(mag, s_shift);
        let p = u64_mul_128(q_est, d);
        var rem = u128_sub(num, p);
        if (u128_ge_u64(rem, d)) {
            q_est = u64_add(q_est, vec2<u32>(1u, 0u));
            rem = u128_sub(rem, vec4<u32>(d.x, d.y, 0u, 0u));
        }

        sig = u64_shr(q_est, 1u);
        let round_bit = q_est.x & 1u;
        let sticky = (rem.x | rem.y | rem.z | rem.w) != 0u;
        if (round_bit != 0u && (sticky || (sig.x & 1u) != 0u)) {
            sig = u64_add(sig, vec2<u32>(1u, 0u));
            if (sig.y >= 0x00200000u) {
                sig = u64_shr(sig, 1u);
                exp_unbiased += 1;
            }
        }
    }

    let exp_biased = u32(exp_unbiased + 1023);
    let hi = (sign << 31u) | ((exp_biased & 0x7FFu) << 20u) | (sig.y & 0x000FFFFFu);
    return vec2<u32>(sig.x, hi);
}

// Reconstruct exact IEEE-754 f64 bits from signed two's-complement v_int (|v_int| < 2^53) and q in -20..=11.
fn decimal_to_f64_bits(v_int: vec2<u32>, q: i32) -> vec2<u32> {
    if (u64_is_zero(v_int)) {
        return vec2<u32>(0u, 0u);
    }
    let sign = v_int.y >> 31u;
    let mag = select(v_int, u64_neg(v_int), sign != 0u);
    // Hot path: 3-multiply 96-bit reciprocal for all u32 magnitudes with q in -13..-1.
    if (q < 0 && q >= -13 && mag.y == 0u) {
        return fast_f64_div_pow10_u32(sign, mag.x, u32(-q));
    }
    return exact_scale_pow10_f64(sign, mag, 0, q);
}

// Convert IEEE-754 f64 bits (vec2<u32>) to exact IEEE-754 f32 (round-to-nearest-even).
fn f64_bits_to_f32(bits: vec2<u32>) -> f32 {
    let sign = bits.y & 0x80000000u;
    let exp64 = (bits.y >> 20u) & 0x7FFu;
    let frac_hi = bits.y & 0x000FFFFFu;
    let frac_lo = bits.x;

    if (exp64 == 0x7FFu) {
        if ((frac_hi | frac_lo) == 0u) {
            return bitcast<f32>(sign | 0x7F800000u);
        }
        let payload = ((frac_hi << 3u) | (frac_lo >> 29u)) | 0x00400000u;
        return bitcast<f32>(sign | 0x7F800000u | (payload & 0x007FFFFFu));
    }
    if (exp64 == 0u) {
        return bitcast<f32>(sign);
    }

    let exp32_signed = i32(exp64) - 1023 + 127;
    if (exp32_signed >= 255) {
        return bitcast<f32>(sign | 0x7F800000u);
    }

    let sig53 = vec2<u32>(frac_lo, frac_hi | 0x00100000u);
    if (exp32_signed <= 0) {
        let sub_shift = u32(1 - exp32_signed) + 29u;
        if (sub_shift >= 55u) {
            return bitcast<f32>(sign);
        }
        let q = u64_shr(sig53, sub_shift);
        let round_bit = u64_shr(sig53, sub_shift - 1u).x & 1u;
        let low_mask = u64_sub(u64_shl(vec2<u32>(1u, 0u), sub_shift - 1u), vec2<u32>(1u, 0u));
        let sticky = ((sig53.x & low_mask.x) | (sig53.y & low_mask.y)) != 0u;
        var mant = q.x;
        if (round_bit != 0u && (sticky || (mant & 1u) != 0u)) {
            mant += 1u;
        }
        return bitcast<f32>(sign | mant);
    }

    var mant = ((frac_hi << 3u) | (frac_lo >> 29u)) & 0x007FFFFFu;
    let round_bit = (frac_lo >> 28u) & 1u;
    let sticky = (frac_lo & 0x0FFFFFFFu) != 0u;
    var exp32 = u32(exp32_signed);
    if (round_bit != 0u && (sticky || (mant & 1u) != 0u)) {
        mant += 1u;
        if (mant >= 0x00800000u) {
            mant = 0u;
            exp32 += 1u;
            if (exp32 >= 255u) {
                return bitcast<f32>(sign | 0x7F800000u);
            }
        }
    }
    return bitcast<f32>(sign | (exp32 << 23u) | mant);
}

// Widen exact IEEE-754 f32 bits to IEEE-754 f64 bits.
fn f32_bits_to_f64_bits(bits32: u32) -> vec2<u32> {
    let sign = bits32 & 0x80000000u;
    let exp32 = (bits32 >> 23u) & 0xFFu;
    let frac32 = bits32 & 0x007FFFFFu;

    if (exp32 == 0xFFu) {
        let hi = sign | 0x7FF00000u | (frac32 >> 3u);
        let lo = frac32 << 29u;
        return vec2<u32>(lo, hi);
    }
    if (exp32 == 0u) {
        if (frac32 == 0u) {
            return vec2<u32>(0u, sign);
        }
        let lz = countLeadingZeros(frac32) - 8u;
        let norm = (frac32 << lz) & 0x007FFFFFu;
        let exp64 = (1023u - 126u) - lz;
        let hi = sign | (exp64 << 20u) | (norm >> 3u);
        let lo = norm << 29u;
        return vec2<u32>(lo, hi);
    }
    let exp64 = exp32 + (1023u - 127u);
    let hi = sign | (exp64 << 20u) | (frac32 >> 3u);
    let lo = frac32 << 29u;
    return vec2<u32>(lo, hi);
}

struct AlphaPair {
    alpha_sign: i32,
    alpha_scaled: vec2<u32>,
}

fn compute_alpha_pair_common(prev_bits: vec2<u32>, q: i32, delta: u32, max_delta: u32, max_exact_hi: u32) -> AlphaPair {
    var zero_pair: AlphaPair;
    zero_pair.alpha_sign = 0;
    zero_pair.alpha_scaled = vec2<u32>(0u, 0u);

    let exp_raw = (prev_bits.y >> 20u) & 0x7FFu;
    let frac_hi = prev_bits.y & 0x000FFFFFu;
    let frac_lo = prev_bits.x;

    if (exp_raw == 0x7FFu || exp_raw == 0u || delta > max_delta) {
        return zero_pair;
    }

    let exp10 = -(q + i32(delta));
    if (exp10 < -22 || exp10 > 22) {
        return zero_pair;
    }

    let sign = prev_bits.y >> 31u;
    let sig53 = vec2<u32>(frac_lo, frac_hi | 0x00100000u);
    let e2_offset = i32(exp_raw) - 1023 - 52;

    let approx_exp2 = (i32(exp_raw) - 1023) + (exp10 * 332) / 100;
    if (approx_exp2 > 60 || approx_exp2 < -40) {
        return zero_pair;
    }

    let scaled = exact_scale_pow10_f64(sign, sig53, e2_offset, exp10);
    let s_exp = i32((scaled.y >> 20u) & 0x7FFu) - 1023;
    if (s_exp >= 52 || s_exp < -1) {
        return zero_pair;
    }

    let s_sig = vec2<u32>(scaled.x, (scaled.y & 0x000FFFFFu) | 0x00100000u);
    var mag_int: vec2<u32>;
    let eps_thresh = vec2<u32>(9007199u, 0u);

    if (s_exp == -1) {
        let two53 = vec2<u32>(0u, 0x00200000u);
        let dist = u64_sub(two53, s_sig);
        if (u64_ge(eps_thresh, dist)) {
            mag_int = vec2<u32>(1u, 0u);
        } else {
            return zero_pair;
        }
    } else {
        let f_bits = u32(52 - s_exp);
        mag_int = u64_shr(s_sig, f_bits);
        let one_f = u64_shl(vec2<u32>(1u, 0u), f_bits);
        let mask = u64_sub(one_f, vec2<u32>(1u, 0u));
        let frac = vec2<u32>(s_sig.x & mask.x, s_sig.y & mask.y);
        if (!u64_is_zero(frac)) {
            let rem_up = u64_sub(one_f, frac);
            let scaled_dist = u64_shl(rem_up, u32(s_exp + 1));
            if (u64_ge(eps_thresh, scaled_dist)) {
                mag_int = u64_add(mag_int, vec2<u32>(1u, 0u));
            }
        }
    }

    if (u64_is_zero(mag_int)) {
        return zero_pair;
    }

    let p10 = vec2<u32>(POW10_LO[delta], POW10_HI[delta]);
    let prod = u64_mul_128(mag_int, p10);
    if ((prod.z | prod.w) != 0u || prod.y >= max_exact_hi) {
        return zero_pair;
    }
    let mag_scaled = vec2<u32>(prod.x, prod.y);

    var res: AlphaPair;
    if (sign != 0u) {
        res.alpha_sign = -1;
        res.alpha_scaled = u64_neg(mag_scaled);
    } else {
        res.alpha_sign = 1;
        res.alpha_scaled = mag_scaled;
    }
    return res;
}

fn read_suffix_u64(c: ptr<function, BitCursor>, alpha_sign: i32, delta: u32) -> vec2<u32> {
    if (delta == 0u || delta > 15u) {
        return vec2<u32>(0u, 0u);
    }
    let width = L_BAR[delta];
    var is_neg: bool;
    var mag: vec2<u32>;
    if (alpha_sign == 0) {
        is_neg = br_read_u32(c, 1u) != 0u;
        mag = br_read_u64(c, width);
    } else {
        is_neg = alpha_sign < 0;
        mag = br_read_u64(c, width);
    }
    let limit = vec2<u32>(POW10_LO[delta], POW10_HI[delta]);
    if (u64_ge(mag, limit)) {
        return vec2<u32>(0u, 0u);
    }
    return select(mag, u64_neg(mag), is_neg);
}
