// Entry point: 100% bit-exact SSP1 F32 -> VRAM array<f32> native compute decoder.

@group(0) @binding(2)
var<storage, read_write> out_f32: array<f32>;

fn decimal_to_f32_exact(v_int: vec2<u32>, q: i32) -> u32 {
    if (u64_is_zero(v_int)) {
        return 0u;
    }
    let sign = v_int.y >> 31u;
    let mag = select(v_int, u64_neg(v_int), sign != 0u);
    // Native f32 multiply is 0.5-ULP exact on all GPUs; WGSL f32 divide allows 2.5-ULP rcp,
    // so q < 0 uses exact u32-limb IEEE-754 RNE division for 100% bit-exactness everywhere.
    if (q >= 0 && q <= 10 && mag.y == 0u && mag.x < 0x01000000u) {
        let m = select(f32(mag.x), -f32(mag.x), sign != 0u);
        let v = select(m * POW10_F32[u32(q)], m, q == 0);
        return bitcast<u32>(v);
    }
    return bitcast<u32>(f64_bits_to_f32(decimal_to_f64_bits(v_int, q)));
}

fn compute_alpha_pair_f32_wgsl(prev_bits32: u32, q: i32, delta: u32) -> AlphaPair {
    let prev_bits64 = f32_bits_to_f64_bits(prev_bits32);
    // F32_MAX_EXACT_INT = 2^24 => high 32-bit word must be 0 and low word < 0x01000000.
    let ap = compute_alpha_pair_common(prev_bits64, q, delta, 7u, 1u);
    if (ap.alpha_sign == 0) {
        return ap;
    }
    let mag = select(ap.alpha_scaled, u64_neg(ap.alpha_scaled), ap.alpha_sign < 0);
    if (mag.y != 0u || mag.x >= 0x01000000u) {
        var zero_pair: AlphaPair;
        zero_pair.alpha_sign = 0;
        zero_pair.alpha_scaled = vec2<u32>(0u, 0u);
        return zero_pair;
    }
    return ap;
}

@compute @workgroup_size(64)
fn decode_f32_native(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    var prev_bits: u32 = d.first_lo;
    out_f32[base] = bitcast<f32>(prev_bits);
    if (n == 1u) {
        return;
    }

    var br = br_init(d.payload_byte_off);
    var prev_q: i32 = 0;
    var prev_delta: u32 = 0u;
    var prev_alpha_sign: i32 = 0;
    var prev_alpha_scaled = vec2<u32>(0u, 0u);
    var ex_el: u32 = 1u;
    var ex_streak: u32 = 0u;

    for (var i: u32 = 1u; i < n; i += 1u) {
        // Case 0: exact bit repeat.
        if (br_read_u32(&br, 1u) == 0u) {
            out_f32[base + i] = bitcast<f32>(prev_bits);
            continue;
        }

        // Case 10: reuse (prev_q, prev_delta, prev_alpha).
        if (br_read_u32(&br, 1u) == 0u) {
            let beta = read_suffix_u64(&br, prev_alpha_sign, prev_delta);
            let v_int = u64_add(prev_alpha_scaled, beta);
            prev_bits = decimal_to_f32_exact(v_int, prev_q);
            out_f32[base + i] = bitcast<f32>(prev_bits);
            continue;
        }

        // Case 110: reuse prev_q, new 4-bit delta.
        if (br_read_u32(&br, 1u) == 0u) {
            let delta = br_read_u32(&br, 4u);
            let ap = compute_alpha_pair_f32_wgsl(prev_bits, prev_q, delta);
            let beta = read_suffix_u64(&br, ap.alpha_sign, delta);
            let v_int = u64_add(ap.alpha_scaled, beta);
            prev_bits = decimal_to_f32_exact(v_int, prev_q);
            prev_delta = delta;
            prev_alpha_sign = ap.alpha_sign;
            prev_alpha_scaled = ap.alpha_scaled;
            out_f32[base + i] = bitcast<f32>(prev_bits);
            continue;
        }

        // Case 1110: new 5-bit q + 4-bit delta.
        if (br_read_u32(&br, 1u) == 0u) {
            let q_enc = i32(br_read_u32(&br, 5u));
            let q = q_enc - 20;
            let delta = br_read_u32(&br, 4u);
            let ap = compute_alpha_pair_f32_wgsl(prev_bits, q, delta);
            let beta = read_suffix_u64(&br, ap.alpha_sign, delta);
            let v_int = u64_add(ap.alpha_scaled, beta);
            prev_bits = decimal_to_f32_exact(v_int, q);
            prev_q = q;
            prev_delta = delta;
            prev_alpha_sign = ap.alpha_sign;
            prev_alpha_scaled = ap.alpha_scaled;
            out_f32[base + i] = bitcast<f32>(prev_bits);
            continue;
        }

        // Case 1111: F32 Exception Handler (EX_MAX_EL_F32 = 9).
        let max_code = (1u << ex_el) - 1u;
        let code = br_read_u32(&br, ex_el);
        if (code == max_code) {
            prev_bits = br_read_u32(&br, 32u);
            if (ex_el < 9u) {
                ex_el += 1u;
            }
            ex_streak = 0u;
        } else {
            let limit = i32(1u << (ex_el - 1u)) - 1;
            let es = i32(code) - limit;
            let prev_exp = i32((prev_bits >> 23u) & 0xFFu);
            let new_exp = u32(prev_exp + es);
            let sign = br_read_u32(&br, 1u);
            let frac = br_read_u32(&br, 23u);
            prev_bits = (sign << 31u) | ((new_exp & 0xFFu) << 23u) | (frac & 0x007FFFFFu);
            if (ex_el > 1u) {
                if (abs(es) < i32(1u << (ex_el - 2u))) {
                    ex_streak += 1u;
                    if (ex_streak > 8u) {
                        ex_el -= 1u;
                        ex_streak = 0u;
                    }
                } else {
                    ex_streak = 0u;
                }
            } else {
                ex_streak = 0u;
            }
        }
        out_f32[base + i] = bitcast<f32>(prev_bits);
    }
}
