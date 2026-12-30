// Entry point: Fast SSP1 F64 -> VRAM array<f32> direct tensor/chart decode.
// Uses native f32 hardware ALU on Case 10 hot paths (when |v_int| < 2^24 and |q| <= 10)
// and lazily materializes exact f64 state only on Case 110/1110/1111 transitions.

@group(0) @binding(2)
var<storage, read_write> out_f32: array<f32>;

fn decimal_to_f32_fast(v_int: vec2<u32>, q: i32) -> f32 {
    if (u64_is_zero(v_int)) {
        return 0.0;
    }
    let sign = v_int.y >> 31u;
    let mag = select(v_int, u64_neg(v_int), sign != 0u);
    if (mag.y == 0u && mag.x < 0x01000000u && q >= -10 && q <= 10) {
        let m = select(f32(mag.x), -f32(mag.x), sign != 0u);
        if (q == 0) {
            return m;
        }
        if (q > 0) {
            return m * POW10_F32[u32(q)];
        }
        return m / POW10_F32[u32(-q)];
    }
    return f64_bits_to_f32(decimal_to_f64_bits(v_int, q));
}

@compute @workgroup_size(64)
fn decode_f64_to_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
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
    var prev_bits = vec2<u32>(d.first_lo, d.first_hi);
    var prev_f32 = f64_bits_to_f32(prev_bits);
    var prev_bits_dirty = false;
    var prev_v_int = vec2<u32>(0u, 0u);

    out_f32[base] = prev_f32;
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
            out_f32[base + i] = prev_f32;
            continue;
        }

        // Case 10: reuse (prev_q, prev_delta, prev_alpha) — native f32 hot path!
        if (br_read_u32(&br, 1u) == 0u) {
            let beta = read_suffix_u64(&br, prev_alpha_sign, prev_delta);
            prev_v_int = u64_add(prev_alpha_scaled, beta);
            prev_f32 = decimal_to_f32_fast(prev_v_int, prev_q);
            prev_bits_dirty = true;
            out_f32[base + i] = prev_f32;
            continue;
        }

        // Materialize exact prev_bits lazily before Case 110 / 1110 / 1111 transitions.
        if (prev_bits_dirty) {
            prev_bits = decimal_to_f64_bits(prev_v_int, prev_q);
            prev_bits_dirty = false;
        }

        // Case 110: reuse prev_q, new 4-bit delta.
        if (br_read_u32(&br, 1u) == 0u) {
            let delta = br_read_u32(&br, 4u);
            let ap = compute_alpha_pair_common(prev_bits, prev_q, delta, 15u, 0x00200000u);
            let beta = read_suffix_u64(&br, ap.alpha_sign, delta);
            prev_v_int = u64_add(ap.alpha_scaled, beta);
            prev_f32 = decimal_to_f32_fast(prev_v_int, prev_q);
            prev_bits_dirty = true;
            prev_delta = delta;
            prev_alpha_sign = ap.alpha_sign;
            prev_alpha_scaled = ap.alpha_scaled;
            out_f32[base + i] = prev_f32;
            continue;
        }

        // Case 1110: new 5-bit q + 4-bit delta.
        if (br_read_u32(&br, 1u) == 0u) {
            let q_enc = i32(br_read_u32(&br, 5u));
            let q = q_enc - 20;
            let delta = br_read_u32(&br, 4u);
            let ap = compute_alpha_pair_common(prev_bits, q, delta, 15u, 0x00200000u);
            let beta = read_suffix_u64(&br, ap.alpha_sign, delta);
            prev_v_int = u64_add(ap.alpha_scaled, beta);
            prev_f32 = decimal_to_f32_fast(prev_v_int, q);
            prev_bits_dirty = true;
            prev_q = q;
            prev_delta = delta;
            prev_alpha_sign = ap.alpha_sign;
            prev_alpha_scaled = ap.alpha_scaled;
            out_f32[base + i] = prev_f32;
            continue;
        }

        // Case 1111: Exception Handler.
        let max_code = (1u << ex_el) - 1u;
        let code = br_read_u32(&br, ex_el);
        if (code == max_code) {
            prev_bits = br_read_u64(&br, 64u);
            if (ex_el < 12u) {
                ex_el += 1u;
            }
            ex_streak = 0u;
        } else {
            let limit = i32(1u << (ex_el - 1u)) - 1;
            let es = i32(code) - limit;
            let prev_exp = i32((prev_bits.y >> 20u) & 0x7FFu);
            let new_exp = u32(prev_exp + es);
            let sign = br_read_u32(&br, 1u);
            let frac = br_read_u64(&br, 52u);
            prev_bits = vec2<u32>(frac.x, (sign << 31u) | ((new_exp & 0x7FFu) << 20u) | (frac.y & 0x000FFFFFu));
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
        prev_f32 = f64_bits_to_f32(prev_bits);
        out_f32[base + i] = prev_f32;
    }
}
