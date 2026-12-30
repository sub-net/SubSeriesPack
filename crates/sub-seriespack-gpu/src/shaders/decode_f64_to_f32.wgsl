// Entry point: Fast SSP1 F64 -> VRAM array<f32> direct tensor/chart decode.
// Single-site decimal reconstruction + single-site f64->f32 conversion + Case-0 bursts
// eliminates register spills while delivering 0-ULP exact `(v_f64 as f32)` values.

@group(0) @binding(2)
var<storage, read_write> out_f32: array<f32>;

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

    var i: u32 = 1u;
    while (i < n) {
        br_refill(&br);
        // Fast burst for consecutive Case 0 (`0`) exact bit repeats.
        let lz = countLeadingZeros(br.acc.y);
        let zeros = min(n - i, min(lz, br.acc_bits));
        if (zeros > 0u) {
            br.acc = u64_shl(br.acc, zeros);
            br.acc_bits -= zeros;
            for (var k: u32 = 0u; k < zeros; k += 1u) {
                out_f32[base + i] = prev_f32;
                i += 1u;
            }
            continue;
        }

        // Top bit is 1: consume it.
        let _b0 = br_read_u32(&br, 1u);
        var is_decimal = true;
        var need_alpha = false;

        if (br_read_u32(&br, 1u) == 0u) {
            // Case 10: reuse (prev_q, prev_delta, prev_alpha).
        } else if (br_read_u32(&br, 1u) == 0u) {
            // Case 110: reuse prev_q, new 4-bit delta.
            prev_delta = br_read_u32(&br, 4u);
            need_alpha = true;
        } else if (br_read_u32(&br, 1u) == 0u) {
            // Case 1110: new 5-bit q + 4-bit delta.
            prev_q = i32(br_read_u32(&br, 5u)) - 20;
            prev_delta = br_read_u32(&br, 4u);
            need_alpha = true;
        } else {
            // Case 1111: Exception Handler.
            is_decimal = false;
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
        }

        if (need_alpha) {
            let ap = compute_alpha_pair_common(prev_bits, prev_q, prev_delta, 15u, 0x00200000u);
            prev_alpha_sign = ap.alpha_sign;
            prev_alpha_scaled = ap.alpha_scaled;
        }
        if (is_decimal) {
            let beta = read_suffix_u64(&br, prev_alpha_sign, prev_delta);
            let v_int = u64_add(prev_alpha_scaled, beta);
            prev_bits = decimal_to_f64_bits(v_int, prev_q);
        }
        prev_f32 = f64_bits_to_f32(prev_bits);
        out_f32[base + i] = prev_f32;
        i += 1u;
    }
}
