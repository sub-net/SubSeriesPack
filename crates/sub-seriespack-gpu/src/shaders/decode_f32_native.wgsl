// Entry point: 100% bit-exact SSP1 F32 -> VRAM array<u32> (raw IEEE-754 f32 bits).
// Stores raw u32 bits in shared memory & output storage so signaling NaNs are preserved
// 100% bit-exact without WGSL FP canonicalization. Uses 2-multiply 0.5-ULP exact f32
// reciprocal division, Case-0 bursts, 2D workgroup dispatch, workgroupUniformLoad, and
// 32-thread full-warp 128-byte coalesced GDDR6X shared-memory tile writes.

@group(0) @binding(2)
var<storage, read_write> out_u32: array<u32>;

var<workgroup> tile_u32: array<u32, 2112>;
var<workgroup> wg_out_off: array<u32, 64>;
var<workgroup> wg_cnt: array<u32, 64>;
var<workgroup> wg_max: array<u32, 64>;

fn decimal_to_f32_exact(v_int: vec2<u32>, q: i32) -> u32 {
    if (u64_is_zero(v_int)) {
        return 0u;
    }
    let sign = v_int.y >> 31u;
    let mag = select(v_int, u64_neg(v_int), sign != 0u);
    if (mag.y == 0u && mag.x < 0x01000000u) {
        if (q < 0 && q >= -10) {
            return fast_f32_div_pow10_u32(sign, mag.x, u32(-q));
        }
        if (q >= 0 && q <= 10) {
            let m = select(f32(mag.x), -f32(mag.x), sign != 0u);
            let v = select(m * POW10_F32[u32(q)], m, q == 0);
            return bitcast<u32>(v);
        }
    }
    return bitcast<u32>(f64_bits_to_f32(decimal_to_f64_bits(v_int, q)));
}

fn compute_alpha_pair_f32_wgsl(prev_bits32: u32, q: i32, delta: u32) -> AlphaPair {
    let prev_bits64 = f32_bits_to_f64_bits(prev_bits32);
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
fn decode_f32_native(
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
    var prev_bits: u32 = 0u;

    if (is_valid) {
        let d = descs[idx];
        n = d.sample_count;
        payload_off = d.payload_byte_off;
        payload_bits = d.bit_len;
        prev_bits = d.first_lo;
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
    var prev_q: i32 = 0;
    var prev_delta: u32 = 0u;
    var prev_alpha_sign: i32 = 0;
    var prev_alpha_scaled = vec2<u32>(0u, 0u);
    var ex_el: u32 = 1u;
    var ex_streak: u32 = 0u;

    let my_row = lid * 33u;
    let grp = lid >> 5u;
    let lane = lid & 31u;
    let row_start = grp * 32u;

    var i: u32 = 0u;
    for (var tile_base: u32 = 0u; tile_base < max_n; tile_base += 32u) {
        if (is_valid && i < n) {
            let tile_end = min(tile_base + 32u, n);
            if (i == 0u) {
                tile_u32[my_row] = prev_bits;
                i = 1u;
            }
            while (i < tile_end) {
                br_refill(&br);
                let lz = countLeadingZeros(br.acc.y);
                let zeros = min(tile_end - i, min(lz, br.acc_bits));
                if (zeros > 0u) {
                    br.acc = u64_shl(br.acc, zeros);
                    br.acc_bits -= zeros;
                    for (var k: u32 = 0u; k < zeros; k += 1u) {
                        tile_u32[my_row + (i - tile_base)] = prev_bits;
                        i += 1u;
                    }
                    continue;
                }

                let _b0 = br_read_u32(&br, 1u);
                var is_decimal = true;
                var need_alpha = false;

                if (br_read_u32(&br, 1u) == 0u) {
                    // Case 10: reuse (prev_q, prev_delta, prev_alpha).
                } else if (br_read_u32(&br, 1u) == 0u) {
                    prev_delta = br_read_u32(&br, 4u);
                    need_alpha = true;
                } else if (br_read_u32(&br, 1u) == 0u) {
                    prev_q = i32(br_read_u32(&br, 5u)) - 20;
                    prev_delta = br_read_u32(&br, 4u);
                    need_alpha = true;
                } else {
                    is_decimal = false;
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
                }

                if (need_alpha) {
                    let ap = compute_alpha_pair_f32_wgsl(prev_bits, prev_q, prev_delta);
                    prev_alpha_sign = ap.alpha_sign;
                    prev_alpha_scaled = ap.alpha_scaled;
                }
                if (is_decimal) {
                    let beta = read_suffix_u64(&br, prev_alpha_sign, prev_delta);
                    let v_int = u64_add(prev_alpha_scaled, beta);
                    prev_bits = decimal_to_f32_exact(v_int, prev_q);
                }
                tile_u32[my_row + (i - tile_base)] = prev_bits;
                i += 1u;
            }
        }

        workgroupBarrier();
        let g_idx = tile_base + lane;
        for (var k: u32 = 0u; k < 32u; k += 1u) {
            let row = row_start + k;
            if (g_idx < wg_cnt[row]) {
                out_u32[wg_out_off[row] + g_idx] = tile_u32[row * 33u + lane];
            }
        }
        workgroupBarrier();
    }
}
