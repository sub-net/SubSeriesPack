// Entry point: 100% bit-exact SSP1 F64 -> VRAM array<vec2<u32>> (lo/hi IEEE-754 f64).
// Uses 3-multiply 96-bit reciprocal division, aligned bitstream refills, Case-0 repeat bursts,
// and bank-conflict-free 128-byte coalesced shared-memory tile writes.

@group(0) @binding(2)
var<storage, read_write> out_f64: array<vec2<u32>>;

// 64 threads * 17 padded stride = 1,088 entries (zero shared-memory bank conflicts, 8.5 KiB total).
var<workgroup> tile_lo: array<u32, 1088>;
var<workgroup> tile_hi: array<u32, 1088>;
var<workgroup> wg_out_off: array<u32, 64>;
var<workgroup> wg_cnt: array<u32, 64>;
var<workgroup> wg_max: array<u32, 64>;

@compute @workgroup_size(64)
fn decode_f64_exact(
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
    var codec_id: u32 = 0u;
    var prev_bits = vec2<u32>(0u, 0u);

    if (is_valid) {
        let d = descs[idx];
        n = d.sample_count;
        payload_off = d.payload_byte_off;
        payload_bits = d.bit_len;
        codec_id = (d.flags >> 8u) & 0xFFu;
        prev_bits = vec2<u32>(d.first_lo, d.first_hi);
        wg_out_off[lid] = d.out_offset;
        wg_cnt[lid] = n;
        wg_max[lid] = n;
    } else {
        wg_out_off[lid] = 0u;
        wg_cnt[lid] = 0u;
        wg_max[lid] = 0u;
    }

    workgroupBarrier();
    // Uniform workgroup-wide max reduction via workgroupUniformLoad for strict WebGPU uniformity.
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
    var alpha_valid: bool = false;
    var ex_el: u32 = 1u;
    var ex_streak: u32 = 0u;
    var gx_lead: u32 = 0u;
    var gx_trail: u32 = 0u;

    let my_row = lid * 17u;
    let grp = lid >> 4u;
    let lane = lid & 15u;
    let row_start = grp * 16u;

    var i: u32 = 0u;
    for (var tile_base: u32 = 0u; tile_base < max_n; tile_base += 16u) {
        if (is_valid && i < n) {
            let tile_end = min(tile_base + 16u, n);
            if (i == 0u) {
                tile_lo[my_row] = prev_bits.x;
                tile_hi[my_row] = prev_bits.y;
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
                        let slot = my_row + (i - tile_base);
                        tile_lo[slot] = prev_bits.x;
                        tile_hi[slot] = prev_bits.y;
                        i += 1u;
                    }
                    continue;
                }

                let _b0 = br_read_u32(&br, 1u);
                if (codec_id == 1u) {
                    // Adaptive Binary-XOR (Gorilla u64): `10` reuse window, `11` + 6b lead + 6b (mlen - 1).
                    if (br_read_u32(&br, 1u) != 0u) {
                        let hdr = br_read_u32(&br, 12u);
                        gx_lead = hdr >> 6u;
                        let mlen = (hdr & 63u) + 1u;
                        gx_trail = select(0u, 64u - gx_lead - mlen, gx_lead + mlen <= 64u);
                    }
                    let mlen = select(1u, 64u - gx_lead - gx_trail, gx_lead + gx_trail < 64u);
                    let sig = br_read_u64(&br, mlen);
                    let x = u64_shl(sig, gx_trail);
                    prev_bits = vec2<u32>(prev_bits.x ^ x.x, prev_bits.y ^ x.y);
                } else {
                    var is_decimal = true;
                    var need_alpha = false;

                    if (br_read_u32(&br, 1u) == 0u) {
                        // Case 10: reuse (prev_q, prev_delta, prev_alpha).
                        if (!alpha_valid) {
                            i = n;
                            break;
                        }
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
                        alpha_valid = true;
                    }
                    if (is_decimal) {
                        let beta = read_suffix_u64(&br, prev_alpha_sign, prev_delta);
                        let v_int = u64_add(prev_alpha_scaled, beta);
                        let v_mag = select(v_int, u64_neg(v_int), (v_int.y >> 31u) != 0u);
                        if (v_mag.y >= 0x00200000u) {
                            i = n;
                            break;
                        }
                        prev_bits = decimal_to_f64_bits(v_int, prev_q);
                    } else {
                        alpha_valid = false;
                    }
                }
                let slot = my_row + (i - tile_base);
                tile_lo[slot] = prev_bits.x;
                tile_hi[slot] = prev_bits.y;
                i += 1u;
            }
        }

        workgroupBarrier();
        // Cooperative 128-byte coalesced GDDR6X cacheline stores (16 contiguous f64s per half-warp).
        let g_idx = tile_base + lane;
        for (var k: u32 = 0u; k < 16u; k += 1u) {
            let row = row_start + k;
            if (g_idx < wg_cnt[row]) {
                let src = row * 17u + lane;
                out_f64[wg_out_off[row] + g_idx] = vec2<u32>(tile_lo[src], tile_hi[src]);
            }
        }
        workgroupBarrier();
    }
}
