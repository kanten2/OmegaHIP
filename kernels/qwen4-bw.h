// Phase 5-A2: Bit-exact high-bandwidth decode GEMV kernels for Qwen4 (width 1 & 2).
// Every kernel preserves the exact FP32 accumulation and wave reduction order of its baseline.

__device__ static __forceinline__ float q4_bw_sub16_reduce_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ static __forceinline__ uint32_t q4_bw_negate_bytes4(uint32_t q, unsigned signs) {
    const uint32_t m = ((signs & 1u) ? 0x000000ffu : 0u)
                     | ((signs & 2u) ? 0x0000ff00u : 0u)
                     | ((signs & 4u) ? 0x00ff0000u : 0u)
                     | ((signs & 8u) ? 0xff000000u : 0u);
    return (q ^ m) + (m & 0x01010101u);
}

// Group 1a: MoE Down K=512 (IQ3_S fmt=21 / IQ4_XS fmt=23) -> 16 lanes/row (2 rows/wave).
// Exact match with dense_ordered<1> (lanes 16..31 were 0.0f for nb/8=2).
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_sub16(
        const uint8_t* __restrict__ w, int fmt, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const int* __restrict__ ids,
        int stride, int top) {
    const int slot = blockIdx.z;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    if (row >= rows) return;
    const int sub = threadIdx.x & 15;
    const int g = sub & 7;
    const int block = sub >> 3;
    const int nb = cols / 32;
    const int e = ids[slot];
    const int slot_stride = (slot / top) * (top + 1) + (slot % top);
    const Q8ActBlock& a = x[size_t(slot_stride) * nb + 8 * block + g];
    const uint8_t* b = w + size_t(e) * stride + (size_t(row) * 2 + block) * (fmt == 23 ? 136 : 110);
    const float d = load_f16_align2(b);
    int scale;
    int dot = 0;
    if (fmt == 23) {
        scale = ((b[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((b[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
        const uint2* qp = reinterpret_cast<const uint2*>(b + 8 + 16 * g);
        const uint2 q01 = qp[0];
        const uint2 q23 = qp[1];
        const uint32_t q[4] = {q01.x, q01.y, q23.x, q23.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dot = __builtin_amdgcn_sudot4(true, iq4_lookup(q[j]), true, a.qs[j], dot, false);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dot = __builtin_amdgcn_sudot4(true, iq4_lookup(q[j] >> 4), true, a.qs[j + 4], dot, false);
    } else {
        scale = 1 + 2 * ((b[106 + g / 2] >> (4 * (g & 1))) & 15);
        const uint8_t hbits = b[66 + g];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t q = iq3s_grid[b[2 + 8 * g + j] + 256 * ((hbits >> j) & 1)];
            const unsigned signs = (b[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
            dot = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(q, signs), true, a.qs[j], dot, false);
        }
    }
    const float val = q4_bw_sub16_reduce_sum(fmaf(d * a.d, float(dot * scale), 0.0f));
    if (!sub) y[size_t(slot_stride) * rows + row] = val;
}

// Group 1b: MoE Down Q4_K (fmt=12, K=512, N=2048) -> 8 lanes/row (16 rows/WG).
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_q4k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const int* __restrict__ ids,
        int stride, int top) {
    const int slot = blockIdx.z;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int lane = threadIdx.x & 7;
    const int e = ids[slot];
    const int slot_stride = (slot / top) * (top + 1) + (slot % top);
    const float val = dot_k_ordered<false>(
        w + size_t(e) * stride + size_t(row) * (cols / 256) * 144,
        x + size_t(slot_stride) * (cols / 32), cols / 256, lane);
    if (!lane) y[size_t(slot_stride) * rows + row] = val;
}

// Group 1b2: MoE Down Q5_K (fmt=13, K=512, N=2048) -> 8 lanes/row (16 rows/WG).
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_q5k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const int* __restrict__ ids,
        int stride, int top) {
    const int slot = blockIdx.z;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int lane = threadIdx.x & 7;
    const int e = ids[slot];
    const int slot_stride = (slot / top) * (top + 1) + (slot % top);
    const float val = dot_k_ordered<true>(
        w + size_t(e) * stride + size_t(row) * (cols / 256) * 176,
        x + size_t(slot_stride) * (cols / 32), cols / 256, lane);
    if (!lane) y[size_t(slot_stride) * rows + row] = val;
}

// Group 1b3: MoE Down Q6_K (fmt=14, K=512, N=2048) -> 32 lanes/row (4 rows/WG).
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_q6k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const int* __restrict__ ids,
        int stride, int top) {
    const int slot = blockIdx.z;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int e = ids[slot];
    const int slot_stride = (slot / top) * (top + 1) + (slot % top);
    const int blocks = cols / 256;
    const int off = 2 * (lane & 3);
    const int group = (lane >> 2) & 1;
    const int half_idx = (lane >> 3) & 1;
    const uint8_t* wr = w + size_t(e) * stride + size_t(row) * blocks * 210;
    const Q8ActBlock* xp = x + size_t(slot_stride) * (cols / 32);
    float sum = 0.f;
    for (int wave = 0; wave < 2; ++wave) {
        float local = 0.f;
        for (int b = 2 * wave + (lane >> 4); b < blocks; b += 4) {
            const uint8_t* blk = wr + size_t(b) * 210;
            const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
            const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
            const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
            float pair = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const auto& a = xp[8 * b + g];
                const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                int dot = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                dot = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], dot, false);
                const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                pair += a.d * float(dot * scale);
            }
            local += load_f16_align2(blk + 208) * pair;
        }
        sum += local;
    }
    const float val = wave_reduce_sum(sum);
    if (!lane) y[size_t(slot_stride) * rows + row] = val;
}

// Group 1c2: MoE Gate+Up fused for Q4_K (fmt=12) & Q5_K (fmt=13), bit-exact with dense_batch<1,12|13>.
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_gu_fused_k(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int fmt,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const int* __restrict__ ids, int stride, int top) {
    const int slot = blockIdx.z;
    const int tok = slot / top;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int blocks = cols / 256;
    const int pair = (lane >> 2) & 3;
    const int col = lane & 3;
    const bool five = fmt == 13;
    const int sb = five ? 176 : 144;
    const int e = ids[slot];
    const int slot_stride = tok * (top + 1) + (slot % top);
    const Q8ActBlock* xp = x + size_t(tok) * nb;
    const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * blocks * sb;
    const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * blocks * sb;
    float sg = 0.f, su = 0.f;
    for (int b = lane >> 4; b < blocks; b += 2) {
        const uint8_t* bg = pg + size_t(b) * sb;
        const uint8_t* bu = pu + size_t(b) * sb;
        const uint8_t* scg = bg + 4;
        const uint8_t* scu = bu + 4;
        float wg_sum = 0.f, cg_sum = 0.f, wu_sum = 0.f, cu_sum = 0.f;
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = 2 * pair + parity;
            const int scale_g = g < 4 ? scg[g] & 63 : (scg[4 + g] & 15) | ((scg[g - 4] >> 6) << 4);
            const int min_g = g < 4 ? scg[g + 4] & 63 : (scg[4 + g] >> 4) | ((scg[g] >> 6) << 4);
            const int scale_u = g < 4 ? scu[g] & 63 : (scu[4 + g] & 15) | ((scu[g - 4] >> 6) << 4);
            const int min_u = g < 4 ? scu[g + 4] & 63 : (scu[4 + g] >> 4) | ((scu[g] >> 6) << 4);
            const Q8ActBlock& a = xp[8 * b + g];
            int dg = 0, du = 0, sx = 0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t u = a.qs[col + i * 4];
                sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, u, sx, false);
                const uint8_t* qg = bg + 16 + 4 * col + 16 * i;
                const uint8_t* qu = bu + 16 + 4 * col + 16 * i;
                uint32_t vg = (load_u32_unaligned(qg + (five ? 32 : 0) + pair * 32) >> (parity * 4)) & 0x0f0f0f0fu;
                uint32_t vu = (load_u32_unaligned(qu + (five ? 32 : 0) + pair * 32) >> (parity * 4)) & 0x0f0f0f0fu;
                if (five) {
                    vg |= ((load_u32_unaligned(qg) >> g) & 0x01010101u) << 4;
                    vu |= ((load_u32_unaligned(qu) >> g) & 0x01010101u) << 4;
                }
                dg = __builtin_amdgcn_sudot4(true, vg, true, u, dg, false);
                du = __builtin_amdgcn_sudot4(true, vu, true, u, du, false);
            }
            wg_sum += a.d * float(dg * scale_g);
            cg_sum += a.d * float(sx * min_g);
            wu_sum += a.d * float(du * scale_u);
            cu_sum += a.d * float(sx * min_u);
        }
        sg += fmaf(load_f16_align2(bg), wg_sum, -load_f16_align2(bg + 2) * cg_sum);
        su += fmaf(load_f16_align2(bu), wu_sum, -load_f16_align2(bu + 2) * cu_sum);
    }
    const float vg = wave_reduce_sum(sg);
    const float vu = wave_reduce_sum(su);
    if (!lane) {
        yg[size_t(slot_stride) * rows + row] = vg;
        yu[size_t(slot_stride) * rows + row] = vu;
    }
}

// Group 1c: MoE Gate+Up fused (K=2048, N=512, fmt=18/21/23), width 1 & 2.
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_gu_fused(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, int fmt,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const int* __restrict__ ids, int stride, int top) {
    const int slot = blockIdx.z;
    const int tok = slot / top;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int e = ids[slot];
    const int slot_stride = tok * (top + 1) + (slot % top);
    const Q8ActBlock* xp = x + size_t(tok) * nb;
    float sg = 0.f, su = 0.f;
    if (fmt == 18) {
        const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * (nb / 8) * 98;
        const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * (nb / 8) * 98;
        for (int g = lane; g < nb; g += 32) {
            const Q8ActBlock& a = xp[g];
            const auto* bg = pg + (g / 8) * 98;
            const auto* bu = pu + (g / 8) * 98;
            const auto* qg = bg + 2 + (g & 7) * 8;
            const auto* qu = bu + 2 + (g & 7) * 8;
            const uint32_t auxg = load_u32_align2(bg + 66 + (g & 7) * 4);
            const uint32_t auxu = load_u32_align2(bu + 66 + (g & 7) * 4);
            int dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t a0 = a.qs[2 * j], a1 = a.qs[2 * j + 1];
                const unsigned ssg = ksigns_iq2xs[(auxg >> (7 * j)) & 127];
                const unsigned ssu = ksigns_iq2xs[(auxu >> (7 * j)) & 127];
                dg = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(iq3xxs_grid[qg[2 * j]], ssg), true, a0, dg, false);
                dg = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(iq3xxs_grid[qg[2 * j + 1]], ssg >> 4), true, a1, dg, false);
                du = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(iq3xxs_grid[qu[2 * j]], ssu), true, a0, du, false);
                du = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(iq3xxs_grid[qu[2 * j + 1]], ssu >> 4), true, a1, du, false);
            }
            const int scg = (int(auxg >> 28) * dg + dg / 2) / 2;
            const int scu = (int(auxu >> 28) * du + du / 2) / 2;
            sg = fmaf(load_f16_align2(bg) * a.d, float(scg), sg);
            su = fmaf(load_f16_align2(bu) * a.d, float(scu), su);
        }
    } else if (fmt == 23) {
        const int g = lane & 7;
        const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * (nb / 8) * 136;
        const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * (nb / 8) * 136;
        for (int block = lane >> 3; block < nb / 8; block += 4) {
            const Q8ActBlock& a = xp[8 * block + g];
            const uint8_t* bg = pg + block * 136;
            const uint8_t* bu = pu + block * 136;
            const int scg = ((bg[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((bg[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
            const int scu = ((bu[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((bu[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
            const uint2* qgp = reinterpret_cast<const uint2*>(bg + 8 + 16 * g);
            const uint2* qup = reinterpret_cast<const uint2*>(bu + 8 + 16 * g);
            const uint32_t qg[4] = {qgp[0].x, qgp[0].y, qgp[1].x, qgp[1].y};
            const uint32_t qu[4] = {qup[0].x, qup[0].y, qup[1].x, qup[1].y};
            int dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int32_t a0 = a.qs[j], a1 = a.qs[j + 4];
                dg = __builtin_amdgcn_sudot4(true, iq4_lookup(qg[j]), true, a0, dg, false);
                dg = __builtin_amdgcn_sudot4(true, iq4_lookup(qg[j] >> 4), true, a1, dg, false);
                du = __builtin_amdgcn_sudot4(true, iq4_lookup(qu[j]), true, a0, du, false);
                du = __builtin_amdgcn_sudot4(true, iq4_lookup(qu[j] >> 4), true, a1, du, false);
            }
            sg = fmaf(load_f16_align2(bg) * a.d, float(dg * scg), sg);
            su = fmaf(load_f16_align2(bu) * a.d, float(du * scu), su);
        }
    } else {
        const int g = lane & 7;
        const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * (nb / 8) * 110;
        const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * (nb / 8) * 110;
        for (int block = lane >> 3; block < nb / 8; block += 4) {
            const Q8ActBlock& a = xp[8 * block + g];
            const uint8_t* bg = pg + block * 110;
            const uint8_t* bu = pu + block * 110;
            const int scg = 1 + 2 * ((bg[106 + g / 2] >> (4 * (g & 1))) & 15);
            const int scu = 1 + 2 * ((bu[106 + g / 2] >> (4 * (g & 1))) & 15);
            const uint8_t hbg = bg[66 + g], hbu = bu[66 + g];
            int dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t aj = a.qs[j];
                const uint32_t qg = iq3s_grid[bg[2 + 8 * g + j] + 256 * ((hbg >> j) & 1)];
                const unsigned ssg = (bg[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
                dg = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(qg, ssg), true, aj, dg, false);
                const uint32_t qu = iq3s_grid[bu[2 + 8 * g + j] + 256 * ((hbu >> j) & 1)];
                const unsigned ssu = (bu[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
                du = __builtin_amdgcn_sudot4(true, q4_bw_negate_bytes4(qu, ssu), true, aj, du, false);
            }
            sg = fmaf(load_f16_align2(bg) * a.d, float(dg * scg), sg);
            su = fmaf(load_f16_align2(bu) * a.d, float(du * scu), su);
        }
    }
    const float vg = wave_reduce_sum(sg);
    const float vu = wave_reduce_sum(su);
    if (!lane) {
        yg[size_t(slot_stride) * rows + row] = vg;
        yu[size_t(slot_stride) * rows + row] = vu;
    }
}

// Group 2: HC Down exact Split-K across logical waves (S=4 -> 2 waves/WG = 64 threads).
extern "C" __global__ __launch_bounds__(64) void q4_bw_hc_down_split4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ partials, int cols, int rows) {
    const int row = blockIdx.x;
    const int sp = blockIdx.y;
    const int tok = blockIdx.z;
    const int nb = cols / 32;
    const int tid = sp * 64 + threadIdx.x;
    const float v = hc_partial(w + size_t(row) * nb * 34, x + size_t(tok) * nb, nb, tid);
    partials[((size_t(tok) * rows + row) * 8 + (tid >> 5)) * 32 + (tid & 31)] = v;
}

extern "C" __global__ __launch_bounds__(32) void q4_bw_hc_down_reduce(
        const float* __restrict__ partials, float* __restrict__ low,
        int rows, int rank, int hc) {
    const int row = blockIdx.x;
    const int tok = blockIdx.z;
    const int lane = threadIdx.x;
    const float* p = partials + (size_t(tok) * rows + row) * 256;
    float v = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v += p[i * 32 + lane];
    v = wave_reduce_sum(v) / hc;
    if (!lane) {
        if (row < rank) low[size_t(tok) * rank + row] = silu_f32(v);
        else low[size_t(gridDim.z) * rank + size_t(tok) * hc + (row - rank)] = 2.f * sigmoid_f32(v);
    }
}

// Group 3a & 4b: Q8_0 1-wave/row (32 lanes/row, 4 rows/128-thread WG).
// Supports arbitrary token strides x_stride (in Q8ActBlocks) and y_stride (in floats).
extern "C" __global__ __launch_bounds__(128) void q4_bw_q8_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int j = 2 * (lane & 3);
    const uint8_t* wr = w + size_t(row) * nb * 34;
    const Q8ActBlock* xp = x + size_t(tok) * x_stride;
    const int waves = nb < 64 ? (nb + 7) / 8 : 8;
    float sum = 0.f;
    for (int wave = 0; wave < waves; ++wave) {
        float local = 0.f;
        for (int b = wave * 8 + (lane >> 2); b < nb; b += 64) {
            const uint8_t* p = wr + b * 34;
            int dot = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 2 + 4 * j), true, xp[b].qs[j], 0, false);
            dot = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 6 + 4 * j), true, xp[b].qs[j + 1], dot, false);
            local += (load_f16_align2(p) * xp[b].d) * float(dot);
        }
        sum += local;
    }
    const float v = wave_reduce_sum(sum);
    if (!lane) out[size_t(tok) * y_stride + row] = v;
}

// Group 3b: Q6_K 1-wave/row (32 lanes/row, 4 rows/128-thread WG).
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const uint8_t* wr = w + size_t(row) * blocks * 210;
    const Q8ActBlock* xp = x + size_t(tok) * (cols / 32);
    float sum = 0.f;
    for (int wave = 0; wave < 2; ++wave) {
        float local = 0.f;
        for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
            const uint8_t* blk = wr + size_t(b) * 210;
            const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
            const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
            const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
            float pair = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const auto& a = xp[8 * b + g];
                const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                int dot = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                dot = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], dot, false);
                const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                pair += a.d * float(dot * scale);
            }
            local += load_f16_align2(blk + 208) * pair;
        }
        sum += local;
    }
    const float v = wave_reduce_sum(sum);
    if (!lane) out[size_t(tok) * rows + row] = v;
}

// Group 4a: Q8_0 Pair CTA-256 (grid = (rows, 2, m), block = 256 -> 1024 WGs for N=512x2).
// Supports y_stride (in floats) and y_offset (in floats) for both attn_kv and shared Gate/Up.
extern "C" __global__ __launch_bounds__(256) void q4_bw_q8_pair_cta256(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    __shared__ float part[256];
    const int row = blockIdx.x;
    const bool is_right = blockIdx.y != 0;
    const int tok = blockIdx.z;
    const int tid = threadIdx.x;
    const int nb = cols / 32;
    const uint8_t* w = is_right ? right : left;
    part[tid] = hc_partial(w + size_t(row) * nb * 34, x + size_t(tok) * nb, nb, tid);
    __syncthreads();
    if (tid < 32) {
        float v = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v += part[i * 32 + tid];
        v = wave_reduce_sum(v);
        if (!tid) (is_right ? y1 : y0)[size_t(tok) * y_stride + y_offset + row] = v;
    }
}

// Phase A & 3-A: Bit-exact width-M (M=2,3,4) weight-sharing GEMV for Q8_0.
template<int M>
__device__ static __forceinline__ void q4_bw_q8_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int j = 2 * (lane & 3);
    const uint8_t* wr = w + size_t(row) * nb * 34;
    const int waves = nb < 64 ? (nb + 7) / 8 : 8;
    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int wave = 0; wave < waves; ++wave) {
        float local[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) local[t] = 0.f;
        for (int b = wave * 8 + (lane >> 2); b < nb; b += 64) {
            const uint8_t* p = wr + b * 34;
            const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
            const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
            const float wd = load_f16_align2(p);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x[size_t(t) * x_stride + b];
                int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                local[t] += (wd * a.d) * float(d);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] += local[t];
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float v = wave_reduce_sum(sum[t]);
        if (!lane) out[size_t(t) * y_stride + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_bw_q8_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_bw_q8_mN<2>(w, x, out, cols, rows, x_stride, y_stride);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q8_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_bw_q8_mN<3>(w, x, out, cols, rows, x_stride, y_stride);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q8_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_bw_q8_mN<4>(w, x, out, cols, rows, x_stride, y_stride);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q8_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_bw_q8_mN<8>(w, x, out, cols, rows, x_stride, y_stride);
}

// Phase 3-A: Bit-exact width-M (M=3,4) contiguous weight-sharing GEMV for Q6_K.
template<int M>
__device__ static __forceinline__ void q4_bw_q6_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int blocks = cols / 256;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const uint8_t* wr = w + size_t(row) * blocks * 210;
    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int wave = 0; wave < 2; ++wave) {
        float local[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) local[t] = 0.f;
        for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
            const uint8_t* blk = wr + size_t(b) * 210;
            const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
            const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
            const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
            float pair[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) pair[t] = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    const auto& a = x[size_t(t) * nb + 8 * b + g];
                    int d = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                    d = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], d, false);
                    pair[t] += a.d * float(d * scale);
                }
            }
            const float bd = load_f16_align2(blk + 208);
            #pragma unroll
            for (int t = 0; t < M; ++t) local[t] += bd * pair[t];
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] += local[t];
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float v = wave_reduce_sum(sum[t]);
        if (!lane) out[size_t(t) * rows + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_mN<4>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_m7(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_mN<7>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_mN<8>(w, x, out, cols, rows);
}

// Bit-exact width-M (M=1,2,3,4) weight-sharing GEMV for Q5_K (UD-IQ4_XS attn_qkv_gate & NextN).
template<int M>
__device__ static __forceinline__ void q4_bw_q5k_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int blocks = cols / 256;
    const int pair = (lane >> 2) & 3;
    const int col = lane & 3;
    const uint8_t* wr = w + size_t(row) * blocks * 176;
    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int b = lane >> 4; b < blocks; b += 2) {
        const uint8_t* blk = wr + size_t(b) * 176;
        const uint8_t* sc = blk + 4;
        const float d = load_f16_align2(blk);
        const float dmin = load_f16_align2(blk + 2);
        const uint8_t* q0p = blk + 16 + 4 * col;
        const uint8_t* q1p = q0p + 16;
        const uint32_t ql0 = load_u32_unaligned(q0p + 32 + pair * 32);
        const uint32_t ql1 = load_u32_unaligned(q1p + 32 + pair * 32);
        const uint32_t qh0 = load_u32_unaligned(q0p);
        const uint32_t qh1 = load_u32_unaligned(q1p);
        float weighted[M], correction[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) { weighted[t] = 0.f; correction[t] = 0.f; }
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = 2 * pair + parity;
            const int scale = g < 4 ? sc[g] & 63 : (sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4);
            const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[4 + g] >> 4) | ((sc[g] >> 6) << 4);
            const uint32_t v0 = ((ql0 >> (parity * 4)) & 0x0f0f0f0fu) | (((qh0 >> g) & 0x01010101u) << 4);
            const uint32_t v1 = ((ql1 >> (parity * 4)) & 0x0f0f0f0fu) | (((qh1 >> g) & 0x01010101u) << 4);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const auto& a = x[size_t(t) * nb + 8 * b + g];
                const uint32_t u0 = a.qs[col];
                const uint32_t u1 = a.qs[col + 4];
                int dot = __builtin_amdgcn_sudot4(true, v0, true, u0, 0, false);
                int sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, u0, 0, false);
                dot = __builtin_amdgcn_sudot4(true, v1, true, u1, dot, false);
                sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, u1, sx, false);
                weighted[t] += a.d * float(dot * scale);
                correction[t] += a.d * float(sx * minimum);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            sum[t] += fmaf(d, weighted[t], -dmin * correction[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float v = wave_reduce_sum(sum[t]);
        if (!lane) out[size_t(t) * rows + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_mN<1>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_mN<2>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_mN<4>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_mN<8>(w, x, out, cols, rows);
}

// Phase 6-B1: Bit-exact width-1 GEMV for Q4_K (Layer 40 MTP Draft on UD-IQ3_XXS).
extern "C" __global__ __launch_bounds__(128) void q4_bw_q4k_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int pair = (lane >> 2) & 3;
    const int col = lane & 3;
    const uint8_t* wr = w + size_t(row) * blocks * 144;
    float sum = 0.f;
    for (int b = lane >> 4; b < blocks; b += 2) {
        const uint8_t* blk = wr + size_t(b) * 144;
        const uint8_t* sc = blk + 4;
        float weighted = 0.f, correction = 0.f;
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = 2 * pair + parity;
            const int scale = g < 4 ? sc[g] & 63 : (sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4);
            const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[4 + g] >> 4) | ((sc[g] >> 6) << 4);
            const auto& a = x[8 * b + g];
            int dot = 0, sx = 0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t u = a.qs[col + i * 4];
                const uint32_t v = (load_u32_unaligned(blk + 16 + pair * 32 + 4 * col + 16 * i) >> (parity * 4)) & 0x0f0f0f0fu;
                dot = __builtin_amdgcn_sudot4(true, v, true, u, dot, false);
                sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, u, sx, false);
            }
            weighted += a.d * float(dot * scale);
            correction += a.d * float(sx * minimum);
        }
        sum += fmaf(load_f16_align2(blk), weighted, -load_f16_align2(blk + 2) * correction);
    }
    const float v = wave_reduce_sum(sum);
    if (!lane) out[row] = v;
}

// Phase 6-B2a: In-place 128-bit aligned Q6_K repack (blocks=8: 8*210=1680 B -> 8*208 B + 16 B d).
// Zero extra VRAM, bit-exact with q4_bw_q6_wave1 / q4_bw_q6_m2..m4.
extern "C" __global__ __launch_bounds__(256) void q4_repack_q6k_inplace(
        uint8_t* __restrict__ w, int blocks, int rows) {
    __shared__ uint8_t s_row[1680];
    const int row = blockIdx.x;
    if (row >= rows || blocks != 8) return;
    const int tid = threadIdx.x;
    uint8_t* rp = w + size_t(row) * 1680;
    for (int i = tid; i < 1680; i += 256) s_row[i] = rp[i];
    __syncthreads();
    for (int i = tid; i < 1664; i += 256) {
        const int b = i / 208;
        const int off = i - b * 208;
        rp[i] = s_row[b * 210 + off];
    }
    if (tid < 16) {
        const int b = tid >> 1;
        rp[1664 + tid] = s_row[b * 210 + 208 + (tid & 1)];
    }
}

// Phase 6-B2a: Repacked 64-bit coalesced Q6_K GEMV (M=1,2,3,4), 100% bit-exact with q4_bw_q6_*.
template<int M>
__device__ static __forceinline__ void q4_bw_q6_rp_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    const int blocks = cols / 256;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const uint8_t* wr = w + size_t(row) * blocks * 210;
    const __half* d_arr = reinterpret_cast<const __half*>(wr + size_t(blocks) * 208);
    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int wave = 0; wave < 2; ++wave) {
        float local[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) local[t] = 0.f;
        for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
            const uint8_t* blk = wr + size_t(b) * 208;
            const uint2 lo = *reinterpret_cast<const uint2*>(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint2 hi = *reinterpret_cast<const uint2*>(blk + 128 + 32 * half_idx + 4 * off);
            float pair[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) pair[t] = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const uint32_t q0 = u6x4_to_s8x4(((lo.x >> (4 * i)) & 0x0f0f0f0fu) | (((hi.x >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = u6x4_to_s8x4(((lo.y >> (4 * i)) & 0x0f0f0f0fu) | (((hi.y >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    const auto& a = x[size_t(t) * nb + 8 * b + g];
                    int d = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                    d = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], d, false);
                    pair[t] += a.d * float(d * scale);
                }
            }
            const float bd = float(d_arr[b]);
            #pragma unroll
            for (int t = 0; t < M; ++t) local[t] += bd * pair[t];
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] += local[t];
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float v = wave_reduce_sum(sum[t]);
        if (!lane) out[size_t(t) * rows + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_rp_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_rp_mN<1>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_rp_m2(
        const uint8_t* __restrict__ w,
        const Q8ActBlock* __restrict__ x0, const Q8ActBlock* __restrict__ x1,
        float* __restrict__ out0, float* __restrict__ out1, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const uint8_t* wr = w + size_t(row) * blocks * 210;
    const __half* d_arr = reinterpret_cast<const __half*>(wr + size_t(blocks) * 208);
    float sum0 = 0.f, sum1 = 0.f;
    for (int wave = 0; wave < 2; ++wave) {
        float local0 = 0.f, local1 = 0.f;
        for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
            const uint8_t* blk = wr + size_t(b) * 208;
            const uint2 lo = *reinterpret_cast<const uint2*>(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint2 hi = *reinterpret_cast<const uint2*>(blk + 128 + 32 * half_idx + 4 * off);
            float pair0 = 0.f, pair1 = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const uint32_t q0 = u6x4_to_s8x4(((lo.x >> (4 * i)) & 0x0f0f0f0fu) | (((hi.x >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = u6x4_to_s8x4(((lo.y >> (4 * i)) & 0x0f0f0f0fu) | (((hi.y >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                const auto& a0 = x0[8 * b + g];
                int d0 = __builtin_amdgcn_sudot4(true, q0, true, a0.qs[off], 0, false);
                d0 = __builtin_amdgcn_sudot4(true, q1, true, a0.qs[off + 1], d0, false);
                pair0 += a0.d * float(d0 * scale);
                const auto& a1 = x1[8 * b + g];
                int d1 = __builtin_amdgcn_sudot4(true, q0, true, a1.qs[off], 0, false);
                d1 = __builtin_amdgcn_sudot4(true, q1, true, a1.qs[off + 1], d1, false);
                pair1 += a1.d * float(d1 * scale);
            }
            const float bd = float(d_arr[b]);
            local0 += bd * pair0;
            local1 += bd * pair1;
        }
        sum0 += local0;
        sum1 += local1;
    }
    const float v0 = wave_reduce_sum(sum0);
    const float v1 = wave_reduce_sum(sum1);
    if (!lane) { out0[row] = v0; out1[row] = v1; }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_rp_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_rp_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_rp_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_rp_mN<4>(w, x, out, cols, rows);
}

__device__ static __forceinline__ float hc_add_rn(float a, float b) {
    #pragma clang fp contract(off)
    return a + b;
}

// Phase 6-B3: Fused 100% bit-exact pack(low) + hc_up (Q6_K or Q8_0, rank=256, hc=4) + hc_mix_pack.
// Eliminates 160 kernel launches/step and 2.56 MB * M gates VRAM round-trip.
// Grid: (dim / 32, 1, 1) = 64 WGs, Block: (256, 1, 1) = 8 waves.
template<int M>
__device__ static __forceinline__ void q4_bw_hc_up_mix_q6_mN(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    __shared__ Q8ActBlock s_x[M][8];
    __shared__ float s_gate[M][4][32];
    __shared__ float s_out[M][32];
    const int tid = threadIdx.x;
    for (int base = 0; base < M * 64; base += 256) {
        const int idx_p = base + tid;
        if (idx_p < M * 64) {
            const int t = idx_p >> 6;
            pack_gqa_head(low + size_t(t) * 256, s_x[t], 0, idx_p & 63, 256);
        }
    }
    __syncthreads();
    const int j0 = blockIdx.x * 32;
    const int half_id = tid >> 4; // 0..15 (16 rows in parallel, 16 lanes/row)
    const int sub = tid & 15;
    const int r = sub >> 3;
    const int half_idx = r & 1;
    const int group = (sub >> 2) & 1;
    const int off = (sub & 3) * 2;
    for (int k = 0; k < 8; ++k) {
        const int idx = k * 16 + half_id;
        const int hc_i = idx >> 5;
        const int c = idx & 31;
        const int row = hc_i * dim + j0 + c;
        const uint8_t* blk = w + size_t(row) * 210;
        const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
        const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
        const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
        const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
        float pair[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) pair[t] = 0.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int g = 4 * half_idx + group + 2 * i;
            const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
            const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
            const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const auto& a = s_x[t][g];
                int d = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                d = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], d, false);
                pair[t] += a.d * float(d * scale);
            }
        }
        const float bd = load_f16_align2(blk + 208);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            float v = bd * pair[t];
            #pragma unroll
            for (int s = 8; s; s >>= 1) v = hc_add_rn(v, __shfl_xor(v, s, 32));
            if (!sub) s_gate[t][hc_i][c] = v;
        }
    }
    __syncthreads();
    if (tid < M * 32) {
        const int t = tid >> 5;
        const int c = tid & 31;
        const int j = j0 + c;
        const float* nt = norm + size_t(t) * (4 * dim);
        float v = 0.f;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            v = fmaf(nt[size_t(i) * dim + j], sigmoid_f32(s_gate[t][i][c]), v);
        }
        s_out[t][c] = mixed[size_t(t) * dim + j] = v * 0.25f;
    }
    __syncthreads();
    if (tid < M * 8) {
        const int t = tid >> 3;
        pack_gqa_head(s_out[t], packed + size_t(t) * (dim >> 5), blockIdx.x, tid & 7, 32);
    }
}

template<int M>
__device__ static __forceinline__ void q4_bw_hc_up_mix_q8_mN(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    __shared__ Q8ActBlock s_x[M][8];
    __shared__ float s_gate[M][4][32];
    __shared__ float s_out[M][32];
    const int tid = threadIdx.x;
    for (int base = 0; base < M * 64; base += 256) {
        const int idx_p = base + tid;
        if (idx_p < M * 64) {
            const int t = idx_p >> 6;
            pack_gqa_head(low + size_t(t) * 256, s_x[t], 0, idx_p & 63, 256);
        }
    }
    __syncthreads();
    const int j0 = blockIdx.x * 32;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int b = lane >> 2;
    const int j_qs = 2 * (lane & 3);
    for (int k = 0; k < 16; ++k) {
        const int idx = k * 8 + wid;
        const int hc_i = idx >> 5;
        const int c = idx & 31;
        const int row = hc_i * dim + j0 + c;
        const uint8_t* p = w + size_t(row) * 272 + b * 34;
        const uint32_t w0 = load_u32_align2(p + 2 + 4 * j_qs);
        const uint32_t w1 = load_u32_align2(p + 6 + 4 * j_qs);
        const float wd = load_f16_align2(p);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const Q8ActBlock& a = s_x[t][b];
            int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j_qs], 0, false);
            d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j_qs + 1], d, false);
            float v = (wd * a.d) * float(d);
            #pragma unroll
            for (int s = 16; s; s >>= 1) v = hc_add_rn(v, __shfl_xor(v, s, 32));
            if (!lane) s_gate[t][hc_i][c] = v;
        }
    }
    __syncthreads();
    if (tid < M * 32) {
        const int t = tid >> 5;
        const int c = tid & 31;
        const int j = j0 + c;
        const float* nt = norm + size_t(t) * (4 * dim);
        float v = 0.f;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            v = fmaf(nt[size_t(i) * dim + j], sigmoid_f32(s_gate[t][i][c]), v);
        }
        s_out[t][c] = mixed[size_t(t) * dim + j] = v * 0.25f;
    }
    __syncthreads();
    if (tid < M * 8) {
        const int t = tid >> 3;
        pack_gqa_head(s_out[t], packed + size_t(t) * (dim >> 5), blockIdx.x, tid & 7, 32);
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q6_m1(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q6_mN<1>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q6_m2(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q6_mN<2>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q6_m3(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q6_mN<3>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q6_m4(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q6_mN<4>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q6_m8(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q6_mN<8>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q8_m1(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q8_mN<1>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q8_m2(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q8_mN<2>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q8_m3(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q8_mN<3>(w, low, norm, mixed, packed, dim);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q8_m4(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q8_mN<4>(w, low, norm, mixed, packed, dim);
}

// Phase 3-A: Bit-exact width-M (M=2,3,4) weight-sharing hc_down_act (reads 181 MB ONCE per step).
template<int M>
__device__ static __forceinline__ void q4_bw_hc_down_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    __shared__ float part[M][256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = cols / 32;
    const int j = 2 * (tid & 3);
    const uint8_t* wr = w + size_t(row) * nb * 34;
    float v[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) v[t] = 0.f;
    for (int b = tid >> 2; b < nb; b += 64) {
        const uint8_t* p = wr + b * 34;
        const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
        const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
        const float wd = load_f16_align2(p);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const Q8ActBlock& a = x[size_t(t) * nb + b];
            int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
            d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
            v[t] += (wd * a.d) * float(d);
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) part[t][tid] = v[t];
    __syncthreads();
    if (tid < 32) {
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s += part[t][i * 32 + tid];
            s = wave_reduce_sum(s) / hc;
            if (!tid) {
                if (row < rank) low[size_t(t) * rank + row] = silu_f32(s);
                else low[size_t(M) * rank + size_t(t) * hc + (row - rank)] = 2.f * sigmoid_f32(s);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_down_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_bw_hc_down_mN<2>(w, x, low, cols, rank, hc);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_down_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_bw_hc_down_mN<3>(w, x, low, cols, rank, hc);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_down_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_bw_hc_down_mN<4>(w, x, low, cols, rank, hc);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_down_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_bw_hc_down_mN<8>(w, x, low, cols, rank, hc);
}

// Phase A: Bit-exact width-2 weight-sharing GEMV for Q6_K (reads weights ONCE for 2 tokens).
// Used for both attn_qkv_gate (30 layers) and output.weight (248,320 vocab = 417 MB).
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_m2(
        const uint8_t* __restrict__ w,
        const Q8ActBlock* __restrict__ x0, const Q8ActBlock* __restrict__ x1,
        float* __restrict__ out0, float* __restrict__ out1, int cols, int rows) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 256;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const uint8_t* wr = w + size_t(row) * blocks * 210;
    float sum0 = 0.f, sum1 = 0.f;
    for (int wave = 0; wave < 2; ++wave) {
        float local0 = 0.f, local1 = 0.f;
        for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
            const uint8_t* blk = wr + size_t(b) * 210;
            const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
            const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
            const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
            float pair0 = 0.f, pair1 = 0.f;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                const auto& a0 = x0[8 * b + g];
                const auto& a1 = x1[8 * b + g];
                int d0 = __builtin_amdgcn_sudot4(true, q0, true, a0.qs[off], 0, false);
                d0 = __builtin_amdgcn_sudot4(true, q1, true, a0.qs[off + 1], d0, false);
                int d1 = __builtin_amdgcn_sudot4(true, q0, true, a1.qs[off], 0, false);
                d1 = __builtin_amdgcn_sudot4(true, q1, true, a1.qs[off + 1], d1, false);
                pair0 += a0.d * float(d0 * scale);
                pair1 += a1.d * float(d1 * scale);
            }
            const float bd = load_f16_align2(blk + 208);
            local0 += bd * pair0;
            local1 += bd * pair1;
        }
        sum0 += local0;
        sum1 += local1;
    }
    const float v0 = wave_reduce_sum(sum0);
    const float v1 = wave_reduce_sum(sum1);
    if (!lane) {
        out0[row] = v0;
        out1[row] = v1;
    }
}

#if defined(Q4_MULTI) && defined(Q4_JOURNAL)
// Phase 3-B2: Bit-exact width-M (M=2,3,4) weight-sharing kernels for MTP verification.
// 1) q4_bw_q8_pair_mN: reads Q8_0 pair weights (Shared Gate/Up, Attn K/V) ONCE across M tokens.
template<int M>
__device__ static __forceinline__ void q4_bw_q8_pair_mN(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    __shared__ float part[M][256];
    const int row = blockIdx.x;
    const bool is_right = blockIdx.y != 0;
    const int tid = threadIdx.x;
    const int nb = cols / 32;
    const int j = 2 * (tid & 3);
    const uint8_t* wr = (is_right ? right : left) + size_t(row) * nb * 34;
    float v[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) v[t] = 0.f;
    for (int b = tid >> 2; b < nb; b += 64) {
        const uint8_t* p = wr + b * 34;
        const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
        const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
        const float wd = load_f16_align2(p);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const Q8ActBlock& a = x[size_t(t) * nb + b];
            int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
            d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
            v[t] += (wd * a.d) * float(d);
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) part[t][tid] = v[t];
    __syncthreads();
    if (tid < 32) {
        float* dst = is_right ? y1 : y0;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s += part[t][i * 32 + tid];
            s = wave_reduce_sum(s);
            if (!tid) dst[size_t(t) * y_stride + y_offset + row] = s;
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_q8_pair_m2(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_bw_q8_pair_mN<2>(left, right, x, y0, y1, cols, rows, y_stride, y_offset);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_q8_pair_m3(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_bw_q8_pair_mN<3>(left, right, x, y0, y1, cols, rows, y_stride, y_offset);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_q8_pair_m4(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_bw_q8_pair_mN<4>(left, right, x, y0, y1, cols, rows, y_stride, y_offset);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_q8_pair_m8(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_bw_q8_pair_mN<8>(left, right, x, y0, y1, cols, rows, y_stride, y_offset);
}

// 2) q4_bw_router_mN: reads FP32 router weights ONCE across M tokens (bit-exact with q4_router_rows).
template<int M>
__device__ static __forceinline__ void q4_bw_router_mN(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x, float* __restrict__ scores, int dim, int experts) {
    __shared__ float sums[M][8];
    const int t = threadIdx.x, row = blockIdx.x;
    const float* w = row == experts ? shared_w : router + size_t(row) * dim;
    float v[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) v[m] = 0.f;
    #pragma unroll 4
    for (int j = t * 2; j < dim; j += 512) {
        const float w0 = w[j], w1 = w[j + 1];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float* xm = x + size_t(m) * dim;
            v[m] = fmaf(xm[j], w0, v[m]);
            v[m] = fmaf(xm[j + 1], w1, v[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s = wave_reduce_sum(v[m]);
        if (!(t & 31)) sums[m][t >> 5] = s;
    }
    __syncthreads();
    if (!t) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            scores[size_t(m) * (experts + 1) + row] =
                ((sums[m][0] + sums[m][4]) + (sums[m][2] + sums[m][6])) +
                ((sums[m][1] + sums[m][5]) + (sums[m][3] + sums[m][7]));
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_m2(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x, float* __restrict__ scores, int dim, int experts) {
    q4_bw_router_mN<2>(router, shared_w, x, scores, dim, experts);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_m3(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x, float* __restrict__ scores, int dim, int experts) {
    q4_bw_router_mN<3>(router, shared_w, x, scores, dim, experts);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_m4(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x, float* __restrict__ scores, int dim, int experts) {
    q4_bw_router_mN<4>(router, shared_w, x, scores, dim, experts);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_m8(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x, float* __restrict__ scores, int dim, int experts) {
    q4_bw_router_mN<8>(router, shared_w, x, scores, dim, experts);
}

// 3) q4_bw_moe_dedup_small: 1-wave32 zero-gather/zero-scatter deduplicator for slots <= 32 (up to C=4/group).
// Writes out[0] = n_groups, out[1 + 2*g] = expert | (cnt << 16), out[1 + 2*g + 1] = packed 4x8-bit slot indices.
extern "C" __global__ __launch_bounds__(32) void q4_bw_moe_dedup_small(
        const int* __restrict__ ids, uint32_t* __restrict__ out, int slots) {
    __shared__ int sh_e[32];
    const int lane = threadIdx.x;
    const int e = (lane < slots) ? ids[lane] : -1;
    sh_e[lane] = e;
    __syncthreads();
    bool is_head = false;
    int cnt = 0;
    uint32_t packed = 0;
    if (lane < slots) {
        int prev = 0;
        for (int j = 0; j < lane; ++j) {
            if (sh_e[j] == e) ++prev;
        }
        if ((prev & 3) == 0) {
            is_head = true;
            for (int j = lane; j < slots && cnt < 4; ++j) {
                if (sh_e[j] == e) {
                    packed |= uint32_t(j) << (8 * cnt);
                    ++cnt;
                }
            }
        }
    }
    const uint64_t mask = __ballot(is_head);
    if (!lane) out[0] = uint32_t(__popcll(mask));
    if (is_head) {
        const int g = __popcll(mask & ((1ULL << lane) - 1ULL));
        out[1 + 2 * g] = (uint32_t(e) & 0xffffu) | (uint32_t(cnt) << 16);
        out[1 + 2 * g + 1] = packed;
    }
}

// Phase 8-2 / 19-B: 2-wave64 zero-gather/zero-scatter deduplicator for slots <= 64 (up to C=4/group).
extern "C" __global__ __launch_bounds__(64) void q4_bw_moe_dedup_64(
        const int* __restrict__ ids, uint32_t* __restrict__ out, int slots) {
    __shared__ int sh_e[64];
    __shared__ int wave_cnt[2];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int e = (tid < slots) ? ids[tid] : -1;
    sh_e[tid] = e;
    __syncthreads();
    bool is_head = false;
    int cnt = 0;
    uint32_t packed = 0;
    if (tid < slots) {
        int prev = 0;
        for (int j = 0; j < tid; ++j) {
            if (sh_e[j] == e) ++prev;
        }
        if ((prev & 3) == 0) {
            is_head = true;
            for (int j = tid; j < slots && cnt < 4; ++j) {
                if (sh_e[j] == e) {
                    packed |= uint32_t(j) << (8 * cnt);
                    ++cnt;
                }
            }
        }
    }
    const uint64_t mask = __ballot(is_head);
    const int w_total = __popcll(mask);
    if (!lane) wave_cnt[wave] = w_total;
    __syncthreads();
    if (!tid) out[0] = uint32_t(wave_cnt[0] + wave_cnt[1]);
    if (is_head) {
        const int g = (wave ? wave_cnt[0] : 0) + __popcll(mask & ((1ULL << lane) - 1ULL));
        out[1 + 2 * g] = (uint32_t(e) & 0xffffu) | (uint32_t(cnt) << 16);
        out[1 + 2 * g + 1] = packed;
    }
}

// 4) MoE Gate+Up deduplicated weight-sharing kernels (bit-exact with q4_bw_moe_gu_fused).
template<int C>
__device__ static __forceinline__ void q4_bw_moe_gu_iq3xxs_c(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols / 32;
    int tok[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        tok[k] = int((packed_slots >> (8 * k)) & 0xffu) / top;
    }
    const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * (nb / 8) * 98;
    const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * (nb / 8) * 98;
    float sg[C], su[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) { sg[k] = 0.f; su[k] = 0.f; }
    for (int g = lane; g < nb; g += 32) {
        const auto* bg = pg + (g / 8) * 98;
        const auto* bu = pu + (g / 8) * 98;
        const auto* qg = bg + 2 + (g & 7) * 8;
        const auto* qu = bu + 2 + (g & 7) * 8;
        const uint32_t auxg = load_u32_align2(bg + 66 + (g & 7) * 4);
        const uint32_t auxu = load_u32_align2(bu + 66 + (g & 7) * 4);
        int dg[C], du[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) { dg[k] = 0; du[k] = 0; }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned ssg = ksigns_iq2xs[(auxg >> (7 * j)) & 127];
            const unsigned ssu = ksigns_iq2xs[(auxu >> (7 * j)) & 127];
            {
                const uint32_t wg0 = q4_bw_negate_bytes4(iq3xxs_grid[qg[2 * j]], ssg);
                const uint32_t wu0 = q4_bw_negate_bytes4(iq3xxs_grid[qu[2 * j]], ssu);
                #pragma unroll
                for (int k = 0; k < C; ++k) {
                    const int32_t a0 = x[size_t(tok[k]) * nb + g].qs[2 * j];
                    dg[k] = __builtin_amdgcn_sudot4(true, wg0, true, a0, dg[k], false);
                    du[k] = __builtin_amdgcn_sudot4(true, wu0, true, a0, du[k], false);
                }
            }
            {
                const uint32_t wg1 = q4_bw_negate_bytes4(iq3xxs_grid[qg[2 * j + 1]], ssg >> 4);
                const uint32_t wu1 = q4_bw_negate_bytes4(iq3xxs_grid[qu[2 * j + 1]], ssu >> 4);
                #pragma unroll
                for (int k = 0; k < C; ++k) {
                    const int32_t a1 = x[size_t(tok[k]) * nb + g].qs[2 * j + 1];
                    dg[k] = __builtin_amdgcn_sudot4(true, wg1, true, a1, dg[k], false);
                    du[k] = __builtin_amdgcn_sudot4(true, wu1, true, a1, du[k], false);
                }
            }
        }
        const float bd_g = load_f16_align2(bg);
        const float bd_u = load_f16_align2(bu);
        const int sc_g = int(auxg >> 28);
        const int sc_u = int(auxu >> 28);
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const float ad = x[size_t(tok[k]) * nb + g].d;
            const int scg = (sc_g * dg[k] + dg[k] / 2) / 2;
            const int scu = (sc_u * du[k] + du[k] / 2) / 2;
            sg[k] = fmaf(bd_g * ad, float(scg), sg[k]);
            su[k] = fmaf(bd_u * ad, float(scu), su[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const float vg = wave_reduce_sum(sg[k]);
        const float vu = wave_reduce_sum(su[k]);
        if (!lane) {
            const int sl = int((packed_slots >> (8 * k)) & 0xffu);
            const int out_slot = (sl / top) * (top + 1) + (sl % top);
            yg[size_t(out_slot) * rows + row] = vg;
            yu[size_t(out_slot) * rows + row] = vu;
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_gu_dedup_iq3xxs(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_gu_iq3xxs_c<1>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_gu_iq3xxs_c<2>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_gu_iq3xxs_c<3>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else q4_bw_moe_gu_iq3xxs_c<4>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
}

template<int C>
__device__ static __forceinline__ void q4_bw_moe_gu_iq4xs_c(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int g = lane & 7;
    const int nb = cols / 32;
    int tok[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        tok[k] = int((packed_slots >> (8 * k)) & 0xffu) / top;
    }
    const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * (nb / 8) * 136;
    const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * (nb / 8) * 136;
    float sg[C], su[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) { sg[k] = 0.f; su[k] = 0.f; }
    for (int block = lane >> 3; block < nb / 8; block += 4) {
        const uint8_t* bg = pg + block * 136;
        const uint8_t* bu = pu + block * 136;
        const int scg = ((bg[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((bg[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
        const int scu = ((bu[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((bu[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
        const uint2* qgp = reinterpret_cast<const uint2*>(bg + 8 + 16 * g);
        const uint2* qup = reinterpret_cast<const uint2*>(bu + 8 + 16 * g);
        int dg[C], du[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) { dg[k] = 0; du[k] = 0; }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 qgh = qgp[half];
            const uint2 quh = qup[half];
            const uint32_t qg2[2] = {qgh.x, qgh.y};
            const uint32_t qu2[2] = {quh.x, quh.y};
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = half * 2 + jj;
                const uint32_t wg0 = iq4_lookup(qg2[jj]);
                const uint32_t wg1 = iq4_lookup(qg2[jj] >> 4);
                const uint32_t wu0 = iq4_lookup(qu2[jj]);
                const uint32_t wu1 = iq4_lookup(qu2[jj] >> 4);
                #pragma unroll
                for (int k = 0; k < C; ++k) {
                    const Q8ActBlock& a = x[size_t(tok[k]) * nb + 8 * block + g];
                    const int32_t a0 = a.qs[j], a1 = a.qs[j + 4];
                    dg[k] = __builtin_amdgcn_sudot4(true, wg0, true, a0, dg[k], false);
                    dg[k] = __builtin_amdgcn_sudot4(true, wg1, true, a1, dg[k], false);
                    du[k] = __builtin_amdgcn_sudot4(true, wu0, true, a0, du[k], false);
                    du[k] = __builtin_amdgcn_sudot4(true, wu1, true, a1, du[k], false);
                }
            }
        }
        const float bd_g = load_f16_align2(bg);
        const float bd_u = load_f16_align2(bu);
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const float ad = x[size_t(tok[k]) * nb + 8 * block + g].d;
            sg[k] = fmaf(bd_g * ad, float(dg[k] * scg), sg[k]);
            su[k] = fmaf(bd_u * ad, float(du[k] * scu), su[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const float vg = wave_reduce_sum(sg[k]);
        const float vu = wave_reduce_sum(su[k]);
        if (!lane) {
            const int sl = int((packed_slots >> (8 * k)) & 0xffu);
            const int out_slot = (sl / top) * (top + 1) + (sl % top);
            yg[size_t(out_slot) * rows + row] = vg;
            yu[size_t(out_slot) * rows + row] = vu;
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_gu_dedup_iq4xs(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_gu_iq4xs_c<1>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_gu_iq4xs_c<2>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_gu_iq4xs_c<3>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else q4_bw_moe_gu_iq4xs_c<4>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
}

template<int C>
__device__ static __forceinline__ void q4_bw_moe_gu_iq3s_c(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int g = lane & 7;
    const int nb = cols / 32;
    int tok[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        tok[k] = int((packed_slots >> (8 * k)) & 0xffu) / top;
    }
    const uint8_t* pg = wg + size_t(e) * stride + size_t(row) * (nb / 8) * 110;
    const uint8_t* pu = wu + size_t(e) * stride + size_t(row) * (nb / 8) * 110;
    float sg[C], su[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) { sg[k] = 0.f; su[k] = 0.f; }
    for (int block = lane >> 3; block < nb / 8; block += 4) {
        const uint8_t* bg = pg + block * 110;
        const uint8_t* bu = pu + block * 110;
        const int scg = 1 + 2 * ((bg[106 + g / 2] >> (4 * (g & 1))) & 15);
        const int scu = 1 + 2 * ((bu[106 + g / 2] >> (4 * (g & 1))) & 15);
        const uint8_t hbg = bg[66 + g], hbu = bu[66 + g];
        int dg[C], du[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) { dg[k] = 0; du[k] = 0; }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t qg = iq3s_grid[bg[2 + 8 * g + j] + 256 * ((hbg >> j) & 1)];
            const unsigned ssg = (bg[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
            const uint32_t wg_v = q4_bw_negate_bytes4(qg, ssg);
            const uint32_t qu = iq3s_grid[bu[2 + 8 * g + j] + 256 * ((hbu >> j) & 1)];
            const unsigned ssu = (bu[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
            const uint32_t wu_v = q4_bw_negate_bytes4(qu, ssu);
            #pragma unroll
            for (int k = 0; k < C; ++k) {
                const int32_t aj = x[size_t(tok[k]) * nb + 8 * block + g].qs[j];
                dg[k] = __builtin_amdgcn_sudot4(true, wg_v, true, aj, dg[k], false);
                du[k] = __builtin_amdgcn_sudot4(true, wu_v, true, aj, du[k], false);
            }
        }
        const float bd_g = load_f16_align2(bg);
        const float bd_u = load_f16_align2(bu);
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const float ad = x[size_t(tok[k]) * nb + 8 * block + g].d;
            sg[k] = fmaf(bd_g * ad, float(dg[k] * scg), sg[k]);
            su[k] = fmaf(bd_u * ad, float(du[k] * scu), su[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const float vg = wave_reduce_sum(sg[k]);
        const float vu = wave_reduce_sum(su[k]);
        if (!lane) {
            const int sl = int((packed_slots >> (8 * k)) & 0xffu);
            const int out_slot = (sl / top) * (top + 1) + (sl % top);
            yg[size_t(out_slot) * rows + row] = vg;
            yu[size_t(out_slot) * rows + row] = vu;
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_gu_dedup_iq3s(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_gu_iq3s_c<1>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_gu_iq3s_c<2>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_gu_iq3s_c<3>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else q4_bw_moe_gu_iq3s_c<4>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
}

// 5) MoE Down deduplicated weight-sharing kernels (bit-exact with q4_bw_moe_down_sub16 / q4k).
template<int C>
__device__ static __forceinline__ void q4_bw_moe_down_iq4xs_c(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    if (row >= rows) return;
    const int sub = threadIdx.x & 15;
    const int g = sub & 7;
    const int block = sub >> 3;
    const int nb = cols / 32;
    int out_slot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        out_slot[k] = (sl / top) * (top + 1) + (sl % top);
    }
    const uint8_t* b = w + size_t(e) * stride + (size_t(row) * 2 + block) * 136;
    const float d = load_f16_align2(b);
    const int scale = ((b[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((b[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
    const uint2* qp = reinterpret_cast<const uint2*>(b + 8 + 16 * g);
    const uint2 q01 = qp[0];
    const uint2 q23 = qp[1];
    const uint32_t q[4] = {q01.x, q01.y, q23.x, q23.y};
    int dot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) dot[k] = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t wlo = iq4_lookup(q[j]);
        const uint32_t whi = iq4_lookup(q[j] >> 4);
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const Q8ActBlock& a = x[size_t(out_slot[k]) * nb + 8 * block + g];
            dot[k] = __builtin_amdgcn_sudot4(true, wlo, true, a.qs[j], dot[k], false);
            dot[k] = __builtin_amdgcn_sudot4(true, whi, true, a.qs[j + 4], dot[k], false);
        }
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const float ad = x[size_t(out_slot[k]) * nb + 8 * block + g].d;
        const float val = q4_bw_sub16_reduce_sum(fmaf(d * ad, float(dot[k] * scale), 0.0f));
        if (!sub) y[size_t(out_slot[k]) * rows + row] = val;
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_sub16_dedup_iq4xs(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_down_iq4xs_c<1>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_down_iq4xs_c<2>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_down_iq4xs_c<3>(w, x, y, cols, rows, e, w1, stride, top);
    else q4_bw_moe_down_iq4xs_c<4>(w, x, y, cols, rows, e, w1, stride, top);
}

template<int C>
__device__ static __forceinline__ void q4_bw_moe_down_iq3s_c(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    if (row >= rows) return;
    const int sub = threadIdx.x & 15;
    const int g = sub & 7;
    const int block = sub >> 3;
    const int nb = cols / 32;
    int out_slot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        out_slot[k] = (sl / top) * (top + 1) + (sl % top);
    }
    const uint8_t* b = w + size_t(e) * stride + (size_t(row) * 2 + block) * 110;
    const float d = load_f16_align2(b);
    const int scale = 1 + 2 * ((b[106 + g / 2] >> (4 * (g & 1))) & 15);
    const uint8_t hbits = b[66 + g];
    int dot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) dot[k] = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = iq3s_grid[b[2 + 8 * g + j] + 256 * ((hbits >> j) & 1)];
        const unsigned signs = (b[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
        const uint32_t wv = q4_bw_negate_bytes4(q, signs);
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const int32_t aj = x[size_t(out_slot[k]) * nb + 8 * block + g].qs[j];
            dot[k] = __builtin_amdgcn_sudot4(true, wv, true, aj, dot[k], false);
        }
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const float ad = x[size_t(out_slot[k]) * nb + 8 * block + g].d;
        const float val = q4_bw_sub16_reduce_sum(fmaf(d * ad, float(dot[k] * scale), 0.0f));
        if (!sub) y[size_t(out_slot[k]) * rows + row] = val;
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_sub16_dedup_iq3s(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_down_iq3s_c<1>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_down_iq3s_c<2>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_down_iq3s_c<3>(w, x, y, cols, rows, e, w1, stride, top);
    else q4_bw_moe_down_iq3s_c<4>(w, x, y, cols, rows, e, w1, stride, top);
}

template<int C>
__device__ static __forceinline__ void q4_bw_moe_down_q4k_c(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int lane = threadIdx.x & 7;
    const int col = lane & 3;
    const int blocks = cols / 256;
    const int nb = cols / 32;
    int out_slot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        out_slot[k] = (sl / top) * (top + 1) + (sl % top);
    }
    const uint8_t* row_ptr = w + size_t(e) * stride + size_t(row) * blocks * 144;
    float partial[C][4];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        partial[k][0] = 0.f; partial[k][1] = 0.f; partial[k][2] = 0.f; partial[k][3] = 0.f;
    }
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * 144;
        const uint8_t* sc = blk + 4;
        const float d = load_f16_align2(blk);
        const float dmin = load_f16_align2(blk + 2);
        #pragma unroll
        for (int pair = lane >> 2; pair < 4; pair += 2) {
            const uint32_t q0 = load_u32_unaligned(blk + 16 + 4 * col + pair * 32);
            const uint32_t q1 = load_u32_unaligned(blk + 16 + 4 * (col + 4) + pair * 32);
            float weighted[C], correction[C];
            #pragma unroll
            for (int k = 0; k < C; ++k) { weighted[k] = 0.f; correction[k] = 0.f; }
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                const int g = 2 * pair + parity;
                const int scale = g < 4 ? sc[g] & 63 : (sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4);
                const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[4 + g] >> 4) | ((sc[g] >> 6) << 4);
                const uint32_t v0 = (q0 >> (parity * 4)) & 0x0f0f0f0fu;
                const uint32_t v1 = (q1 >> (parity * 4)) & 0x0f0f0f0fu;
                #pragma unroll
                for (int k = 0; k < C; ++k) {
                    const Q8ActBlock& a = x[size_t(out_slot[k]) * nb + 8 * b + g];
                    int dot = __builtin_amdgcn_sudot4(true, v0, true, a.qs[col], 0, false);
                    int sum = __builtin_amdgcn_sudot4(true, 0x01010101, true, a.qs[col], 0, false);
                    dot = __builtin_amdgcn_sudot4(true, v1, true, a.qs[col + 4], dot, false);
                    sum = __builtin_amdgcn_sudot4(true, 0x01010101, true, a.qs[col + 4], sum, false);
                    weighted[k] += a.d * float(dot * scale);
                    correction[k] += a.d * float(sum * minimum);
                }
            }
            #pragma unroll
            for (int k = 0; k < C; ++k) {
#ifdef QWEN_EXACT_DOWN
                const float offset = dmin * correction[k];
                partial[k][2 * (b & 1) + (pair >> 1)] += fmaf(d, weighted[k], -offset);
#else
                partial[k][2 * (b & 1) + (pair >> 1)] += d * weighted[k] - dmin * correction[k];
#endif
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const float val = fold32(partial[k]);
        if (!lane) y[size_t(out_slot[k]) * rows + row] = val;
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_q4k_dedup(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_down_q4k_c<1>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_down_q4k_c<2>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_down_q4k_c<3>(w, x, y, cols, rows, e, w1, stride, top);
    else q4_bw_moe_down_q4k_c<4>(w, x, y, cols, rows, e, w1, stride, top);
}

// Phase 6-B1: Bit-exact width-M (M=2,3,4) weight-sharing BF16 GEMV for indexer (k_proj / q_proj).
template<int M>
__device__ static __forceinline__ void q4_bw_bf16_mN(
        const uint16_t* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int l = threadIdx.x & 31;
    const uint16_t* wr = w + size_t(r) * cols;
    float v[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) v[t] = 0.f;
    for (int wave = 0; wave < 8; ++wave) {
        float part[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) part[t] = 0.f;
        for (int i = 2 * (wave * 32 + l); i < cols; i += 512) {
            const float w0 = __uint_as_float(unsigned(wr[i]) << 16);
            const float w1 = __uint_as_float(unsigned(wr[i + 1]) << 16);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                part[t] = fmaf(w0, x[size_t(t) * cols + i], part[t]);
                part[t] = fmaf(w1, x[size_t(t) * cols + i + 1], part[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float u = wave_reduce_sum(part[t]);
            if (l == wave) v[t] = u;
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float u = wave_reduce_sum(v[t]);
        if (!l) out[size_t(t) * rows + r] = u;
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_bf16_m2(
        const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_bf16_mN<2>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_bf16_m3(
        const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_bf16_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_bf16_m4(
        const uint16_t* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_bf16_mN<4>(w, x, out, cols, rows);
}

// Phase 19-D: Q8_0 HC up+mix+pack M=8 for UD-IQ3_XXS DFlash 2 verify.
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q8_m8(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    q4_bw_hc_up_mix_q8_mN<8>(w, low, norm, mixed, packed, dim);
}

// Phase 20-D: Wide L2-resident Q6_K HC up+mix+pack (grid=(dim/32, M, 1) -> 128..512 WGs across all 96 CUs).
// Eliminates 64-WG CU starvation (80x/rd) on UD-IQ4_XS; 100% 0-ULP exact.
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q6_wide(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    const size_t t = blockIdx.y;
    q4_bw_hc_up_mix_q6_mN<1>(
        w,
        low + t * 256,
        norm + t * size_t(4 * dim),
        mixed + t * size_t(dim),
        packed + t * size_t(dim >> 5),
        dim);
}

// Phase 19-D: 100% 0-ULP bit-exact LDS-cached Q6_K lm_head + block-level argmax (M=2,3,4,8).
// Eliminates 4-8 MB full-vocab logits VRAM write/read and all M mtp_groups launches.
// Grid: (1024, 1, 1) -> 4,096 waves across 96 CUs; Block: (128, 1, 1); cols must be 2048 (nb=64).
template<int M>
__device__ static __forceinline__ void q4_bw_q6_argmax_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        Choice* __restrict__ groups, int cols, int rows) {
    __shared__ Q8ActBlock s_x[M][64];
    __shared__ Choice w_best[4][M];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = cols >> 5; // 64
    const int total_u4 = (M * nb * 10) >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(x);
    uint4* dst4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < total_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();

    const int blocks = cols >> 8; // 8
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;

    float best_v[M];
    int best_i[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) { best_v[t] = -INFINITY; best_i[t] = -1; }

    const int row_step = int(gridDim.x) * 4;
    for (int row = int(blockIdx.x) * 4 + warp; row < rows; row += row_step) {
        const uint8_t* wr = w + size_t(row) * blocks * 210;
        float sum[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] = 0.f;
        for (int wave = 0; wave < 2; ++wave) {
            float local[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) local[t] = 0.f;
            for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
                const uint8_t* blk = wr + size_t(b) * 210;
                const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
                const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
                const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
                const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
                float pair[M];
                #pragma unroll
                for (int t = 0; t < M; ++t) pair[t] = 0.f;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int g = 4 * half_idx + group + 2 * i;
                    const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                    const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                    const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                    const int idx_b = 8 * b + g;
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const auto& a = s_x[t][idx_b];
                        int d = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                        d = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], d, false);
                        pair[t] += a.d * float(d * scale);
                    }
                }
                const float bd = load_f16_align2(blk + 208);
                #pragma unroll
                for (int t = 0; t < M; ++t) local[t] += bd * pair[t];
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) sum[t] += local[t];
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float v = wave_reduce_sum(sum[t]);
            if (!lane) {
#ifdef Q4_LOGITS_TEST
                // Dedicated test image only. The Rust verifier reserves the tail
                // after all eight rows of Choice scratch (never a journal slot).
                static_assert(sizeof(Choice) == 8, "unexpected Choice stride");
                reinterpret_cast<float*>(groups + 8 * gridDim.x)[size_t(t) * rows + row] = v;
#endif
                if (!isnan(best_v[t]) && (isnan(v) || best_i[t] < 0 || v > best_v[t] || (v == best_v[t] && row < best_i[t]))) {
                    best_v[t] = v;
                    best_i[t] = row;
                }
            }
        }
    }
    if (!lane) {
        #pragma unroll
        for (int t = 0; t < M; ++t) w_best[warp][t] = Choice{best_v[t], best_i[t]};
    }
    __syncthreads();
    if (tid < M) {
        Choice best = w_best[0][tid];
        #pragma unroll
        for (int w_i = 1; w_i < 4; ++w_i) {
            const Choice c = w_best[w_i][tid];
            if (!isnan(best.value) && (isnan(c.value) || (c.id >= 0 && (best.id < 0 || c.value > best.value || (c.value == best.value && c.id < best.id))))) {
                best = c;
            }
        }
        groups[size_t(tid) * gridDim.x + blockIdx.x] = best;
    }
}

#ifdef Q4_LOGITS_TEST
// Fail closed if a diagnostic image is ever paired with a production binary.
#define q4_bw_q6_argmax_m2 q4_audit_argmax_m2
#define q4_bw_q6_argmax_m3 q4_audit_argmax_m3
#define q4_bw_q6_argmax_m4 q4_audit_argmax_m4
#define q4_bw_q6_argmax_m8 q4_audit_argmax_m8
#endif
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_argmax_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, Choice* __restrict__ groups, int cols, int rows) {
    q4_bw_q6_argmax_mN<2>(w, x, groups, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_argmax_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, Choice* __restrict__ groups, int cols, int rows) {
    q4_bw_q6_argmax_mN<3>(w, x, groups, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_argmax_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, Choice* __restrict__ groups, int cols, int rows) {
    q4_bw_q6_argmax_mN<4>(w, x, groups, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_argmax_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, Choice* __restrict__ groups, int cols, int rows) {
    q4_bw_q6_argmax_mN<8>(w, x, groups, cols, rows);
}

// Single-launch batched argmax pass 2 across M tokens (Grid: (M, 1, 1), Block: (256, 1, 1)).
extern "C" __global__ __launch_bounds__(256) void q4_bw_argmax_batch_pass2(
        const Choice* __restrict__ groups, int group_count, int* __restrict__ out_ids) {
    __shared__ Choice warp_best[8];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const Choice* gt = groups + size_t(t) * group_count;
    Choice best{-INFINITY, -1};
    for (int i = tid; i < group_count; i += 256) {
        const Choice c = gt[i];
        if (!isnan(best.value) && (isnan(c.value) || (c.id >= 0 && (best.id < 0 || c.value > best.value || (c.value == best.value && c.id < best.id))))) {
            best = c;
        }
    }
    #pragma unroll
    for (int s = 16; s; s >>= 1) {
        const float ov = __shfl_xor(best.value, s, 32);
        const int oi = __shfl_xor(best.id, s, 32);
        if (!isnan(best.value) && (isnan(ov) || (oi >= 0 && (best.id < 0 || ov > best.value || (ov == best.value && oi < best.id))))) {
            best.value = ov;
            best.id = oi;
        }
    }
    if (!lane) warp_best[warp] = best;
    __syncthreads();
    if (warp == 0) {
        Choice b = (lane < 8) ? warp_best[lane] : Choice{-INFINITY, -1};
        #pragma unroll
        for (int s = 4; s; s >>= 1) {
            const float ov = __shfl_xor(b.value, s, 32);
            const int oi = __shfl_xor(b.id, s, 32);
            if (!isnan(b.value) && (isnan(ov) || (oi >= 0 && (b.id < 0 || ov > b.value || (ov == b.value && oi < b.id))))) {
                b.value = ov;
                b.id = oi;
            }
        }
        if (!lane) out_ids[t] = isnan(b.value) ? -1 : b.id;
    }
}

// ============================================================================
// Phase 20-B2 / 20-B3: 100% 0-ULP bit-exact high-occupancy decode kernels for Qwen4 DFlash 2.
// Winners kept from 20-B2: q4_bw_q6_lds_m8 (+3.5% IQ3 m=8), q4_bw_hc_head_mix_pack (+1.1%),
// q4_gdn_state_step_s0 + q4_gdn_restore_all (+2.5%).
// New in 20-B3: router+shared_gu fusion, select+dedup fusion, moe_down+shared_down fusion,
// merge_add+hc_norm_pack fusion (eliminating ~160 GPU pipeline drains per round).
// ============================================================================

// 1) Proven +3.5% LDS-cached Q6_K GEMM for m=8 (delta_proj_qz IQ3_XXS).
template<int M>
__device__ static __forceinline__ void q4_bw_q6_lds_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    __shared__ Q8ActBlock s_x[M][64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = cols >> 5;
    const int total_u4 = (M * nb * 10) >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(x);
    uint4* dst4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < total_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();

    const int blocks = cols >> 8;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const int row_step = int(gridDim.x) * 4;
    for (int row = int(blockIdx.x) * 4 + warp; row < rows; row += row_step) {
        const uint8_t* wr = w + size_t(row) * blocks * 210;
        float sum[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] = 0.f;
        for (int wave = 0; wave < 2; ++wave) {
            float local[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) local[t] = 0.f;
            for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
                const uint8_t* blk = wr + size_t(b) * 210;
                const uint32_t lo0 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * off);
                const uint32_t lo1 = load_u32_align2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
                const uint32_t hi0 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * off);
                const uint32_t hi1 = load_u32_align2(blk + 128 + 32 * half_idx + 4 * (off + 1));
                float pair[M];
                #pragma unroll
                for (int t = 0; t < M; ++t) pair[t] = 0.f;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int g = 4 * half_idx + group + 2 * i;
                    const uint32_t q0 = u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                    const uint32_t q1 = u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                    const int scale = int(int8_t(blk[192 + 2 * g + off / 4]));
                    const int idx_b = 8 * b + g;
                    #pragma unroll
                    for (int t = 0; t < M; ++t) {
                        const auto& a = s_x[t][idx_b];
                        int d = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                        d = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], d, false);
                        pair[t] += a.d * float(d * scale);
                    }
                }
                const float bd = load_f16_align2(blk + 208);
                #pragma unroll
                for (int t = 0; t < M; ++t) local[t] += bd * pair[t];
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) sum[t] += local[t];
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float v = wave_reduce_sum(sum[t]);
            if (!lane) out[size_t(t) * rows + row] = v;
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_lds_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_lds_mN<8>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_lds_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_lds_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q6_lds_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_q6_lds_mN<4>(w, x, out, cols, rows);
}

// Phase 24 Pillar 2: Hoisted LDS-cached Q5_K GEMM (M=3,4,8; cols=2048) & wide Q8_0 HC up+mix+pack.
template<int M>
__device__ static __forceinline__ void q4_bw_q5k_lds_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    __shared__ Q8ActBlock s_x[M][64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = cols >> 5;
    const int total_u4 = (M * nb * 10) >> 2;
    const uint4* src4 = reinterpret_cast<const uint4*>(x);
    uint4* dst4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < total_u4; i += 128) dst4[i] = src4[i];
    __syncthreads();

    const int blocks = cols >> 8;
    const int pair = (lane >> 2) & 3;
    const int col = lane & 3;
    const int row_step = int(gridDim.x) * 4;
    for (int row = int(blockIdx.x) * 4 + warp; row < rows; row += row_step) {
        const uint8_t* wr = w + size_t(row) * blocks * 176;
        float sum[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] = 0.f;
        for (int b = lane >> 4; b < blocks; b += 2) {
            const uint8_t* blk = wr + size_t(b) * 176;
            const uint8_t* sc = blk + 4;
            const float d = load_f16_align2(blk);
            const float dmin = load_f16_align2(blk + 2);
            const uint8_t* q0p = blk + 16 + 4 * col;
            const uint8_t* q1p = q0p + 16;
            const uint32_t ql0 = load_u32_unaligned(q0p + 32 + pair * 32);
            const uint32_t ql1 = load_u32_unaligned(q1p + 32 + pair * 32);
            const uint32_t qh0 = load_u32_unaligned(q0p);
            const uint32_t qh1 = load_u32_unaligned(q1p);
            float weighted[M], correction[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) { weighted[t] = 0.f; correction[t] = 0.f; }
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                const int g = 2 * pair + parity;
                const int scale = g < 4 ? sc[g] & 63 : (sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4);
                const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[4 + g] >> 4) | ((sc[g] >> 6) << 4);
                const uint32_t v0 = ((ql0 >> (parity * 4)) & 0x0f0f0f0fu) | (((qh0 >> g) & 0x01010101u) << 4);
                const uint32_t v1 = ((ql1 >> (parity * 4)) & 0x0f0f0f0fu) | (((qh1 >> g) & 0x01010101u) << 4);
                const int idx_b = 8 * b + g;
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    const auto& a = s_x[t][idx_b];
                    const uint32_t u0 = a.qs[col];
                    const uint32_t u1 = a.qs[col + 4];
                    int dot = __builtin_amdgcn_sudot4(true, v0, true, u0, 0, false);
                    int sx  = __builtin_amdgcn_sudot4(true, 0x01010101, true, u0, 0, false);
                    dot = __builtin_amdgcn_sudot4(true, v1, true, u1, dot, false);
                    sx  = __builtin_amdgcn_sudot4(true, 0x01010101, true, u1, sx, false);
                    weighted[t] += a.d * float(dot * scale);
                    correction[t] += a.d * float(sx * minimum);
                }
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                sum[t] += fmaf(d, weighted[t], -dmin * correction[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const float v = wave_reduce_sum(sum[t]);
            if (!lane) out[size_t(t) * rows + row] = v;
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_lds_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_lds_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_lds_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_lds_mN<4>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_bw_q5k_lds_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_bw_q5k_lds_mN<8>(w, x, out, cols, rows);
}

extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_up_mix_q8_wide(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    const size_t t = blockIdx.y;
    q4_bw_hc_up_mix_q8_mN<1>(
        w,
        low + t * 256,
        norm + t * size_t(4 * dim),
        mixed + t * size_t(dim),
        packed + t * size_t(dim >> 5),
        dim);
}

// Phase 24 Pillar 2: Wide L2-resident HC Down (grid=(260, M, 1), block=256).
// 100% 0-bit FP32 exact with q4_bw_hc_down_mN; eliminates 260-WG tail and 40-80 KiB L1D thrashing.
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_down_wide(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc, int M) {
    __shared__ float part[256];
    const int row = int(blockIdx.x);
    const int t = int(blockIdx.y);
    const int tid = threadIdx.x;
    const int nb = cols >> 5;
    const int j = 2 * (tid & 3);
    const uint8_t* wr = w + size_t(row) * nb * 34;
    const Q8ActBlock* xt = x + size_t(t) * nb;
    float v = 0.f;
    for (int b = tid >> 2; b < nb; b += 64) {
        const uint8_t* p = wr + b * 34;
        const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
        const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
        const float wd = load_f16_align2(p);
        const Q8ActBlock& a = xt[b];
        int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
        d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
        v += (wd * a.d) * float(d);
    }
    part[tid] = v;
    __syncthreads();
    if (tid < 32) {
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s += part[i * 32 + tid];
        s = wave_reduce_sum(s) / hc;
        if (!tid) {
            if (row < rank) low[size_t(t) * rank + row] = silu_f32(s);
            else low[size_t(M) * rank + size_t(t) * hc + (row - rank)] = 2.f * sigmoid_f32(s);
        }
    }
}

// 2) Batched 0-ULP output-head HC mix + Q8 pack directly into target Q8ActBlock buffer.
__device__ static __forceinline__ float q4_hc_head_mix_val(
        const float* __restrict__ norm, const float* __restrict__ gate, int j, int dim, int hc) {
    #pragma clang fp contract(off)
    float v = norm[j] * sigmoid_f32(gate[j]);
    for (int i = 1; i < hc; ++i) v += norm[i * dim + j] * sigmoid_f32(gate[i * dim + j]);
    return v / hc;
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_hc_head_mix_pack(
        const float* __restrict__ norm, const float* __restrict__ gate,
        Q8ActBlock* __restrict__ packed, int dim, int hc) {
    norm += size_t(blockIdx.z) * dim * hc;
    gate += size_t(blockIdx.z) * dim * hc;
    packed += size_t(blockIdx.z) * (dim >> 5);
    __shared__ float row[256];
    const int t = threadIdx.x;
    const int j = int(blockIdx.x) * 256 + t;
    row[t] = q4_hc_head_mix_val(norm, gate, j, dim, hc);
    __syncthreads();
    pack_gqa_head(row, packed, int(blockIdx.x), t, 256);
}

// 3) S^(0)-only DeltaNet journal + single-launch 30-layer float4 coalesced replay restore.
struct Q4GdnRestoreDesc {
    float* hist_dst;
    const float* hist_src;
    float* state_dst;
    const float* state_s0;
};

extern "C" __global__ __launch_bounds__(128) void q4_gdn_state_step_s0(
        const float* __restrict__ qkv_conv,
        const float* __restrict__ g_in,
        const float* __restrict__ beta_in,
        float* __restrict__ ssm_state,
        float* __restrict__ raw_out,
        int conv_dim,
        int h_k,
        int h_v,
        int M,
        float* __restrict__ saved) {
    const int h_idx = blockIdx.x;
    const int col_grp = blockIdx.y;
    const int col_local = threadIdx.x >> 3;
    const int lane_in_col = threadIdx.x & 7;
    const int col = col_grp * 16 + col_local;

    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const int rec_stride = key_dim + h_v + h_v * 128;
    const float scale = 0.08838834764831845f;

    const size_t head_off = (size_t(h_idx) * 128 + col) * 128;
    float* head_state = ssm_state + head_off;
    float* saved_s0 = saved + head_off;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float sv = head_state[r * 8 + lane_in_col];
        s_reg[r] = sv;
        saved_s0[r * 8 + lane_in_col] = sv;
    }

    float* recs_base = saved + size_t(h_v) * 128 * 128;
    for (int t = 0; t < M; ++t) {
        const float* row_qkv = qkv_conv + size_t(t) * conv_dim;
        const float* q_t = row_qkv + iq1 * 128;
        const float* k_t = row_qkv + key_dim + iq1 * 128;
        const float* v_t = row_qkv + 2 * key_dim + h_idx * 128;

        const float g_val = expf(g_in[size_t(t) * h_v + h_idx]);
        const float beta_val = beta_in[size_t(t) * h_v + h_idx];
        const float v_col = v_t[col];

        float kv_part = 0.0f;
        float k_reg[16], q_reg[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r * 8 + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
            kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
        }
        const float kv_col = sub8_reduce_sum(kv_part);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        if (t + 1 < M) {
            float* rec = recs_base + size_t(t) * rec_stride;
            if (h_idx < h_k && col_grp == 0) {
                rec[h_idx * 128 + threadIdx.x] = row_qkv[key_dim + h_idx * 128 + threadIdx.x];
            }
            if (col == 0 && lane_in_col == 0) {
                rec[key_dim + h_idx] = g_val;
            }
            if (lane_in_col == 0) {
                rec[key_dim + h_v + h_idx * 128 + col] = delta_col;
            }
        }

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(g_val, s_reg[r], k_reg[r] * delta_col);
            out_part = fmaf(s_reg[r], q_reg[r], out_part);
        }
        const float out_col = sub8_reduce_sum(out_part) * scale;
        if (lane_in_col == 0) {
            raw_out[(size_t(t) * h_v + h_idx) * 128 + col] = out_col;
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        head_state[r * 8 + lane_in_col] = s_reg[r];
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_gdn_restore_all(
        const Q4GdnRestoreDesc* __restrict__ descs,
        int conv_dim,
        int h_k,
        int h_v,
        int keep) {
    const int h_idx = blockIdx.x;
    const int col_grp = blockIdx.y;
    const int layer = blockIdx.z;
    const int tid = threadIdx.x;
    const Q4GdnRestoreDesc desc = descs[layer];

    const int total_hist = conv_dim * 3;
    const int layer_tid = (h_idx * 8 + col_grp) * 128 + tid;
    const int layer_nth = h_v * 8 * 128;
    const float* h_src = desc.hist_src + size_t(keep - 1) * total_hist;
    for (int idx = layer_tid; idx < total_hist; idx += layer_nth) {
        desc.hist_dst[idx] = h_src[idx];
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const int rec_stride = key_dim + h_v + h_v * 128;
    const float* recs = desc.state_s0 + size_t(h_v) * 128 * 128;
    #pragma unroll
    for (int c_pass = 0; c_pass < 4; ++c_pass) {
        const int col = col_grp * 16 + c_pass * 4 + warp;
        const size_t f4_off = (size_t(h_idx) * 128 + col) * 32 + lane;
        float4 sv = reinterpret_cast<const float4*>(desc.state_s0)[f4_off];
        for (int t = 0; t < keep; ++t) {
            const float* rec = recs + size_t(t) * rec_stride;
            const float g_val = rec[key_dim + h_idx];
            const float delta_col = rec[key_dim + h_v + h_idx * 128 + col];
            const float4 kv = reinterpret_cast<const float4*>(rec + iq1 * 128)[lane];
            sv.x = fmaf(g_val, sv.x, kv.x * delta_col);
            sv.y = fmaf(g_val, sv.y, kv.y * delta_col);
            sv.z = fmaf(g_val, sv.z, kv.z * delta_col);
            sv.w = fmaf(g_val, sv.w, kv.w * delta_col);
        }
        reinterpret_cast<float4*>(desc.state_dst)[f4_off] = sv;
    }
}

// 4) Phase 20-B3: Fused Router + Shared Gate/Up (1,281 WGs = 13.3 WGs/CU; eliminates 40 drains + 257-WG tail).
template<int M>
__device__ static __forceinline__ void q4_bw_router_shared_gu_mN(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    __shared__ float smem[M][256];
    const int bx = int(blockIdx.x);
    const int tid = threadIdx.x;
    if (bx <= experts) {
        const float* w = (bx == experts) ? shared_w : (router + size_t(bx) * dim);
        float v[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) v[m] = 0.f;
        #pragma unroll 4
        for (int j = tid * 2; j < dim; j += 512) {
            const float w0 = w[j], w1 = w[j + 1];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xm = x_mixed + size_t(m) * dim;
                v[m] = fmaf(xm[j], w0, v[m]);
                v[m] = fmaf(xm[j + 1], w1, v[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = wave_reduce_sum(v[m]);
            if (!(tid & 31)) smem[m][tid >> 5] = s;
        }
        __syncthreads();
        if (!tid) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                scores[size_t(m) * (experts + 1) + bx] =
                    ((smem[m][0] + smem[m][4]) + (smem[m][2] + smem[m][6])) +
                    ((smem[m][1] + smem[m][5]) + (smem[m][3] + smem[m][7]));
            }
        }
        return;
    }
    const int sidx = bx - (experts + 1);
    const bool is_right = sidx >= ff;
    const int row = is_right ? (sidx - ff) : sidx;
    if (row >= ff) return;
    const int nb = dim >> 5;
    const int j = 2 * (tid & 3);
    const uint8_t* wr = (is_right ? su_w : sg_w) + size_t(row) * nb * 34;
    float v[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) v[t] = 0.f;
    for (int b = tid >> 2; b < nb; b += 64) {
        const uint8_t* p = wr + b * 34;
        const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
        const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
        const float wd = load_f16_align2(p);
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const Q8ActBlock& a = x_packed[size_t(t) * nb + b];
            int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
            d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
            v[t] += (wd * a.d) * float(d);
        }
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) smem[t][tid] = v[t];
    __syncthreads();
    if (tid < 32) {
        float* dst = is_right ? up : gate;
        const int y_stride = (top + 1) * ff;
        const int y_offset = top * ff;
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            float s = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s += smem[t][i * 32 + tid];
            s = wave_reduce_sum(s);
            if (!tid) dst[size_t(t) * y_stride + y_offset + row] = s;
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_m2(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_mN<2>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_m3(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_mN<3>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_m4(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_mN<4>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_m8(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_mN<8>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}

// 5) Phase 20-B3: Single-WG fused Router Top-8 Select + MoE Deduplicator (eliminates 40 drains + ids readback).
// Grid: (1, 1, 1), Block: (M * 32, 1, 1), M in {2, 3, 4, 8}, top <= 8.
extern "C" __global__ __launch_bounds__(256) void q4_router_select_dedup(
        const float* __restrict__ scores, int* __restrict__ ids, float* __restrict__ weights,
        uint32_t* __restrict__ groups, int experts, int top, int m) {
    __shared__ int sh_e[64];
    __shared__ int wave_cnt[2];
    const int tid = threadIdx.x;
    const int tok = tid >> 5;
    const int lane = tid & 31;
    if (tok < m) {
        const float* sc = scores + size_t(tok) * (experts + 1);
        int* id_out = ids + size_t(tok) * top;
        float* wt_out = weights + size_t(tok) * (top + 1);
        float p[8], high = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int id = i * 32 + lane;
            p[i] = id < experts ? sc[id] : -INFINITY;
            high = fmaxf(high, p[i]);
        }
        #pragma unroll
        for (int s = 16; s; s >>= 1) high = fmaxf(high, __shfl_xor(high, s, 32));
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = expf(p[i] - high);
            sum += p[i];
        }
        const float inv = 1.f / wave_reduce_sum(sum);
        #pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = (i * 32 + lane < experts) ? p[i] * inv : -2.f;
        float selected = 0.f, own = 0.f;
        int chosen = 0;
        for (int k = 0; k < top; ++k) {
            float best = -1.f;
            int id = experts;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (p[i] > best) { best = p[i]; id = i * 32 + lane; }
            }
            #pragma unroll
            for (int s = 16; s; s >>= 1) {
                float b = __shfl_xor(best, s, 32);
                int other = __shfl_xor(id, s, 32);
                if (b > best || (b == best && other < id)) { best = b; id = other; }
            }
            if (lane == k) { chosen = id; own = best; }
            if ((id & 31) == lane) selected += best;
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (i * 32 + lane == id) p[i] = -2.f;
        }
        const float total = wave_reduce_sum(selected);
        if (lane < top) {
            id_out[lane] = chosen;
            sh_e[tok * top + lane] = chosen;
            wt_out[lane] = own * (total > 0.f ? 1.f / total : 0.f);
        }
        if (lane == top) wt_out[top] = sigmoid_f32(sc[experts]);
    }
    __syncthreads();

    const int slots = m * top;
    bool is_head = false;
    int cnt = 0;
    uint32_t packed = 0;
    if (tid < slots) {
        const int e = sh_e[tid];
        int prev = 0;
        for (int j = 0; j < tid; ++j) {
            if (sh_e[j] == e) ++prev;
        }
        if ((prev & 3) == 0) {
            is_head = true;
            for (int j = tid; j < slots && cnt < 4; ++j) {
                if (sh_e[j] == e) {
                    packed |= uint32_t(j) << (8 * cnt);
                    ++cnt;
                }
            }
        }
    }
    if (slots <= 32) {
        if (tok == 0) {
            const uint64_t mask = __ballot(is_head);
            if (!lane) groups[0] = uint32_t(__popcll(mask));
            if (is_head) {
                const int g = __popcll(mask & ((1ULL << lane) - 1ULL));
                groups[1 + 2 * g] = (uint32_t(sh_e[tid]) & 0xffffu) | (uint32_t(cnt) << 16);
                groups[1 + 2 * g + 1] = packed;
            }
        }
    } else {
        uint64_t mask = 0;
        if (tok < 2) {
            mask = __ballot(is_head);
            if (!lane) wave_cnt[tok] = __popcll(mask);
        }
        __syncthreads();
        if (!tid) groups[0] = uint32_t(wave_cnt[0] + wave_cnt[1]);
        if (tok < 2 && is_head) {
            const int g = (tok ? wave_cnt[0] : 0) + __popcll(mask & ((1ULL << lane) - 1ULL));
            groups[1 + 2 * g] = (uint32_t(sh_e[tid]) & 0xffffu) | (uint32_t(cnt) << 16);
            groups[1 + 2 * g + 1] = packed;
        }
    }
}

// 6) Phase 20-B3: Fused Routed MoE Down + Independent Shared Down (eliminates 40 GPU drains/rd, 0 wasted WGs).
template<int M>
__device__ static __forceinline__ void q4_bw_sd_q8_branch(
        const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, int top, int slots) {
    const int sd_bx = (int(blockIdx.z) - slots) * int(gridDim.x) + int(blockIdx.x);
    const int row = sd_bx * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols >> 5;
    const int x_stride = (top + 1) * nb;
    const int y_stride = (top + 1) * rows;
    const Q8ActBlock* sx = x + size_t(top) * nb;
    float* sy = y + size_t(top) * rows;
    const int j = 2 * (lane & 3);
    const uint8_t* wr = sd_w + size_t(row) * nb * 34;
    const int waves = nb < 64 ? (nb + 7) / 8 : 8;
    float sum[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) sum[t] = 0.f;
    for (int wave = 0; wave < waves; ++wave) {
        float local[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) local[t] = 0.f;
        for (int b = wave * 8 + (lane >> 2); b < nb; b += 64) {
            const uint8_t* p = wr + b * 34;
            const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
            const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
            const float wd = load_f16_align2(p);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = sx[size_t(t) * x_stride + b];
                int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                local[t] += (wd * a.d) * float(d);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] += local[t];
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float v = wave_reduce_sum(sum[t]);
        if (!lane) sy[size_t(t) * y_stride + row] = v;
    }
}

template<int Fmt, int M>
__device__ static __forceinline__ void q4_bw_moe_down_shared_impl(
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) {
    const int grp = int(blockIdx.z);
    if (grp >= slots) {
        q4_bw_sd_q8_branch<M>(sd_w, x, y, cols, rows, top, slots);
        return;
    }
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if constexpr (Fmt == 23) {
        if (cnt == 1) q4_bw_moe_down_iq4xs_c<1>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 2) q4_bw_moe_down_iq4xs_c<2>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 3) q4_bw_moe_down_iq4xs_c<3>(w, x, y, cols, rows, e, w1, stride, top);
        else q4_bw_moe_down_iq4xs_c<4>(w, x, y, cols, rows, e, w1, stride, top);
    } else if constexpr (Fmt == 21) {
        if (cnt == 1) q4_bw_moe_down_iq3s_c<1>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 2) q4_bw_moe_down_iq3s_c<2>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 3) q4_bw_moe_down_iq3s_c<3>(w, x, y, cols, rows, e, w1, stride, top);
        else q4_bw_moe_down_iq3s_c<4>(w, x, y, cols, rows, e, w1, stride, top);
    } else {
        if (cnt == 1) q4_bw_moe_down_q4k_c<1>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 2) q4_bw_moe_down_q4k_c<2>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 3) q4_bw_moe_down_q4k_c<3>(w, x, y, cols, rows, e, w1, stride, top);
        else q4_bw_moe_down_q4k_c<4>(w, x, y, cols, rows, e, w1, stride, top);
    }
}

#define Q4_DEFINE_DOWN_SHARED(TAG, FMT) \
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_shared_##TAG##_m2( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_bw_moe_down_shared_impl<FMT, 2>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); } \
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_shared_##TAG##_m3( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_bw_moe_down_shared_impl<FMT, 3>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); } \
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_shared_##TAG##_m4( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_bw_moe_down_shared_impl<FMT, 4>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); } \
extern "C" __global__ __launch_bounds__(128) void q4_bw_moe_down_shared_##TAG##_m8( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_bw_moe_down_shared_impl<FMT, 8>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); }

Q4_DEFINE_DOWN_SHARED(iq4xs, 23)
Q4_DEFINE_DOWN_SHARED(iq3s, 21)
Q4_DEFINE_DOWN_SHARED(q4k, 12)
#undef Q4_DEFINE_DOWN_SHARED

// 7) Phase 20-B3 + 20-D: Fused q4_merge_add (layer idx) + hc_norm_pack (layer idx+1 attn) with float4 down loads.
// Eliminates 38 kernel launches + 38 state & branch VRAM round-trips per round, 100% 0-ULP exact.
__device__ static __forceinline__ float4 q4_merge_add_f4_exact(
        float4 xv, const float* __restrict__ down, const float* __restrict__ weights,
        float inj, int i, int dim, int top) {
    #pragma clang fp contract(off)
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < top; ++k) {
        const float wk = weights[k];
        const float4 dk = reinterpret_cast<const float4*>(down + size_t(k) * dim)[i];
        v.x = fmaf(wk, dk.x, v.x);
        v.y = fmaf(wk, dk.y, v.y);
        v.z = fmaf(wk, dk.z, v.z);
        v.w = fmaf(wk, dk.w, v.w);
    }
    const float wt = weights[top];
    const float4 dt = reinterpret_cast<const float4*>(down + size_t(top) * dim)[i];
    v.x += wt * dt.x;
    v.y += wt * dt.y;
    v.z += wt * dt.z;
    v.w += wt * dt.w;
    return make_float4(fmaf(v.x, inj, xv.x), fmaf(v.y, inj, xv.y), fmaf(v.z, inj, xv.z), fmaf(v.w, inj, xv.w));
}
extern "C" __global__ void q4_merge_add_norm_pack(
        const float* __restrict__ down, const float* __restrict__ weights,
        float* __restrict__ x, const float* __restrict__ inject,
        const float* __restrict__ w, float* __restrict__ out, Q8ActBlock* __restrict__ packed,
        int dim, int top, float eps) {
    const size_t tok = blockIdx.z;
    down += tok * size_t(top + 1) * dim;
    weights += tok * size_t(top + 1);
    x += tok * size_t(gridDim.x) * dim;
    out += tok * size_t(gridDim.x) * dim;
    packed += tok * size_t(gridDim.x) * (dim >> 5);
    __shared__ float tmp[32];
    extern __shared__ float row[];
    const int i = threadIdx.x, lane = i & 31, base = int(blockIdx.x) * dim;
    const float inj = inject[tok * gridDim.x + blockIdx.x];
    const float4 xv = reinterpret_cast<const float4*>(x + base)[i];
    const float4 v = q4_merge_add_f4_exact(xv, down, weights, inj, i, dim, top);
    reinterpret_cast<float4*>(x + base)[i] = v;
    float s = fmaf(v.x, v.x, v.y * v.y);
    s = fmaf(v.z, v.z, s);
    s = wave_reduce_sum(fmaf(v.w, v.w, s));
    if (!lane) tmp[i / 32] = s;
    __syncthreads();
    const float inv = rsqrtf(wave_reduce_sum(lane < dim / 128 ? tmp[lane] : 0.f) / dim + eps);
    const float4 wv = reinterpret_cast<const float4*>(w + base)[i];
    const float4 ov = {v.x * inv * wv.x, v.y * inv * wv.y, v.z * inv * wv.z, v.w * inv * wv.w};
    reinterpret_cast<float4*>(out + base)[i] = ov;
    reinterpret_cast<float4*>(row)[i] = ov;
    __syncthreads();
    pack_gqa_head(row, packed, int(blockIdx.x), i, dim);
}

// ============================================================================
// Phase 24 Pillar 1: Zero-Restore Lazy Deferred GDN + PLE Commit & mtp_split Elimination.
// 100% 0-bit FP32 exact with q4_gdn_state_step_s0 / qwen_gdn_conv_silu_l2 / mtp_split / graph_ple_conv.
// ============================================================================

__device__ static __forceinline__ int q4_lazy_src_slot(int r, int prev_split) {
    return (prev_split > 0 && r > 0) ? (prev_split + r - 1) : r;
}

// 1A) Fused strided Conv1D + SiLU + L2 + Lazy Conv Commit (blocks 0..63) + BA Q8_0 (blocks 64..95).
// Supports 2-branch 0-bit tree verify via lazy[3] = prev_split | (cur_split << 8).
// Grid: (96, 1, 1) -> exact 1.00 WG/CU on RX 7900 XTX; Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void q4_gdn_conv_silu_l2_ba_lazy(
        const float* __restrict__ qz_in,
        const float* __restrict__ conv_w,
        float* __restrict__ conv_state,
        float* __restrict__ qkv_conv_out,
        float* __restrict__ hist_buf,
        const uint8_t* __restrict__ ba_w,
        const Q8ActBlock* __restrict__ packed,
        const float* __restrict__ a_vec,
        const float* __restrict__ bias_vec,
        float* __restrict__ controls,
        const int* __restrict__ lazy,
        int conv_dim,
        int qz_stride,
        int two_key_dim,
        int h_v,
        int ba_k,
        int M,
        float eps) {
    if (int(blockIdx.x) >= (conv_dim >> 7)) {
        const int bx = int(blockIdx.x) - (conv_dim >> 7);
        const int tid = threadIdx.x;
        const int row = bx * 2 + (tid >> 6);
        const int tok = (tid >> 3) & 7;
        const int lane = tid & 7;
        if (row >= 2 * h_v || tok >= M) return;
        const float v = dot_row_any(8, ba_w, row, packed + size_t(tok) * (ba_k >> 5), ba_k, lane);
        if (!lane) {
            if (row < h_v) controls[size_t(tok) * h_v + row] = sigmoid_f32(v);
            else controls[size_t(M + tok) * h_v + (row - h_v)] = a_vec[row - h_v] * softplus_f32(v + bias_vec[row - h_v]);
        }
        return;
    }

    __shared__ float warp_sq[4];
    __shared__ float values[128];
    const int ch = int(blockIdx.x) * 128 + threadIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int prev_keep = lazy[0];
    const int cur_parity = lazy[2];
    const int prev_parity = cur_parity ^ 1;
    const int prev_split = lazy[3] & 0xFF;
    const int cur_split = (lazy[3] >> 8) & 0xFF;
    const float* prev_qkv = hist_buf + size_t(prev_parity) * 8 * conv_dim;
    float* cur_qkv = hist_buf + size_t(cur_parity) * 8 * conv_dim;

    const float4 w4 = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float s0 = conv_state[ch * 3 + 0];
    float s1 = conv_state[ch * 3 + 1];
    float s2 = conv_state[ch * 3 + 2];

    if (prev_keep > 0) {
        for (int t = 0; t < prev_keep; ++t) {
            const int src_t = q4_lazy_src_slot(t, prev_split);
            s0 = s1;
            s1 = s2;
            s2 = prev_qkv[size_t(src_t) * conv_dim + ch];
        }
        conv_state[ch * 3 + 0] = s0;
        conv_state[ch * 3 + 1] = s1;
        conv_state[ch * 3 + 2] = s2;
    }

    const bool is_qk = (ch < two_key_dim);
    float s0_a = 0.0f, s1_a = 0.0f, s2_a = 0.0f;
    for (int t = 0; t < M; ++t) {
        if (cur_split > 0 && t == cur_split) {
            s0 = s0_a;
            s1 = s1_a;
            s2 = s2_a;
        }
        const float x_new = qz_in[size_t(t) * qz_stride + ch];
        cur_qkv[size_t(t) * conv_dim + ch] = x_new;
#ifdef QWEN_GDN_ORDER
        float y = fmaf(w4.w, x_new, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0)));
#else
        float y = w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * x_new;
#endif
        s0 = s1;
        s1 = s2;
        s2 = x_new;
        if (t == 0) {
            s0_a = s0;
            s1_a = s1;
            s2_a = s2;
        }
        y = silu_f32(y);

        if (is_qk) {
#ifdef QWEN_GDN_ORDER
            values[threadIdx.x] = y;
            __syncthreads();
            float sq = 0.f;
            if (!warp) {
                const float* p = values + lane * 4;
                sq = fmaf(p[0], p[0], p[1] * p[1]);
                sq = fmaf(p[2], p[2], sq);
                sq = fmaf(p[3], p[3], sq);
                sq = wave_reduce_sum(sq);
            }
#else
            float sq = wave_reduce_sum(y * y);
#endif
            if (lane == 0) warp_sq[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? warp_sq[lane] : 0.0f;
                tot = wave_reduce_sum(tot);
#ifdef QWEN_GDN_ORDER
                if (!lane) warp_sq[0] = rsqrtf((tot + eps) / float(blockDim.x));
#else
                if (lane == 0) warp_sq[0] = rsqrtf(tot + eps);
#endif
            }
            __syncthreads();
            y *= warp_sq[0];
#ifdef QWEN_GDN_ORDER
            y *= rsqrtf(float(blockDim.x));
#endif
            __syncthreads();
        }
        qkv_conv_out[size_t(t) * conv_dim + ch] = y;
    }
}

// 1B) Lazy Deferred GDN State Step with coalesced float4 LDS load/store (0-bit FP32 exact).
// Cuts DeltaNet HBM traffic 264 -> 120 MB/rd (-55%) and eliminates q4_gdn_restore_all in decode.
extern "C" __global__ __launch_bounds__(128) void q4_gdn_state_step_lazy(
        const float* __restrict__ qkv_conv,
        const float* __restrict__ g_in,
        const float* __restrict__ beta_in,
        float* __restrict__ ssm_state,
        float* __restrict__ raw_out,
        float* __restrict__ recs_buf,
        const int* __restrict__ lazy,
        int conv_dim,
        int h_k,
        int h_v,
        int M) {
    __shared__ float s_col[16][132];
    const int h_idx = int(blockIdx.x);
    const int col_grp = int(blockIdx.y);
    const int tid = threadIdx.x;
    const int col_local = tid >> 3;
    const int lane_in_col = tid & 7;
    const int col = col_grp * 16 + col_local;

    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const int rec_stride = key_dim + h_v + h_v * 128;
    const float scale = 0.08838834764831845f;

    const int prev_keep = lazy[0];
    const int cur_parity = lazy[2];
    const int prev_parity = cur_parity ^ 1;
    const int prev_split = lazy[3] & 0xFF;
    const int cur_split = (lazy[3] >> 8) & 0xFF;
    const size_t parity_stride = size_t(8) * rec_stride;
    const float* prev_recs = recs_buf + size_t(prev_parity) * parity_stride;
    float* cur_recs = recs_buf + size_t(cur_parity) * parity_stride;

    float* grp_state = ssm_state + (size_t(h_idx) * 128 + col_grp * 16) * 128;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = p * 128 + tid;
        const int c = idx >> 5;
        const int f4 = idx & 31;
        *reinterpret_cast<float4*>(&s_col[c][f4 * 4]) =
            reinterpret_cast<const float4*>(grp_state + size_t(c) * 128)[f4];
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = s_col[col_local][r * 8 + lane_in_col];

    if (prev_keep > 0) {
        for (int t = 0; t < prev_keep; ++t) {
            const int src_t = q4_lazy_src_slot(t, prev_split);
            const float* rec = prev_recs + size_t(src_t) * rec_stride;
            const float g_val = rec[key_dim + h_idx];
            const float delta_col = rec[key_dim + h_v + h_idx * 128 + col];
            const float* k_rec = rec + iq1 * 128;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                s_reg[r] = fmaf(g_val, s_reg[r], k_rec[r * 8 + lane_in_col] * delta_col);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 16; ++r) s_col[col_local][r * 8 + lane_in_col] = s_reg[r];
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = p * 128 + tid;
            const int c = idx >> 5;
            const int f4 = idx & 31;
            reinterpret_cast<float4*>(grp_state + size_t(c) * 128)[f4] =
                *reinterpret_cast<const float4*>(&s_col[c][f4 * 4]);
        }
        __syncthreads();
    }

    for (int t = 0; t < M; ++t) {
        if (cur_split > 0 && t == cur_split) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) s_reg[r] = s_col[col_local][r * 8 + lane_in_col];
        }
        const float* row_qkv = qkv_conv + size_t(t) * conv_dim;
        const float* q_t = row_qkv + iq1 * 128;
        const float* k_t = row_qkv + key_dim + iq1 * 128;
        const float* v_t = row_qkv + 2 * key_dim + h_idx * 128;

        const float g_val = expf(g_in[size_t(t) * h_v + h_idx]);
        const float beta_val = beta_in[size_t(t) * h_v + h_idx];
        const float v_col = v_t[col];

        float kv_part = 0.0f;
        float k_reg[16], q_reg[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = r * 8 + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
            kv_part = fmaf(s_reg[r], k_reg[r], kv_part);
        }
        const float kv_col = sub8_reduce_sum(kv_part);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        float* rec = cur_recs + size_t(t) * rec_stride;
        if (h_idx < h_k && col_grp == 0) {
            rec[h_idx * 128 + tid] = row_qkv[key_dim + h_idx * 128 + tid];
        }
        if (col == 0 && lane_in_col == 0) {
            rec[key_dim + h_idx] = g_val;
        }
        if (lane_in_col == 0) {
            rec[key_dim + h_v + h_idx * 128 + col] = delta_col;
        }

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(g_val, s_reg[r], k_reg[r] * delta_col);
            out_part = fmaf(s_reg[r], q_reg[r], out_part);
        }
        const float out_col = sub8_reduce_sum(out_part) * scale;
        if (lane_in_col == 0) {
            raw_out[(size_t(t) * h_v + h_idx) * 128 + col] = out_col;
        }
        if (cur_split > 0 && t == 0) {
            // Stash post-anchor S^(1) in idle LDS s_col (per-thread exclusive slots; 0 extra VGPRs).
            #pragma unroll
            for (int r = 0; r < 16; ++r) s_col[col_local][r * 8 + lane_in_col] = s_reg[r];
        }
    }
}

// 1C) Strided GDN Norm + Sigmoid(z) + Q8 pack reading z directly from qz[tok * qz_stride + z_off].
extern "C" __global__ __launch_bounds__(128) void q4_gdn_norm_gate_pack_strided(
        const float* __restrict__ raw_in,
        const float* __restrict__ qz_in,
        const float* __restrict__ ssm_norm,
        Q8ActBlock* __restrict__ q8_out,
        int h_v,
        int qz_stride,
        int z_off,
        float eps) {
    __shared__ float warp_sq[4];
    __shared__ float normed[128];
    const int h = int(blockIdx.x);
    const int token = int(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = (size_t(token) * h_v + h) * 128;
    const float v = raw_in[base + tid];
    normed[tid] = v;
    __syncthreads();
    float sq = 0.f;
    if (!warp) {
        const float* p = normed + 4 * lane;
        sq = fmaf(p[0], p[0], p[1] * p[1]);
        sq = fmaf(p[2], p[2], sq);
        sq = wave_reduce_sum(fmaf(p[3], p[3], sq));
    }
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? warp_sq[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0) warp_sq[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    const float z_val = qz_in[size_t(token) * qz_stride + z_off + h * 128 + tid];
    const float gated = (v * warp_sq[0]) * ssm_norm[tid] * sigmoid_f32(z_val);
    normed[tid] = gated;
    __syncthreads();

    if (tid < 32) {
        const int b_local = tid >> 3;
        const int sub_lane = tid & 7;
        const int off = b_local * 32 + sub_lane * 4;
        const float v0 = normed[off + 0];
        const float v1 = normed[off + 1];
        const float v2 = normed[off + 2];
        const float v3 = normed[off + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int s4 = 0;
        const int32_t packed = pack_s8x4(v0, v1, v2, v3, d, inv_d, s4);
        s4 += __shfl_xor(s4, 4, 32);
        s4 += __shfl_xor(s4, 2, 32);
        s4 += __shfl_xor(s4, 1, 32);
        Q8ActBlock& dst = q8_out[(size_t(token) * h_v + h) * 4 + b_local];
        dst.qs[sub_lane] = packed;
        if (sub_lane == 0) set_q8_meta(dst, d, s4);
    }
}

// 1D) Single-launch Lazy Commit Flush for all 30 DeltaNet layers (conv_state + ssm_state).
extern "C" __global__ __launch_bounds__(128) void q4_gdn_flush_all(
        const Q4GdnRestoreDesc* __restrict__ descs,
        int conv_dim,
        int h_k,
        int h_v,
        int prev_keep,
        int prev_parity) {
    const int h_idx = int(blockIdx.x);
    const int col_grp = int(blockIdx.y);
    const int layer = int(blockIdx.z);
    const int tid = threadIdx.x;
    const Q4GdnRestoreDesc desc = descs[layer];

    const int layer_tid = (h_idx * 8 + col_grp) * 128 + tid;
    const int layer_nth = h_v * 8 * 128;
    const int parity = prev_parity & 1;
    const int prev_split = (prev_parity >> 8) & 0xFF;
    const float* prev_qkv = desc.hist_src + size_t(parity) * 8 * conv_dim;
    for (int ch = layer_tid; ch < conv_dim; ch += layer_nth) {
        float s0 = desc.hist_dst[ch * 3 + 0];
        float s1 = desc.hist_dst[ch * 3 + 1];
        float s2 = desc.hist_dst[ch * 3 + 2];
        for (int t = 0; t < prev_keep; ++t) {
            const int src_t = q4_lazy_src_slot(t, prev_split);
            s0 = s1;
            s1 = s2;
            s2 = prev_qkv[size_t(src_t) * conv_dim + ch];
        }
        desc.hist_dst[ch * 3 + 0] = s0;
        desc.hist_dst[ch * 3 + 1] = s1;
        desc.hist_dst[ch * 3 + 2] = s2;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const int rec_stride = key_dim + h_v + h_v * 128;
    const float* recs = desc.state_s0 + size_t(parity) * 8 * rec_stride;
    #pragma unroll
    for (int c_pass = 0; c_pass < 4; ++c_pass) {
        const int col = col_grp * 16 + c_pass * 4 + warp;
        const size_t f4_off = (size_t(h_idx) * 128 + col) * 32 + lane;
        float4 sv = reinterpret_cast<const float4*>(desc.state_dst)[f4_off];
        for (int t = 0; t < prev_keep; ++t) {
            const int src_t = q4_lazy_src_slot(t, prev_split);
            const float* rec = recs + size_t(src_t) * rec_stride;
            const float g_val = rec[key_dim + h_idx];
            const float delta_col = rec[key_dim + h_v + h_idx * 128 + col];
            const float4 kv = reinterpret_cast<const float4*>(rec + iq1 * 128)[lane];
            sv.x = fmaf(g_val, sv.x, kv.x * delta_col);
            sv.y = fmaf(g_val, sv.y, kv.y * delta_col);
            sv.z = fmaf(g_val, sv.z, kv.z * delta_col);
            sv.w = fmaf(g_val, sv.w, kv.w * delta_col);
        }
        reinterpret_cast<float4*>(desc.state_dst)[f4_off] = sv;
    }
}

// 1E) Lazy Deferred PLE Conv1D + Flush (supports 2-branch 0-bit tree via lazy[3]).
extern "C" __global__ __launch_bounds__(256) void graph_ple_conv_lazy(
        float* __restrict__ state,
        const float* __restrict__ x,
        const float* __restrict__ gated,
        const __half* __restrict__ w,
        float* __restrict__ history,
        float* __restrict__ ple_prev,
        const int* __restrict__ position,
        const int* __restrict__ lazy,
        int width,
        int kernel,
        int dil,
        int m) {
    #pragma clang fp contract(off)
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int hist = dil * (kernel - 1);
    const int prev_keep = lazy[0];
    const int prev_pos = lazy[1];
    const int cur_parity = lazy[2];
    const int prev_parity = cur_parity ^ 1;
    const int prev_split = lazy[3] & 0xFF;
    const int cur_split = (lazy[3] >> 8) & 0xFF;
    if (prev_keep > 0) {
        const float* px = ple_prev + size_t(prev_parity) * 8 * width;
        for (int r = 0; r < prev_keep; ++r) {
            const int src_r = q4_lazy_src_slot(r, prev_split);
            history[((prev_pos + r) % hist) * width + i] = px[size_t(src_r) * width + i];
        }
    }
    const int base_pos = *position;
    float* cx = ple_prev + size_t(cur_parity) * 8 * width;
    for (int row = 0; row < m; ++row) {
        const bool in_b = (cur_split > 0 && row >= cur_split);
        const int lrow = in_b ? (1 + row - cur_split) : row;
        const int pos = base_pos + lrow;
        const int at = row * width + i;
        float sum = 0.f;
        for (int j = 0; j < kernel; ++j) {
            const int t = pos - dil * (kernel - 1 - j);
            float a;
            if (t < 0) a = 0.f;
            else if (t >= base_pos) {
                const int rel = t - base_pos;
                const int src_row = (in_b && rel > 0) ? (cur_split + rel - 1) : rel;
                a = x[size_t(src_row) * width + i];
            } else {
                a = history[(t % hist) * width + i];
            }
            sum += a * __half2float(w[i * kernel + j]);
        }
        cx[size_t(row) * width + i] = x[at];
        state[at] += gated[at] + silu_f32(sum);
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_ple_flush(
        float* __restrict__ history,
        const float* __restrict__ ple_prev,
        int width,
        int hist,
        int prev_pos,
        int prev_keep,
        int prev_parity) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const int parity = prev_parity & 1;
    const int prev_split = (prev_parity >> 8) & 0xFF;
    const float* px = ple_prev + size_t(parity) * 8 * width;
    for (int r = 0; r < prev_keep; ++r) {
        const int src_r = q4_lazy_src_slot(r, prev_split);
        history[((prev_pos + r) % hist) * width + i] = px[size_t(src_r) * width + i];
    }
}

// ============================================================================
// Phase 26-B + 26-D: 0-bit FP32 Exact 2-Branch Tree QSA Attention Kernels
// Branch A occupies slots [0 .. split-1] at logical positions [pos .. pos+split-1].
// Branch B occupies slots [split .. m-1] at logical positions [pos+1 .. pos+m-split],
// attending strictly to logical sequence [0..pos, pos+split..pos+row] in M1 reduction order.
// When split == 0 (including *_split_lazy reading cur_split from lazy[3]>>8), every kernel
// executes the exact 0-bit identical linear M1 reduction order.
// ============================================================================

__device__ static __forceinline__ void q4_gqa_qknorm_rope_kv_split_impl(
        const float* __restrict__ qg_in,
        const float* __restrict__ k_in,
        const float* __restrict__ v_in,
        const float* __restrict__ q_norm_w,
        const float* __restrict__ k_norm_w,
        const int* __restrict__ d_pos,
        float* __restrict__ q_out,
        float* __restrict__ gate_out,
        __half* __restrict__ k_cache,
        __half* __restrict__ v_cache,
        int n_head,
        int n_head_kv,
        int rope_dim,
        float freq_base,
        float eps,
        int split) {
    __shared__ float warp_sq[8];
    __shared__ float vec[256];

    const int idx = blockIdx.x;
    const int token = blockIdx.y;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const int base_pos = d_pos[0];
    const int kv_pos = base_pos + token;
    const int lrow = (split > 0 && token >= split) ? (1 + token - split) : token;
    const int rope_pos = base_pos + lrow;

    const bool is_q = (idx < n_head);
    float raw_val;
    if (is_q) {
        const float* qg_head = qg_in + (size_t(token) * n_head + idx) * 512;
        raw_val = qg_head[d];
        gate_out[(size_t(token) * n_head + idx) * 256 + d] = qg_head[256 + d];
    } else {
        const int kv_h = idx - n_head;
        raw_val = k_in[(size_t(token) * n_head_kv + kv_h) * 256 + d];
        const float vv = v_in[(size_t(token) * n_head_kv + kv_h) * 256 + d];
        v_cache[(size_t(kv_pos) * n_head_kv + kv_h) * 256 + d] = __float2half(vv);
    }

    vec[d] = raw_val;
    __syncthreads();
    float sq = 0.0f;
    if (d < 64) {
        const float* p = vec + 4 * d;
        sq = fmaf(p[0], p[0], p[1] * p[1]);
        sq = fmaf(p[2], p[2], sq);
        sq = fmaf(p[3], p[3], sq);
    }
    sq = wave_reduce_sum(sq);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? warp_sq[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0) warp_sq[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();

    const float nw = is_q ? q_norm_w[d] : k_norm_w[d];
    vec[d] = (raw_val * warp_sq[0]) * nw;
    __syncthreads();

    const int half_rope = rope_dim >> 1;
    if (!is_q && d < rope_dim) {
        if (d < half_rope) {
            const float angle = float(rope_pos) * powf(freq_base, float(d));
            const float c = cosf(angle), s = sinf(angle);
            const float x = vec[d], y = vec[d + half_rope];
            __half* dst = k_cache + (size_t(kv_pos) * n_head_kv + idx - n_head) * 256;
            dst[d] = static_cast<__half>(x * c - y * s);
            volatile float high = x * s + y * c;
            dst[d + half_rope] = __float2half(high);
        }
        return;
    }

    float out_val = vec[d];
    if (d < half_rope) {
        const float theta = float(rope_pos) * powf(freq_base, float(d));
        const float c = cosf(theta), s = sinf(theta);
        out_val = vec[d] * c - vec[d + half_rope] * s;
    } else if (d < rope_dim) {
        const int k = d - half_rope;
        const float theta = float(rope_pos) * powf(freq_base, float(k));
        const float c = cosf(theta), s = sinf(theta);
        out_val = vec[k] * s + vec[d] * c;
    }

    if (is_q) {
        q_out[(size_t(token) * n_head + idx) * 256 + d] = out_val;
    } else {
        const int kv_h = idx - n_head;
        k_cache[(size_t(kv_pos) * n_head_kv + kv_h) * 256 + d] = __float2half(out_val);
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_gqa_qknorm_rope_kv_split(
        const float* __restrict__ qg_in, const float* __restrict__ k_in, const float* __restrict__ v_in,
        const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
        const int* __restrict__ d_pos, float* __restrict__ q_out, float* __restrict__ gate_out,
        __half* __restrict__ k_cache, __half* __restrict__ v_cache,
        int n_head, int n_head_kv, int rope_dim, float freq_base, float eps, int split) {
    q4_gqa_qknorm_rope_kv_split_impl(qg_in, k_in, v_in, q_norm_w, k_norm_w, d_pos,
        q_out, gate_out, k_cache, v_cache, n_head, n_head_kv, rope_dim, freq_base, eps, split);
}

extern "C" __global__ __launch_bounds__(256) void q4_gqa_qknorm_rope_kv_split_lazy(
        const float* __restrict__ qg_in, const float* __restrict__ k_in, const float* __restrict__ v_in,
        const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
        const int* __restrict__ d_pos, float* __restrict__ q_out, float* __restrict__ gate_out,
        __half* __restrict__ k_cache, __half* __restrict__ v_cache,
        int n_head, int n_head_kv, int rope_dim, float freq_base, float eps, const int* __restrict__ lazy) {
    q4_gqa_qknorm_rope_kv_split_impl(qg_in, k_in, v_in, q_norm_w, k_norm_w, d_pos,
        q_out, gate_out, k_cache, v_cache, n_head, n_head_kv, rope_dim, freq_base, eps, (lazy[3] >> 8) & 0xFF);
}

__device__ static __forceinline__ void q4_gqa_scores_split_impl(
        const float* __restrict__ q, const __half* __restrict__ k, const int* __restrict__ pos,
        float* __restrict__ scores, int kv_heads, int dim, int capacity, float scale, int split) {
    __shared__ float partial[32];
    const int tok = blockIdx.z;
    const bool in_b = (split > 0 && tok >= split);
    const int lrow = in_b ? (1 + tok - split) : tok;
    const int base_pos = *pos;
    const int n = base_pos + lrow + 1;
    const int h = tok * gridDim.y + blockIdx.y;
    const int kvh = blockIdx.y / (gridDim.y / kv_heads);
    const int d = threadIdx.x, lane = d & 31, j = 2 * d;
    const float a = q[h * dim + j], b = q[h * dim + j + 1];
    for (int t = blockIdx.x; t < n; t += gridDim.x) {
        const int kv_t = (in_b && t > base_pos) ? (t + split - 1) : t;
        const int off = (kv_t * kv_heads + kvh) * dim + j;
        float v = fmaf(b, __half2float(k[off + 1]), a * __half2float(k[off]));
        v = wave_reduce_sum(v);
        if (!lane) partial[d / 32] = v;
        __syncthreads();
        if (d < 32) {
            const float total = wave_reduce_sum(lane < blockDim.x / 32 ? partial[lane] : 0.0f);
            if (!lane) scores[h * capacity + t] = total * scale;
        }
        __syncthreads();
    }
}

extern "C" __global__ void q4_gqa_scores_split(
        const float* __restrict__ q, const __half* __restrict__ k, const int* __restrict__ pos,
        float* __restrict__ scores, int kv_heads, int dim, int capacity, float scale, int split) {
    q4_gqa_scores_split_impl(q, k, pos, scores, kv_heads, dim, capacity, scale, split);
}

extern "C" __global__ void q4_gqa_scores_split_lazy(
        const float* __restrict__ q, const __half* __restrict__ k, const int* __restrict__ pos,
        float* __restrict__ scores, int kv_heads, int dim, int capacity, float scale, const int* __restrict__ lazy) {
    q4_gqa_scores_split_impl(q, k, pos, scores, kv_heads, dim, capacity, scale, (lazy[3] >> 8) & 0xFF);
}

__device__ static __forceinline__ void q4_gqa_probs_split_impl(
        float* __restrict__ buf, const int* __restrict__ pos, int capacity, int split) {
    __shared__ float shared[32];
    const int tok = blockIdx.z;
    const bool in_b = (split > 0 && tok >= split);
    const int lrow = in_b ? (1 + tok - split) : tok;
    const int dim = blockDim.x, d = threadIdx.x, lane = d & 31;
    const int n = *pos + lrow + 1;
    float* scores = buf + (tok * gridDim.x + blockIdx.x) * capacity;
    tree_softmax(scores, shared, n, dim, d, lane);
}

extern "C" __global__ void q4_gqa_probs_split(
        float* __restrict__ buf, const int* __restrict__ pos, int capacity, int split) {
    q4_gqa_probs_split_impl(buf, pos, capacity, split);
}

extern "C" __global__ void q4_gqa_probs_split_lazy(
        float* __restrict__ buf, const int* __restrict__ pos, int capacity, const int* __restrict__ lazy) {
    q4_gqa_probs_split_impl(buf, pos, capacity, (lazy[3] >> 8) & 0xFF);
}

__device__ static __forceinline__ void q4_gqa_values_split_impl(
        const float* __restrict__ probs, const float* __restrict__ gate, const __half* __restrict__ v,
        const int* __restrict__ pos, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim, int capacity, int split) {
    __shared__ float row[32];
    const int tok = blockIdx.z;
    const bool in_b = (split > 0 && tok >= split);
    const int lrow = in_b ? (1 + tok - split) : tok;
    const int base_pos = *pos;
    const int n = base_pos + lrow + 1;
    const int h = tok * gridDim.y + blockIdx.y;
    const int kvh = blockIdx.y / (gridDim.y / kv_heads);
    const int d = threadIdx.x, lane = d & 31, j = 4 * (d / 32);
    const int first = 32 * blockIdx.x + j, stride = kv_heads * dim;
    const float* p = probs + h * capacity;
    const int padded = ((n + 255) / 256) * 256;
    const int passes = (padded + 511) / 512;
    const int waves = (padded + 64 * passes - 1) / (64 * passes);
    float partial[4] = {};
    for (int w = 0; w < waves; ++w) {
        __half2 acc[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = __float2half2_rn(0.f);
        for (int t = 2 * (32 * w + lane); t < n; t += waves * 64) {
            const int kv0 = (in_b && t > base_pos) ? (t + split - 1) : t;
            const int kv1 = (in_b && (t + 1) > base_pos) ? (t + 1 + split - 1) : (t + 1);
            const int off0 = kv0 * stride + kvh * dim + first;
            const int off1 = kv1 * stride + kvh * dim + first;
            const __half2 prob = __floats2half2_rn(p[t], t + 1 < n ? p[t + 1] : 0.f);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const __half2 pair = __halves2half2(v[off0 + r], t + 1 < n ? v[off1 + r] : __float2half(0.f));
                acc[r] = __hfma2(pair, prob, acc[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float sum = wave_reduce_sum(__low2float(acc[r]) + __high2float(acc[r]));
            if (lane == w) partial[r] = sum;
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float sum = wave_reduce_sum(partial[r]);
        if (!lane) row[j + r] = sum * sigmoid_f32(gate[h * dim + first + r]);
    }
    __syncthreads();
    pack_gqa_head(row, output, h * gridDim.x + blockIdx.x, d, 32);
}

extern "C" __global__ void q4_gqa_values_split(
        const float* __restrict__ probs, const float* __restrict__ gate, const __half* __restrict__ v,
        const int* __restrict__ pos, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim, int capacity, int split) {
    q4_gqa_values_split_impl(probs, gate, v, pos, output, kv_heads, dim, capacity, split);
}

extern "C" __global__ void q4_gqa_values_split_lazy(
        const float* __restrict__ probs, const float* __restrict__ gate, const __half* __restrict__ v,
        const int* __restrict__ pos, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim, int capacity, const int* __restrict__ lazy) {
    q4_gqa_values_split_impl(probs, gate, v, pos, output, kv_heads, dim, capacity, (lazy[3] >> 8) & 0xFF);
}

// Compact-sparse (< FIRST_SPARSE) 0-bit exact tree QSA kernels (ctx > 4096).
__device__ static __forceinline__ void q4_qsa_scores_compact_split_impl(
        const float* __restrict__ q, const __half* __restrict__ k,
        const int* __restrict__ pos, float* __restrict__ scores,
        int kv_heads, int dim, float scale, int split) {
    const int tok = blockIdx.z;
    const bool in_b = (split > 0 && tok >= split);
    const int lrow = in_b ? (1 + tok - split) : tok;
    const int base_pos = pos[0];
    const int n = base_pos + lrow + 1;
    const int h0 = blockIdx.y * 4;
    const int heads = gridDim.y * 4;
    const int first = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (first >= n) return;
    const int lane = threadIdx.x & 31;
    const int kv = h0 / (heads / kv_heads);
    const int gh0 = tok * heads + h0;
    const float2* q2 = reinterpret_cast<const float2*>(q);
    float2 query[4][4];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            query[hh][i] = q2[size_t(gh0 + hh) * 128 + i * 32 + lane];
    for (int idx = first; idx < n; idx += gridDim.x * 4) {
        const int kp = (in_b && idx > base_pos) ? (idx + split - 1) : idx;
        const __half2* kp_ptr = reinterpret_cast<const __half2*>(k) + (size_t(kp) * kv_heads + kv) * 128;
        float2 kv2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) kv2[i] = __half22float2(kp_ptr[i * 32 + lane]);
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = fmaf(query[hh][i].y, kv2[i].y, query[hh][i].x * kv2[i].x);
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1)
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += __shfl_xor(v[i], delta, 32);
            if (!lane) scores[size_t(gh0 + hh) * 2056 + idx] = ((v[0] + v[2]) + (v[1] + v[3])) * scale;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_qsa_scores_compact_split(
        const float* __restrict__ q, const __half* __restrict__ k,
        const int* __restrict__ pos, float* __restrict__ scores,
        int kv_heads, int dim, float scale, int split) {
    q4_qsa_scores_compact_split_impl(q, k, pos, scores, kv_heads, dim, scale, split);
}

extern "C" __global__ __launch_bounds__(128) void q4_qsa_scores_compact_split_lazy(
        const float* __restrict__ q, const __half* __restrict__ k,
        const int* __restrict__ pos, float* __restrict__ scores,
        int kv_heads, int dim, float scale, const int* __restrict__ lazy) {
    q4_qsa_scores_compact_split_impl(q, k, pos, scores, kv_heads, dim, scale, (lazy[3] >> 8) & 0xFF);
}

__device__ static __forceinline__ void q4_qsa_probs_compact_split_impl(
        float* __restrict__ buf, const int* __restrict__ pos, int split) {
    __shared__ float shared[32];
    const int tok = blockIdx.z;
    const bool in_b = (split > 0 && tok >= split);
    const int lrow = in_b ? (1 + tok - split) : tok;
    const int h = blockIdx.x;
    const int heads = gridDim.x;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int n = pos[0] + lrow + 1;
    float* scores = buf + size_t(tok * heads + h) * 2056;
    float peak = -INFINITY;
    for (int i = d; i < n; i += 256) peak = fmaxf(peak, scores[i]);
    for (int mask = 16; mask; mask >>= 1) peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    if (!lane) shared[d >> 5] = peak;
    __syncthreads();
    peak = lane < 8 ? shared[lane] : -INFINITY;
    for (int mask = 16; mask; mask >>= 1) peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    __syncthreads();

    float sum = 0.f;
    for (int i = d; i < n; i += 256) {
        const float e = expf(scores[i] - peak);
        scores[i] = e;
        sum += e;
    }
    sum = wave_reduce_sum(sum);
    if (!lane) shared[d >> 5] = sum;
    __syncthreads();
    const float inv = 1.f / wave_reduce_sum(lane < 8 ? shared[lane] : 0.f);
    for (int i = d; i < n; i += 256) scores[i] *= inv;
}

extern "C" __global__ __launch_bounds__(256) void q4_qsa_probs_compact_split(
        float* __restrict__ buf, const int* __restrict__ pos, int split) {
    q4_qsa_probs_compact_split_impl(buf, pos, split);
}

extern "C" __global__ __launch_bounds__(256) void q4_qsa_probs_compact_split_lazy(
        float* __restrict__ buf, const int* __restrict__ pos, const int* __restrict__ lazy) {
    q4_qsa_probs_compact_split_impl(buf, pos, (lazy[3] >> 8) & 0xFF);
}

__device__ static __forceinline__ void q4_qsa_values_compact_split_impl(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        Q8ActBlock* __restrict__ output, int kv_heads, int dim, int split) {
    __shared__ float row[32];
    const int tok = blockIdx.z;
    const bool in_b = (split > 0 && tok >= split);
    const int lrow = in_b ? (1 + tok - split) : tok;
    const int base_pos = pos[0];
    const int n = base_pos + lrow + 1;
    const int h0 = blockIdx.y * 4;
    const int heads = gridDim.y * 4;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int j = 4 * (d >> 5);
    const int first = blockIdx.x * 32 + j;
    const int kv = h0 / (heads / kv_heads);
    const int gh0 = tok * heads + h0;
    const float* p0 = probs + size_t(gh0) * 2056;
    float acc[4][4];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[hh][r] = 0.f;
    for (int idx = lane; idx < n; idx += 32) {
        const int kp = (in_b && idx > base_pos) ? (idx + split - 1) : idx;
        const __half2* vp2 = reinterpret_cast<const __half2*>(v + (size_t(kp) * kv_heads + kv) * dim + first);
        const float2 v01 = __half22float2(vp2[0]);
        const float2 v23 = __half22float2(vp2[1]);
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float prob = p0[size_t(hh) * 2056 + idx];
            acc[hh][0] = fmaf(prob, v01.x, acc[hh][0]);
            acc[hh][1] = fmaf(prob, v01.y, acc[hh][1]);
            acc[hh][2] = fmaf(prob, v23.x, acc[hh][2]);
            acc[hh][3] = fmaf(prob, v23.y, acc[hh][3]);
        }
    }
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s = wave_reduce_sum(acc[hh][r]);
            if (!lane) row[j + r] = s * sigmoid_f32(gate[size_t(gh0 + hh) * dim + first + r]);
        }
        __syncthreads();
        pack_gqa_head(row, output, size_t(gh0 + hh) * gridDim.x + blockIdx.x, d, 32);
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_qsa_values_compact_split(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        Q8ActBlock* __restrict__ output, int kv_heads, int dim, int split) {
    q4_qsa_values_compact_split_impl(probs, gate, v, pos, output, kv_heads, dim, split);
}

extern "C" __global__ __launch_bounds__(256) void q4_qsa_values_compact_split_lazy(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        Q8ActBlock* __restrict__ output, int kv_heads, int dim, const int* __restrict__ lazy) {
    q4_qsa_values_compact_split_impl(probs, gate, v, pos, output, kv_heads, dim, (lazy[3] >> 8) & 0xFF);
}

// Phase 26-D: Single-kernel bitwise feature tap copy replacing m x hipMemcpyAsync(D2D) nodes.
// Grid: (d4.div_ceil(256), count, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void q4_tap_copy(
        const uint4* __restrict__ mixed,
        uint4* __restrict__ features,
        int d4,
        int n_taps,
        int slot,
        int skip_rows) {
    const int i = int(blockIdx.x) * 256 + threadIdx.x;
    if (i >= d4) return;
    const int r = int(blockIdx.y);
    features[(size_t(r) * n_taps + slot) * d4 + i] = mixed[size_t(skip_rows + r) * d4 + i];
}

// Phase 26-D: Zero-SDMA warp-parallel stage loader (20 u32 words: pos[8], tok[8], lazy[4])
// from zero-copy mapped host mailbox into device verify stage buffer.
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32) void q4_p26d_load_stage(
        const unsigned int* __restrict__ host_stage,
        int* __restrict__ dev_stage) {
    const int tid = threadIdx.x;
    if (tid < 20) {
        dev_stage[tid] = int(__hip_atomic_load(host_stage + tid, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM));
    }
}

// Phase 26-D: Warp-parallel publish of verify argmax IDs directly to mapped host mailbox + system-release seq.
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32) void q4_p26d_publish_ids(
        const unsigned int* __restrict__ src_ids,
        int m,
        const unsigned int* __restrict__ ctrl_seq,
        unsigned int* __restrict__ mailbox_ver) {
    const int tid = threadIdx.x;
    if (tid < m && tid < 8) {
        mailbox_ver[2 + tid] = src_ids[tid];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        const unsigned int seq = __hip_atomic_load(ctrl_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(mailbox_ver + 0, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// ============================================================================
// Phase 30-A2: 0-Bit Exact Fused MoE Gate+Up+SiLU+Q8_1 Pack (eliminates 40
// q4_product_pack launches & 23.6 MB/rd gate/up global traffic, 0 B extra VRAM).
// ============================================================================
template<int M>
__device__ static __forceinline__ void q4_bw_router_shared_gu_pack_mN(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, Q8ActBlock* __restrict__ moe_packed_out,
        int dim, int experts, int ff, int top) {
    __shared__ float smem[M][256];
    __shared__ float sh_act[M][32];
    const int bx = int(blockIdx.x);
    const int tid = threadIdx.x;
    if (bx <= experts) {
        const float* w = (bx == experts) ? shared_w : (router + size_t(bx) * dim);
        float v[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) v[m] = 0.f;
        #pragma unroll 4
        for (int j = tid * 2; j < dim; j += 512) {
            const float w0 = w[j], w1 = w[j + 1];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xm = x_mixed + size_t(m) * dim;
                v[m] = fmaf(xm[j], w0, v[m]);
                v[m] = fmaf(xm[j + 1], w1, v[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = wave_reduce_sum(v[m]);
            if (!(tid & 31)) smem[m][tid >> 5] = s;
        }
        __syncthreads();
        if (!tid) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                scores[size_t(m) * (experts + 1) + bx] =
                    ((smem[m][0] + smem[m][4]) + (smem[m][2] + smem[m][6])) +
                    ((smem[m][1] + smem[m][5]) + (smem[m][3] + smem[m][7]));
            }
        }
        return;
    }
    const int blk = bx - (experts + 1);
    const int nb_ff = ff >> 5;
    if (blk >= nb_ff) return;
    const int nb = dim >> 5;
    const int j = 2 * (tid & 3);
    const int b_start = tid >> 2;
    #pragma nounroll
    for (int r = 0; r < 32; ++r) {
        const int row = blk * 32 + r;
        const uint8_t* wgr = sg_w + size_t(row) * nb * 34;
        const uint8_t* wur = su_w + size_t(row) * nb * 34;
        float vg[M], vu[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) { vg[t] = 0.f; vu[t] = 0.f; }
        for (int b = b_start; b < nb; b += 64) {
            const uint8_t* pg = wgr + b * 34;
            const uint8_t* pu = wur + b * 34;
            const uint32_t g0 = load_u32_align2(pg + 2 + 4 * j);
            const uint32_t g1 = load_u32_align2(pg + 6 + 4 * j);
            const float wdg = load_f16_align2(pg);
            const uint32_t u0 = load_u32_align2(pu + 2 + 4 * j);
            const uint32_t u1 = load_u32_align2(pu + 6 + 4 * j);
            const float wdu = load_f16_align2(pu);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x_packed[size_t(t) * nb + b];
                const int32_t a0 = a.qs[j], a1 = a.qs[j + 1];
                int dg = __builtin_amdgcn_sudot4(true, g0, true, a0, 0, false);
                dg = __builtin_amdgcn_sudot4(true, g1, true, a1, dg, false);
                int du = __builtin_amdgcn_sudot4(true, u0, true, a0, 0, false);
                du = __builtin_amdgcn_sudot4(true, u1, true, a1, du, false);
                vg[t] += (wdg * a.d) * float(dg);
                vu[t] += (wdu * a.d) * float(du);
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) smem[t][tid] = vg[t];
        __syncthreads();
        float g_res[M];
        if (tid < 32) {
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) s += smem[t][i * 32 + tid];
                g_res[t] = wave_reduce_sum(s);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < M; ++t) smem[t][tid] = vu[t];
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) s += smem[t][i * 32 + tid];
                const float u_res = wave_reduce_sum(s);
                if (!tid) sh_act[t][r] = silu_f32(g_res[t]) * u_res;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const int out_slot = t * (top + 1) + top;
        pack_gqa_head(sh_act[t], moe_packed_out, out_slot * nb_ff + blk, tid, 32);
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_pack_m2(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, Q8ActBlock* __restrict__ moe_packed_out,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_pack_mN<2>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, moe_packed_out, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_pack_m3(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, Q8ActBlock* __restrict__ moe_packed_out,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_pack_mN<3>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, moe_packed_out, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_pack_m4(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, Q8ActBlock* __restrict__ moe_packed_out,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_pack_mN<4>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, moe_packed_out, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_bw_router_shared_gu_pack_m8(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, Q8ActBlock* __restrict__ moe_packed_out,
        int dim, int experts, int ff, int top) {
    q4_bw_router_shared_gu_pack_mN<8>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, moe_packed_out, dim, experts, ff, top);
}

template<int C>
__device__ static __forceinline__ void q4_bw_moe_gu_pack_iq4xs_c(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, Q8ActBlock* __restrict__ moe_packed_out,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    __shared__ float sh_act[C][32];
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane & 7;
    const int nb = cols / 32;
    const int nb_rows = rows >> 5;
    int tok[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        tok[k] = int((packed_slots >> (8 * k)) & 0xffu) / top;
    }
    const uint8_t* wg_e = wg + size_t(e) * stride;
    const uint8_t* wu_e = wu + size_t(e) * stride;
    #pragma nounroll
    for (int sub_r = 0; sub_r < 4; ++sub_r) {
        const int r_local = sub_r * 8 + wave;
        const int row = blk * 32 + r_local;
        const uint8_t* pg = wg_e + size_t(row) * (nb / 8) * 136;
        const uint8_t* pu = wu_e + size_t(row) * (nb / 8) * 136;
        float sg[C], su[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) { sg[k] = 0.f; su[k] = 0.f; }
        for (int block = lane >> 3; block < nb / 8; block += 4) {
            const uint8_t* bg = pg + block * 136;
            const uint8_t* bu = pu + block * 136;
            const int scg = ((bg[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((bg[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
            const int scu = ((bu[4 + g / 2] >> (4 * (g & 1))) & 15) + 16 * ((bu[2 + g / 4] >> (2 * (g & 3))) & 3) - 32;
            const uint2* qgp = reinterpret_cast<const uint2*>(bg + 8 + 16 * g);
            const uint2* qup = reinterpret_cast<const uint2*>(bu + 8 + 16 * g);
            int dg[C], du[C];
            #pragma unroll
            for (int k = 0; k < C; ++k) { dg[k] = 0; du[k] = 0; }
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint2 qgh = qgp[half];
                const uint2 quh = qup[half];
                const uint32_t qg2[2] = {qgh.x, qgh.y};
                const uint32_t qu2[2] = {quh.x, quh.y};
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = half * 2 + jj;
                    const uint32_t wg0 = iq4_lookup(qg2[jj]);
                    const uint32_t wg1 = iq4_lookup(qg2[jj] >> 4);
                    const uint32_t wu0 = iq4_lookup(qu2[jj]);
                    const uint32_t wu1 = iq4_lookup(qu2[jj] >> 4);
                    #pragma unroll
                    for (int k = 0; k < C; ++k) {
                        const Q8ActBlock& a = x[size_t(tok[k]) * nb + 8 * block + g];
                        const int32_t a0 = a.qs[j], a1 = a.qs[j + 4];
                        dg[k] = __builtin_amdgcn_sudot4(true, wg0, true, a0, dg[k], false);
                        dg[k] = __builtin_amdgcn_sudot4(true, wg1, true, a1, dg[k], false);
                        du[k] = __builtin_amdgcn_sudot4(true, wu0, true, a0, du[k], false);
                        du[k] = __builtin_amdgcn_sudot4(true, wu1, true, a1, du[k], false);
                    }
                }
            }
            const float bd_g = load_f16_align2(bg);
            const float bd_u = load_f16_align2(bu);
            #pragma unroll
            for (int k = 0; k < C; ++k) {
                const float ad = x[size_t(tok[k]) * nb + 8 * block + g].d;
                sg[k] = fmaf(bd_g * ad, float(dg[k] * scg), sg[k]);
                su[k] = fmaf(bd_u * ad, float(du[k] * scu), su[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const float vg = wave_reduce_sum(sg[k]);
            const float vu = wave_reduce_sum(su[k]);
            if (!lane) sh_act[k][r_local] = silu_f32(vg) * vu;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        const int out_slot = (sl / top) * (top + 1) + (sl % top);
        pack_gqa_head(sh_act[k], moe_packed_out, out_slot * nb_rows + blk, tid, 32);
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_bw_moe_gu_pack_dedup_iq4xs(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, Q8ActBlock* __restrict__ moe_packed_out,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_gu_pack_iq4xs_c<1>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_gu_pack_iq4xs_c<2>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_gu_pack_iq4xs_c<3>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
    else q4_bw_moe_gu_pack_iq4xs_c<4>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
}

template<int C>
__device__ static __forceinline__ void q4_bw_moe_gu_pack_iq3s_c(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, Q8ActBlock* __restrict__ moe_packed_out,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    __shared__ float sh_act[C][32];
    const int blk = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int g = lane & 7;
    const int nb = cols / 32;
    const int nb_rows = rows >> 5;
    int tok[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        tok[k] = int((packed_slots >> (8 * k)) & 0xffu) / top;
    }
    const uint8_t* wg_e = wg + size_t(e) * stride;
    const uint8_t* wu_e = wu + size_t(e) * stride;
    #pragma nounroll
    for (int sub_r = 0; sub_r < 4; ++sub_r) {
        const int r_local = sub_r * 8 + wave;
        const int row = blk * 32 + r_local;
        const uint8_t* pg = wg_e + size_t(row) * (nb / 8) * 110;
        const uint8_t* pu = wu_e + size_t(row) * (nb / 8) * 110;
        float sg[C], su[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) { sg[k] = 0.f; su[k] = 0.f; }
        for (int block = lane >> 3; block < nb / 8; block += 4) {
            const uint8_t* bg = pg + block * 110;
            const uint8_t* bu = pu + block * 110;
            const int scg = 1 + 2 * ((bg[106 + g / 2] >> (4 * (g & 1))) & 15);
            const int scu = 1 + 2 * ((bu[106 + g / 2] >> (4 * (g & 1))) & 15);
            const uint8_t hbg = bg[66 + g], hbu = bu[66 + g];
            int dg[C], du[C];
            #pragma unroll
            for (int k = 0; k < C; ++k) { dg[k] = 0; du[k] = 0; }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t qg = iq3s_grid[bg[2 + 8 * g + j] + 256 * ((hbg >> j) & 1)];
                const unsigned ssg = (bg[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
                const uint32_t wg_v = q4_bw_negate_bytes4(qg, ssg);
                const uint32_t qu = iq3s_grid[bu[2 + 8 * g + j] + 256 * ((hbu >> j) & 1)];
                const unsigned ssu = (bu[74 + 4 * g + j / 2] >> (4 * (j & 1))) & 15u;
                const uint32_t wu_v = q4_bw_negate_bytes4(qu, ssu);
                #pragma unroll
                for (int k = 0; k < C; ++k) {
                    const int32_t aj = x[size_t(tok[k]) * nb + 8 * block + g].qs[j];
                    dg[k] = __builtin_amdgcn_sudot4(true, wg_v, true, aj, dg[k], false);
                    du[k] = __builtin_amdgcn_sudot4(true, wu_v, true, aj, du[k], false);
                }
            }
            const float bd_g = load_f16_align2(bg);
            const float bd_u = load_f16_align2(bu);
            #pragma unroll
            for (int k = 0; k < C; ++k) {
                const float ad = x[size_t(tok[k]) * nb + 8 * block + g].d;
                sg[k] = fmaf(bd_g * ad, float(dg[k] * scg), sg[k]);
                su[k] = fmaf(bd_u * ad, float(du[k] * scu), su[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < C; ++k) {
            const float vg = wave_reduce_sum(sg[k]);
            const float vu = wave_reduce_sum(su[k]);
            if (!lane) sh_act[k][r_local] = silu_f32(vg) * vu;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        const int out_slot = (sl / top) * (top + 1) + (sl % top);
        pack_gqa_head(sh_act[k], moe_packed_out, out_slot * nb_rows + blk, tid, 32);
    }
}

extern "C" __global__ __launch_bounds__(256) void q4_bw_moe_gu_pack_dedup_iq3s(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, Q8ActBlock* __restrict__ moe_packed_out,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    const int grp = blockIdx.z;
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_bw_moe_gu_pack_iq3s_c<1>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_bw_moe_gu_pack_iq3s_c<2>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_bw_moe_gu_pack_iq3s_c<3>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
    else q4_bw_moe_gu_pack_iq3s_c<4>(wg, wu, x, moe_packed_out, cols, rows, e, w1, stride, top);
}
#endif
