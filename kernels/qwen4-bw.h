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
        float weighted[M], correction[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) { weighted[t] = 0.f; correction[t] = 0.f; }
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = 2 * pair + parity;
            const int scale = g < 4 ? sc[g] & 63 : (sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4);
            const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[4 + g] >> 4) | ((sc[g] >> 6) << 4);
            uint32_t v[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t* q = blk + 16 + 4 * col + 16 * i;
                v[i] = ((load_u32_unaligned(q + 32 + pair * 32) >> (parity * 4)) & 0x0f0f0f0fu)
                     | (((load_u32_unaligned(q) >> g) & 0x01010101u) << 4);
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const auto& a = x[size_t(t) * nb + 8 * b + g];
                int dot = 0, sx = 0;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const uint32_t u = a.qs[col + i * 4];
                    dot = __builtin_amdgcn_sudot4(true, v[i], true, u, dot, false);
                    sx = __builtin_amdgcn_sudot4(true, 0x01010101, true, u, sx, false);
                }
                weighted[t] += a.d * float(dot * scale);
                correction[t] += a.d * float(sx * minimum);
            }
        }
        const float d = load_f16_align2(blk);
        const float dmin = load_f16_align2(blk + 2);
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

// 3) q4_bw_moe_dedup_small: 1-wave32 zero-gather/zero-scatter deduplicator for slots <= 32.
// Writes out[0] = n_groups, out[1 + 2*g] = expert | (cnt << 16), out[1 + 2*g + 1] = packed slot bytes.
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
        if ((prev & 1) == 0) {
            is_head = true;
            for (int j = lane; j < slots && cnt < 2; ++j) {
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

// Phase 8-2: 2-wave64 zero-gather/zero-scatter deduplicator for slots <= 64 (M=8 DFlash 2 verify).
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
        if ((prev & 1) == 0) {
            is_head = true;
            for (int j = tid; j < slots && cnt < 2; ++j) {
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
    int tok[C], out_slot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        tok[k] = sl / top;
        out_slot[k] = tok[k] * (top + 1) + (sl % top);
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
            const uint32_t wg0 = q4_bw_negate_bytes4(iq3xxs_grid[qg[2 * j]], ssg);
            const uint32_t wg1 = q4_bw_negate_bytes4(iq3xxs_grid[qg[2 * j + 1]], ssg >> 4);
            const uint32_t wu0 = q4_bw_negate_bytes4(iq3xxs_grid[qu[2 * j]], ssu);
            const uint32_t wu1 = q4_bw_negate_bytes4(iq3xxs_grid[qu[2 * j + 1]], ssu >> 4);
            #pragma unroll
            for (int k = 0; k < C; ++k) {
                const Q8ActBlock& a = x[size_t(tok[k]) * nb + g];
                const int32_t a0 = a.qs[2 * j], a1 = a.qs[2 * j + 1];
                dg[k] = __builtin_amdgcn_sudot4(true, wg0, true, a0, dg[k], false);
                dg[k] = __builtin_amdgcn_sudot4(true, wg1, true, a1, dg[k], false);
                du[k] = __builtin_amdgcn_sudot4(true, wu0, true, a0, du[k], false);
                du[k] = __builtin_amdgcn_sudot4(true, wu1, true, a1, du[k], false);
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
            yg[size_t(out_slot[k]) * rows + row] = vg;
            yu[size_t(out_slot[k]) * rows + row] = vu;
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
    else q4_bw_moe_gu_iq3xxs_c<2>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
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
    int tok[C], out_slot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        tok[k] = sl / top;
        out_slot[k] = tok[k] * (top + 1) + (sl % top);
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
        const uint32_t qg[4] = {qgp[0].x, qgp[0].y, qgp[1].x, qgp[1].y};
        const uint32_t qu[4] = {qup[0].x, qup[0].y, qup[1].x, qup[1].y};
        int dg[C], du[C];
        #pragma unroll
        for (int k = 0; k < C; ++k) { dg[k] = 0; du[k] = 0; }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wg0 = iq4_lookup(qg[j]);
            const uint32_t wg1 = iq4_lookup(qg[j] >> 4);
            const uint32_t wu0 = iq4_lookup(qu[j]);
            const uint32_t wu1 = iq4_lookup(qu[j] >> 4);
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
            yg[size_t(out_slot[k]) * rows + row] = vg;
            yu[size_t(out_slot[k]) * rows + row] = vu;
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
    else q4_bw_moe_gu_iq4xs_c<2>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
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
    int tok[C], out_slot[C];
    #pragma unroll
    for (int k = 0; k < C; ++k) {
        const int sl = int((packed_slots >> (8 * k)) & 0xffu);
        tok[k] = sl / top;
        out_slot[k] = tok[k] * (top + 1) + (sl % top);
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
            yg[size_t(out_slot[k]) * rows + row] = vg;
            yu[size_t(out_slot[k]) * rows + row] = vu;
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
    else q4_bw_moe_gu_iq3s_c<2>(wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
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
    else q4_bw_moe_down_iq4xs_c<2>(w, x, y, cols, rows, e, w1, stride, top);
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
    else q4_bw_moe_down_iq3s_c<2>(w, x, y, cols, rows, e, w1, stride, top);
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
        #pragma unroll
        for (int pair = lane >> 2; pair < 4; pair += 2) {
            float weighted[C], correction[C];
            #pragma unroll
            for (int k = 0; k < C; ++k) { weighted[k] = 0.f; correction[k] = 0.f; }
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                const int g = 2 * pair + parity;
                const int scale = g < 4 ? sc[g] & 63 : (sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4);
                const int minimum = g < 4 ? sc[g + 4] & 63 : (sc[4 + g] >> 4) | ((sc[g] >> 6) << 4);
                uint32_t values[2];
                #pragma unroll
                for (int i = col; i < 8; i += 4) {
                    const uint8_t* q = blk + 16 + 4 * i;
                    values[i / 4] = (load_u32_unaligned(q + pair * 32) >> (parity * 4)) & 0x0f0f0f0fu;
                }
                #pragma unroll
                for (int k = 0; k < C; ++k) {
                    const Q8ActBlock& a = x[size_t(out_slot[k]) * nb + 8 * b + g];
                    int dot = 0, sum = 0;
                    #pragma unroll
                    for (int i = col; i < 8; i += 4) {
                        dot = __builtin_amdgcn_sudot4(true, values[i / 4], true, a.qs[i], dot, false);
                        sum = __builtin_amdgcn_sudot4(true, 0x01010101, true, a.qs[i], sum, false);
                    }
                    weighted[k] += a.d * float(dot * scale);
                    correction[k] += a.d * float(sum * minimum);
                }
            }
            const float d = load_f16_align2(blk);
            const float dmin = load_f16_align2(blk + 2);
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
    else q4_bw_moe_down_q4k_c<2>(w, x, y, cols, rows, e, w1, stride, top);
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
#endif
