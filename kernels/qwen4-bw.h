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

// Phase 2: GPU sparse candidate extractor for lossless speculative sampling (temp > 0).
// Scans 248K logits on GPU in ~0.02 ms and extracts only entries >= max - delta (up to 1024).
extern "C" __global__ __launch_bounds__(256) void q4_spec_extract(
        const float* __restrict__ logits, int vocab, const float* __restrict__ groups_choice,
        float delta, uint32_t* __restrict__ out_count, int* __restrict__ out_ids, float* __restrict__ out_vals) {
    __shared__ float s_max;
    const int tid = threadIdx.x;
    if (tid < 32) {
        // Choice layout is { float value; int id; } (8 bytes = 2 floats).
        float m = -INFINITY;
        for (int i = tid; i < 256; i += 32) m = fmaxf(m, groups_choice[2 * i]);
        for (int mask = 16; mask; mask >>= 1) m = fmaxf(m, __shfl_xor(m, mask, 32));
        if (!tid) s_max = m;
    }
    __syncthreads();
    const float cutoff = s_max - delta;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        const float v = logits[i];
        if (v >= cutoff) {
            const uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < 1024u) {
                out_ids[slot] = i;
                out_vals[slot] = v;
            }
        }
    }
}
