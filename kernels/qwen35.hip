#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

// Quantized activation block of 32 elements used across Q8_0, Q4_K, Q5_K, and Q6_K GEMVs.
// 40 bytes per 32 elements -> K=2048 fits in 2,560 B LDS; K=4096 fits in 5,120 B LDS.
struct alignas(8) Q8ActBlock {
    float d;
#if defined(QWEN_Q8_1) && !defined(QWEN_MMVQ_SUM)
    float scaled_sum;
#else
    int sum_qs;
#endif
    int32_t qs[8]; // 32 x int8 packed as 8 x int32 for __builtin_amdgcn_sudot4
};
static_assert(sizeof(Q8ActBlock) == 40, "unexpected Q8ActBlock size");

__device__ static __forceinline__ void set_q8_meta(Q8ActBlock& b, float d, int sum) {
#if defined(QWEN_MMVQ_SUM)
    // Q4_K/Q5_K matrix-vector products use the rounded scale times
    // the integer activation sum, not the independently rounded high half.
    b.d = __half2float(__float2half(d));
    b.sum_qs = sum;
#elif defined(QWEN_Q8_1)
    b.d = __half2float(__float2half(d));
    b.scaled_sum = __half2float(__float2half(d * sum));
#else
    b.d = d;
    b.sum_qs = sum;
#endif
}

struct Choice {
    float value;
    int id;
};

__device__ static __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
}

__device__ static __forceinline__ uint32_t load_u32_unaligned(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(uint32_t));
    return v;
}

__device__ static __forceinline__ float load_f16_align2(const uint8_t* p) {
    __half h;
    __builtin_memcpy(&h, p, sizeof(__half));
    return __half2float(h);
}

// Convert 4 packed unsigned 6-bit values (each in 0..63) to 4 signed int8 values (-32..31).
__device__ static __forceinline__ uint32_t u6x4_to_s8x4(uint32_t q) {
    const uint32_t neg_mask = (~(q >> 5) & 0x01010101u) * 0xE0u;
    return (q & 0x1F1F1F1Fu) | neg_mask;
}

__device__ static __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ static __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ static __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ static __forceinline__ float wave_reduce_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta >= 1; delta >>= 1) {
        v += __shfl_xor(v, delta, 32);
    }
    return v;
}

__device__ static __forceinline__ float sub8_reduce_sum(float v) {
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ static __forceinline__ int32_t pack_s8x4(float v0, float v1, float v2, float v3, float d, float inv_d, int& sum_out) {
#ifdef QWEN_Q8_1
    int q0 = d ? int(roundf(v0 / d)) : 0;
    int q1 = d ? int(roundf(v1 / d)) : 0;
    int q2 = d ? int(roundf(v2 / d)) : 0;
    int q3 = d ? int(roundf(v3 / d)) : 0;
#else
    int q0 = __float2int_rn(v0 * inv_d);
    int q1 = __float2int_rn(v1 * inv_d);
    int q2 = __float2int_rn(v2 * inv_d);
    int q3 = __float2int_rn(v3 * inv_d);
#endif
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    sum_out = q0 + q1 + q2 + q3;
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

// -----------------------------------------------------------------------------
// 1. Embedding lookup (Q8_0) + RMSNorm & Q8ActBlock quantization
// -----------------------------------------------------------------------------

// Grid: (n_blocks_32, M), Block: (32, 1) where n_embd = n_blocks_32 * 32
extern "C" __global__ __launch_bounds__(32) void qwen_embed_q8_0(
    const uint8_t* __restrict__ embd_w,
    const int* __restrict__ d_token_ids,
    float* __restrict__ hidden_out,
    int n_embd,
    int vocab_size
) {
    const int token = blockIdx.y;
    const int id = d_token_ids[token];
    if (id < 0 || id >= vocab_size) return;
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const size_t row_bytes = size_t(n_embd / 32) * 34;
    const uint8_t* blk = embd_w + size_t(id) * row_bytes + size_t(b) * 34;
    const float d = load_f16_align2(blk);
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
    hidden_out[size_t(token) * n_embd + b * 32 + lane] = d * float(q);
}

// Grid: (1, M), Block: (256, 1)
// Computes RMSNorm(x, norm_w, n_embd, eps) -> writes both FP32 x_norm and Q8ActBlock x_q8.
extern "C" __global__ __launch_bounds__(256) void qwen_rmsnorm_q8(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,
    float* __restrict__ x_norm_out,
    Q8ActBlock* __restrict__ x_q8_out,
    int n_embd,
    float eps
) {
    __shared__ float warp_sums[32];
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* x = x_in + size_t(token) * n_embd;
    float* xn = x_norm_out ? (x_norm_out + size_t(token) * n_embd) : nullptr;
    const int n_blks = n_embd >> 5;
    Q8ActBlock* q8 = x_q8_out + size_t(token) * n_blks;

#ifdef QWEN_RMS_VEC4
    // Simulate the float4 RMS tree of up to 1024 logical threads with
    // 256 physical threads. Each wave owns a separate partial per pass.
    const int waves = (n_embd + 127) / 128;
    const int passes = (waves + 7) / 8;
    for (int pass = 0; pass < passes; ++pass) {
        const int i = 4*(pass*256 + tid);
        float sq = 0.0f;
        if (i < n_embd) {
            const float4 v = *reinterpret_cast<const float4*>(x+i);
#ifdef QWEN_RMS_YX
            // gfx1100 reference float4: round y*y before the x*x FMA.
            sq = fmaf(v.x, v.x, v.y*v.y);
#else
            sq = fmaf(v.y, v.y, v.x*v.x);
#endif
            sq = fmaf(v.z, v.z, sq);
            sq = fmaf(v.w, v.w, sq);
        }
        sq = wave_reduce_sum(sq);
        if (lane == 0) warp_sums[pass*8 + warp] = sq;
    }
#else
    const int waves = 8;
    float sq = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = wave_reduce_sum(sq);
    if (lane == 0) warp_sums[warp] = sq;
#endif
    __syncthreads();

    if (warp == 0) {
        float total = (lane < waves) ? warp_sums[lane] : 0.0f;
        total = wave_reduce_sum(total);
        if (lane == 0) warp_sums[0] = rsqrtf(total / float(n_embd) + eps);
    }
    __syncthreads();
    const float inv_rms = warp_sums[0];

    // 8 lanes per 32-element block -> 32 blocks per 256-thread pass!
    const int sub_blk = tid >> 3;  // 0..31
    const int sub_lane = tid & 7;  // 0..7 (4 floats per lane)
    for (int b = sub_blk; b < n_blks; b += 32) {
        const int base = b * 32 + sub_lane * 4;
        const float v0 = (x[base + 0] * inv_rms) * norm_w[base + 0];
        const float v1 = (x[base + 1] * inv_rms) * norm_w[base + 1];
        const float v2 = (x[base + 2] * inv_rms) * norm_w[base + 2];
        const float v3 = (x[base + 3] * inv_rms) * norm_w[base + 3];
        if (xn) {
            xn[base + 0] = v0;
            xn[base + 1] = v1;
            xn[base + 2] = v2;
            xn[base + 3] = v3;
        }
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
        q8[b].qs[sub_lane] = packed;
        if (sub_lane == 0) {
            set_q8_meta(q8[b], d, s4);
        }
    }
}

// Quantize an existing FP32 vector batch [M, cols] into Q8ActBlock [M, cols/32].
// Grid: ((cols/32 + 31)/32, M), Block: (256, 1)
extern "C" __global__ __launch_bounds__(256) void qwen_pack_q8(
    const float* __restrict__ x_in,
    Q8ActBlock* __restrict__ x_q8_out,
    int cols
) {
    const int n_blks = cols >> 5;
    const int b = blockIdx.x * 32 + (threadIdx.x >> 3);
    if (b >= n_blks) return;
    const int sub_lane = threadIdx.x & 7;
    const int token = blockIdx.y;

    const float* x = x_in + size_t(token) * cols;
    Q8ActBlock* q8 = x_q8_out + size_t(token) * n_blks;

    const int base = b * 32 + sub_lane * 4;
    const float v0 = x[base + 0];
    const float v1 = x[base + 1];
    const float v2 = x[base + 2];
    const float v3 = x[base + 3];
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
    q8[b].qs[sub_lane] = packed;
    if (sub_lane == 0) {
        set_q8_meta(q8[b], d, s4);
    }
}

// -----------------------------------------------------------------------------
// 2. Device dot-product helpers for Q8_0, Q4_K, Q5_K, Q6_K (8 lanes per row)
// -----------------------------------------------------------------------------

// Simulate a Wave32 reduction with four partials per physical lane.
// Combine XOR distances 16 and 8 before the ordinary 8-lane reduction.
__device__ static __forceinline__ float fold32(const float* s) {
    return sub8_reduce_sum((s[0] + s[2]) + (s[1] + s[3]));
}

__device__ static __forceinline__ float dot_row_q8_0(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_blks32,
    int sub_lane // 0..7
) {
#ifdef QWEN_ORDER_Q8
#ifdef QWEN_SEPARATE_Q8
#pragma clang fp contract(off)
#endif
    float partial[4] = {};
    // Four logical lanes cover one Q8_0 block. Fold eight wave partials
    // in order, after accumulating identical lanes across iterations.
    const int j = 2 * (sub_lane & 3);
    for (int wave = 0; wave < 8; ++wave) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float local = 0;
            for (int b = wave * 8 + 2*r + (sub_lane >> 2); b < n_blks32; b += 64) {
                const uint8_t* blk = w_row + size_t(b)*34;
                int dot = 0;
                #pragma unroll
                for (int i = j; i < j+2; ++i) {
                    const uint32_t w = load_u32_align2(blk + 2 + 4*i);
                    dot = __builtin_amdgcn_sudot4(true,w,true,x_q8[b].qs[i],dot,false);
                }
                local += (load_f16_align2(blk) * x_q8[b].d) * float(dot);
            }
            partial[r] += local;
        }
    }
    return fold32(partial);
#else
    float acc = 0.0f;
    for (int b = 0; b < n_blks32; ++b) {
        const uint8_t* blk = w_row + size_t(b) * 34;
        const float wd = load_f16_align2(blk);
        const uint32_t w4 = load_u32_align2(blk + 2 + sub_lane * 4);
        const int dot = __builtin_amdgcn_sudot4(true, w4, true, x_q8[b].qs[sub_lane], 0, false);
        acc = fmaf(wd * x_q8[b].d, float(dot), acc);
    }
    return sub8_reduce_sum(acc);
#endif
}

#ifdef QWEN_ORDER_K
template<bool Five, int Rows>
__device__ static __forceinline__ void dot_k_rows(
    const uint8_t* row, const Q8ActBlock* x, int blocks, int lane, float* out) {
    float partial[Rows][4] = {};
    const int col = lane & 3;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* w = row + size_t(b) * (Five ? 176 : 144);
        const uint8_t* sc = w + 4;
        #pragma unroll
        for (int pair = lane >> 2; pair < 4; pair += 2) {
            float weighted[Rows] = {}, correction[Rows] = {};
            #pragma unroll
            for (int parity = 0; parity < 2; ++parity) {
                int g = 2*pair + parity;
                int scale = g < 4 ? sc[g] & 63 : (sc[4+g]&15) | ((sc[g-4]>>6)<<4);
                int minimum = g < 4 ? sc[g+4]&63 : (sc[4+g]>>4) | ((sc[g]>>6)<<4);
                uint32_t values[2];
                #pragma unroll
                for (int i = col; i < 8; i += 4) {
                    const uint8_t* q = w + 16 + 4*i;
                    uint32_t v = (load_u32_unaligned(q + (Five ? 32 : 0) + pair*32) >> (parity*4)) & 0x0f0f0f0fu;
                    if (Five) v |= ((load_u32_unaligned(q)>>g) & 0x01010101u) << 4;
                    values[i/4] = v;
                }
                #pragma unroll
                for (int t=0; t<Rows; ++t) {
                    const auto& a = x[8*(t*blocks+b)+g];
                    int dot = 0, sum = 0;
                    #pragma unroll
                    for (int i = col; i < 8; i += 4) {
                        dot = __builtin_amdgcn_sudot4(true,values[i/4],true,a.qs[i],dot,false);
                        sum = __builtin_amdgcn_sudot4(true,0x01010101,true,a.qs[i],sum,false);
                    }
                    weighted[t] += a.d * float(dot * scale);
                    correction[t] += a.d * float(sum * minimum);
                }
            }
            #pragma unroll
            for (int t=0; t<Rows; ++t) {
#ifdef QWEN_EXACT_DOWN
                const float offset = load_f16_align2(w+2)*correction[t];
                partial[t][2*(b&1)+(pair>>1)] += fmaf(load_f16_align2(w), weighted[t], -offset);
#else
                partial[t][2*(b&1)+(pair>>1)] += load_f16_align2(w)*weighted[t] - load_f16_align2(w+2)*correction[t];
#endif
            }
        }
    }
    #pragma unroll
    for (int t=0; t<Rows; ++t) out[t] = fold32(partial[t]);
}

template<bool Five>
__device__ static __forceinline__ float dot_k_ordered(
    const uint8_t* row, const Q8ActBlock* x, int blocks, int lane) {
    float out;
    dot_k_rows<Five,1>(row,x,blocks,lane,&out);
    return out;
}
#endif

__device__ static __forceinline__ float dot_row_q4_k(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_sb256,
    int sub_lane // 0..7
) {
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb256; ++sb) {
        const uint8_t* w = w_row + size_t(sb) * 144;
        const float d = load_f16_align2(w);
        const float dmin = load_f16_align2(w + 2);
        const uint8_t* sc = w + 4;

        uint32_t qs0 = load_u32_unaligned(w + 16 + 0 * 32 + sub_lane * 4);
        uint32_t qs1 = load_u32_unaligned(w + 16 + 1 * 32 + sub_lane * 4);
        uint32_t qs2 = load_u32_unaligned(w + 16 + 2 * 32 + sub_lane * 4);
        uint32_t qs3 = load_u32_unaligned(w + 16 + 3 * 32 + sub_lane * 4);

        uint32_t wg[8] = {
            qs0 & 0x0F0F0F0Fu, (qs0 >> 4) & 0x0F0F0F0Fu,
            qs1 & 0x0F0F0F0Fu, (qs1 >> 4) & 0x0F0F0F0Fu,
            qs2 & 0x0F0F0F0Fu, (qs2 >> 4) & 0x0F0F0F0Fu,
            qs3 & 0x0F0F0F0Fu, (qs3 >> 4) & 0x0F0F0F0Fu,
        };
        int factors[8] = {
            sc[0] & 63, sc[1] & 63, sc[2] & 63, sc[3] & 63,
            (sc[8] & 15) | ((sc[0] >> 6) << 4),
            (sc[9] & 15) | ((sc[1] >> 6) << 4),
            (sc[10] & 15) | ((sc[2] >> 6) << 4),
            (sc[11] & 15) | ((sc[3] >> 6) << 4),
        };

        const Q8ActBlock* xb = x_q8 + sb * 8;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int dot = __builtin_amdgcn_sudot4(true, wg[g], true, xb[g].qs[sub_lane], 0, false);
            acc = fmaf(d * float(factors[g]) * xb[g].d, float(dot), acc);
        }
        // Each of the 8 lanes subtracts the min term for sub-block g == sub_lane!
        const int m = (sub_lane < 4)
            ? (sc[4 + sub_lane] & 63)
            : ((sc[4 + sub_lane] >> 4) | ((sc[sub_lane] >> 6) << 4));
#if defined(QWEN_Q8_1) && !defined(QWEN_MMVQ_SUM)
        acc = fmaf(-dmin * float(m), xb[sub_lane].scaled_sum, acc);
#else
        acc = fmaf(-dmin * float(m) * xb[sub_lane].d, float(xb[sub_lane].sum_qs), acc);
#endif
    }
    return sub8_reduce_sum(acc);
}

__device__ static __forceinline__ float dot_row_q5_k(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_sb256,
    int sub_lane // 0..7
) {
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb256; ++sb) {
        const uint8_t* w = w_row + size_t(sb) * 176;
        const float d = load_f16_align2(w);
        const float dmin = load_f16_align2(w + 2);
        const uint8_t* sc = w + 4;

        const uint32_t qh = load_u32_unaligned(w + 16 + sub_lane * 4);
        const uint32_t qs0 = load_u32_unaligned(w + 48 + 0 * 32 + sub_lane * 4);
        const uint32_t qs1 = load_u32_unaligned(w + 48 + 1 * 32 + sub_lane * 4);
        const uint32_t qs2 = load_u32_unaligned(w + 48 + 2 * 32 + sub_lane * 4);
        const uint32_t qs3 = load_u32_unaligned(w + 48 + 3 * 32 + sub_lane * 4);

        uint32_t wg[8] = {
            (qs0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x01010101u) << 4),
            ((qs0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 1) & 0x01010101u) << 4),
            (qs1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x01010101u) << 4),
            ((qs1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 3) & 0x01010101u) << 4),
            (qs2 & 0x0F0F0F0Fu) | (((qh >> 4) & 0x01010101u) << 4),
            ((qs2 >> 4) & 0x0F0F0F0Fu) | (((qh >> 5) & 0x01010101u) << 4),
            (qs3 & 0x0F0F0F0Fu) | (((qh >> 6) & 0x01010101u) << 4),
            ((qs3 >> 4) & 0x0F0F0F0Fu) | (((qh >> 7) & 0x01010101u) << 4),
        };
        int factors[8] = {
            sc[0] & 63, sc[1] & 63, sc[2] & 63, sc[3] & 63,
            (sc[8] & 15) | ((sc[0] >> 6) << 4),
            (sc[9] & 15) | ((sc[1] >> 6) << 4),
            (sc[10] & 15) | ((sc[2] >> 6) << 4),
            (sc[11] & 15) | ((sc[3] >> 6) << 4),
        };

        const Q8ActBlock* xb = x_q8 + sb * 8;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int dot = __builtin_amdgcn_sudot4(true, wg[g], true, xb[g].qs[sub_lane], 0, false);
            acc = fmaf(d * float(factors[g]) * xb[g].d, float(dot), acc);
        }
        const int m = (sub_lane < 4)
            ? (sc[4 + sub_lane] & 63)
            : ((sc[4 + sub_lane] >> 4) | ((sc[sub_lane] >> 6) << 4));
#if defined(QWEN_Q8_1) && !defined(QWEN_MMVQ_SUM)
        acc = fmaf(-dmin * float(m), xb[sub_lane].scaled_sum, acc);
#else
        acc = fmaf(-dmin * float(m) * xb[sub_lane].d, float(xb[sub_lane].sum_qs), acc);
#endif
    }
    return sub8_reduce_sum(acc);
}

__device__ static __forceinline__ float dot_row_q6_k(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_sb256,
    int sub_lane // 0..7
) {
    float acc = 0.0f;
    const int is = (sub_lane >= 4) ? 1 : 0;
    for (int sb = 0; sb < n_sb256; ++sb) {
        const uint8_t* w = w_row + size_t(sb) * 210;
        const float d = load_f16_align2(w + 208);
        const int8_t* sc_all = reinterpret_cast<const int8_t*>(w + 192);
        const Q8ActBlock* xb = x_q8 + sb * 8;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = w + h * 64;
            const uint8_t* qh = w + 128 + h * 32;
            const int8_t* sc = sc_all + h * 8;

            const uint32_t ql0 = load_u32_align2(ql + 0 + sub_lane * 4);
            const uint32_t ql1 = load_u32_align2(ql + 32 + sub_lane * 4);
            const uint32_t qh0 = load_u32_align2(qh + sub_lane * 4);

            const uint32_t q1 = u6x4_to_s8x4((ql0 & 0x0F0F0F0Fu) | (((qh0 >> 0) & 0x03030303u) << 4));
            const uint32_t q2 = u6x4_to_s8x4((ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4));
            const uint32_t q3 = u6x4_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4));
            const uint32_t q4 = u6x4_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4));

            const int dot0 = __builtin_amdgcn_sudot4(true, q1, true, xb[4 * h + 0].qs[sub_lane], 0, false);
            const int dot1 = __builtin_amdgcn_sudot4(true, q2, true, xb[4 * h + 1].qs[sub_lane], 0, false);
            const int dot2 = __builtin_amdgcn_sudot4(true, q3, true, xb[4 * h + 2].qs[sub_lane], 0, false);
            const int dot3 = __builtin_amdgcn_sudot4(true, q4, true, xb[4 * h + 3].qs[sub_lane], 0, false);

            acc = fmaf(d * float(sc[is + 0]) * xb[4 * h + 0].d, float(dot0), acc);
            acc = fmaf(d * float(sc[is + 2]) * xb[4 * h + 1].d, float(dot1), acc);
            acc = fmaf(d * float(sc[is + 4]) * xb[4 * h + 2].d, float(dot2), acc);
            acc = fmaf(d * float(sc[is + 6]) * xb[4 * h + 3].d, float(dot3), acc);
        }
    }
    return sub8_reduce_sum(acc);
}

#if defined(QWEN_ORDER_Q6) || defined(QWEN_DOWN_Q6)
// RDNA3 MMVQ: two waves, two 256-element blocks per wave. Each logical
// lane combines two eight-element dots sharing a low-nibble byte stream.
__device__ static __forceinline__ float dot_q6_ordered(
    const uint8_t* row, const Q8ActBlock* x, int blocks, int lane) {
    float partial[4] = {};
    const int off = (lane & 3) * 2;
    const int group = lane >> 2;
    for (int wave = 0; wave < 2; ++wave) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float local = 0;
            const int half_idx = r & 1;
            for (int b = 2*wave + (r >> 1); b < blocks; b += 4) {
                const uint8_t* w = row + size_t(b)*210;
                float pair = 0;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int g = 4*half_idx + group + 2*i;
                    const auto& a = x[8*b+g];
                    int dot = 0;
                    #pragma unroll
                    for (int j = off; j < off+2; ++j) {
                        const uint32_t lo = load_u32_align2(w + 64*half_idx + 32*group + 4*j);
                        const uint32_t hi = load_u32_align2(w + 128 + 32*half_idx + 4*j);
                        const uint32_t q = ((lo >> (4*i)) & 0x0f0f0f0fu)
                            | (((hi >> (2*group + 4*i)) & 0x03030303u) << 4);
                        dot = __builtin_amdgcn_sudot4(true, q, true, a.qs[j], dot, false);
                        dot = __builtin_amdgcn_sudot4(true, 0xe0e0e0e0u, true, a.qs[j], dot, false);
                    }
                    const int scale = int(int8_t(w[192 + 2*g + off/4]));
#ifdef QWEN_DOWN_Q6
                    // Round the first scaled dot and contract only the second.
                    pair = fmaf(a.d, float(dot * scale), pair);
#else
                    pair += a.d * float(dot * scale);
#endif
                }
                local += load_f16_align2(w+208) * pair;
            }
            partial[r] += local;
        }
    }
    return fold32(partial);
}
#endif

__device__ static __forceinline__ float dot_row_any(
    int fmt,
    const uint8_t* __restrict__ w_base,
    size_t row,
    const Q8ActBlock* __restrict__ x_q8,
    int cols,
    int sub_lane
) {
    if (fmt == 8) {
        const int nb = cols >> 5;
        return dot_row_q8_0(w_base + row * size_t(nb) * 34, x_q8, nb, sub_lane);
    } else if (fmt == 12) {
        const int nsb = cols >> 8;
#ifdef QWEN_ORDER_K
        return dot_k_ordered<false>(w_base + row * size_t(nsb) * 144, x_q8, nsb, sub_lane);
#else
        return dot_row_q4_k(w_base + row * size_t(nsb) * 144, x_q8, nsb, sub_lane);
#endif
    } else if (fmt == 13) {
        const int nsb = cols >> 8;
#ifdef QWEN_ORDER_K
        return dot_k_ordered<true>(w_base + row * size_t(nsb) * 176, x_q8, nsb, sub_lane);
#else
        return dot_row_q5_k(w_base + row * size_t(nsb) * 176, x_q8, nsb, sub_lane);
#endif
    } else { // fmt == 14 (Q6_K)
        const int nsb = cols >> 8;
#ifdef QWEN_ORDER_Q6
        return dot_q6_ordered(w_base + row * size_t(nsb) * 210, x_q8, nsb, sub_lane);
#else
        return dot_row_q6_k(w_base + row * size_t(nsb) * 210, x_q8, nsb, sub_lane);
#endif
    }
}

// -----------------------------------------------------------------------------
// 3. General Q8_0 GEMV/GEMM (+ optional residual add) & Vocab LM Head
// -----------------------------------------------------------------------------

// Grid: ((rows + 15)/16, M), Block: (128, 1), Dynamic LDS: n_blks32 * 40 bytes
extern "C" __global__ __launch_bounds__(128) void qwen_q8_0_proj(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x_q8_in,
    const float* __restrict__ residual_in, // nullable; if non-null, adds residual_in[token*rows + row]
    float* __restrict__ y_out,
    int rows,
    int cols
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);

    const int n_blks32 = cols >> 5;
    const int token = blockIdx.y;
    const Q8ActBlock* x_src = x_q8_in + size_t(token) * n_blks32;

    const int total_u32 = n_blks32 * 10;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_src);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_lds);
    for (int i = threadIdx.x; i < total_u32; i += 128) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int sub_lane = threadIdx.x & 7;

    float sum = dot_row_q8_0(w + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
    if (sub_lane == 0) {
        const size_t idx = size_t(token) * rows + row;
        if (residual_in) sum += residual_in[idx];
        y_out[idx] = sum;
    }
}

// LM Head Q8_0 (or Q6_K) projection producing scores[vocab] AND per-WG Choice groups[gridDim.x]
// so both greedy argmax and existing d2_gpu_sample_pass1/2 plug right in!
// Grid: ((vocab + 15)/16, 1), Block: (128, 1), Dynamic LDS: max(n_blks32 * 40, 16 * 8) bytes
extern "C" __global__ __launch_bounds__(128) void qwen_vocab_proj(
    const uint8_t* __restrict__ w,
    int fmt,
    const Q8ActBlock* __restrict__ x_q8_in,
    float* __restrict__ scores_out, // nullable if greedy-only without GPU Top-P
    Choice* __restrict__ groups_out,
    int vocab,
    int cols
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);

    const int n_blks32 = cols >> 5;
    const int total_u32 = n_blks32 * 10;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8_in);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_lds);
    for (int i = threadIdx.x; i < total_u32; i += 128) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    __shared__ float row_vals[16];
    __shared__ int row_ids[16];

    const int local_row = threadIdx.x >> 3; // 0..15
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + local_row;

    float val = -INFINITY;
    if (row < vocab) {
        val = dot_row_any(fmt, w, size_t(row), x_lds, cols, sub_lane);
        if (sub_lane == 0 && scores_out) {
            scores_out[row] = val;
        }
    }
    if (sub_lane == 0) {
        row_vals[local_row] = val;
        row_ids[local_row] = (row < vocab) ? row : -1;
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        float best_v = row_vals[threadIdx.x];
        int best_i = row_ids[threadIdx.x];
        #pragma unroll
        for (int offset = 8; offset >= 1; offset >>= 1) {
            float ov = __shfl_xor(best_v, offset, 32);
            int oi = __shfl_xor(best_i, offset, 32);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (threadIdx.x == 0) {
            groups_out[blockIdx.x] = Choice{best_v, best_i};
        }
    }
}

// Reduce Choice groups[group_count] to a single greedy token ID.
// Grid: (1, 1), Block: (256, 1)
extern "C" __global__ __launch_bounds__(256) void qwen_vocab_argmax(
    const Choice* __restrict__ groups,
    int group_count,
    int* __restrict__ out_id
) {
    __shared__ Choice warp_best[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    Choice best{-INFINITY, -1};
    for (int i = tid; i < group_count; i += 256) {
        Choice c = groups[i];
        if (c.id >= 0 && (best.id < 0 || c.value > best.value || (c.value == best.value && c.id < best.id))) {
            best = c;
        }
    }
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float ov = __shfl_xor(best.value, offset, 32);
        int oi = __shfl_xor(best.id, offset, 32);
        if (oi >= 0 && (best.id < 0 || ov > best.value || (ov == best.value && oi < best.id))) {
            best.value = ov;
            best.id = oi;
        }
    }
    if (lane == 0) warp_best[warp] = best;
    __syncthreads();

    if (warp == 0) {
        Choice b = (lane < 8) ? warp_best[lane] : Choice{-INFINITY, -1};
        #pragma unroll
        for (int offset = 4; offset >= 1; offset >>= 1) {
            float ov = __shfl_xor(b.value, offset, 32);
            int oi = __shfl_xor(b.id, offset, 32);
            if (oi >= 0 && (b.id < 0 || ov > b.value || (ov == b.value && oi < b.id))) {
                b.value = ov;
                b.id = oi;
            }
        }
        if (lane == 0) out_id[0] = b.id;
    }
}

// -----------------------------------------------------------------------------
// 4. Gated DeltaNet Kernels (30 layers in Qwen3.6-35B-A3B)
// -----------------------------------------------------------------------------

// Fused QKV (Q8_0 [conv_dim]) + Gate z (Q8_0 [val_dim]) + Alpha/Beta (F32 [H_v]) projections!
// Grid: ((conv_dim + val_dim + 15)/16 + 2, M), Block: (128, 1), Dynamic LDS: n_blks32 * 40 bytes
#if defined(QWEN_ROUTER_MMVF) || defined(QWEN_GDN_MMVF)
__device__ static __forceinline__ float dot_mmvf(const float* x, const float* wr, int n_embd, int lane) {
    // Reproduce the 256-thread float2 MMVF reduction with one physical wave.
    float waves[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float local = 0;
        for (int c = 2*(32*w + lane); c < n_embd; c += 512) {
            local = fmaf(x[c], wr[c], local);
            if (c+1 < n_embd) local = fmaf(x[c+1], wr[c+1], local);
        }
        waves[w] = wave_reduce_sum(local);
    }
    const float even = (waves[0]+waves[4]) + (waves[2]+waves[6]);
    const float odd = (waves[1]+waves[5]) + (waves[3]+waves[7]);
    return even + odd;
}
#endif

#ifdef QWEN_GDN_TILE
// Each wave computes one output channel for up to four input tokens.
// Lane 8*r+s carries partial[r] of the ordered eight-lane implementation.
extern "C" __global__ __launch_bounds__(256) void qwen_gdn_tile(
        const uint8_t* __restrict__ qkv, const uint8_t* __restrict__ gate,
        const Q8ActBlock* __restrict__ input, float* __restrict__ out,
        float* __restrict__ z, int cols, int conv, int val, int tokens) {
    constexpr int tile = 4;
    const int first = blockIdx.y * tile;
    const int count = min(tile, tokens-first);
    const int nb = cols/32;
    extern __shared__ unsigned char smem_raw[];
    auto* x = reinterpret_cast<Q8ActBlock*>(smem_raw);
    const auto* src = reinterpret_cast<const uint32_t*>(input + size_t(first)*nb);
    auto* dst = reinterpret_cast<uint32_t*>(x);
    const int words = nb * sizeof(Q8ActBlock) / sizeof(uint32_t);
    for (int i=threadIdx.x; i<count*words; i+=blockDim.x) dst[i] = src[i];
    __syncthreads();

    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= conv+val) return;
    const int lane = threadIdx.x & 31;
    const int j = 2*(lane & 3);
    const bool is_z = row >= conv;
    const int channel = is_z ? row-conv : row;
    const auto* w = (is_z ? gate : qkv) + size_t(channel)*nb*34;
    float partial[tile] = {};
    #pragma unroll
    for (int wave=0; wave<8; ++wave) {
        float local[tile] = {};
        for (int b=wave*8+lane/4; b<nb; b+=64) {
            const auto* block = w + b*34;
            const float scale = load_f16_align2(block);
            const uint32_t lo = load_u32_align2(block+2+4*j);
            const uint32_t hi = load_u32_align2(block+6+4*j);
            #pragma unroll
            for (int t=0; t<tile; ++t) {
                const auto& a = x[(t<count ? t : 0)*nb+b];
                int dot = __builtin_amdgcn_sudot4(true,lo,true,a.qs[j],0,false);
                dot = __builtin_amdgcn_sudot4(true,hi,true,a.qs[j+1],dot,false);
                local[t] += (scale*a.d)*float(dot);
            }
        }
        #pragma unroll
        for (int t=0; t<tile; ++t) partial[t] += local[t];
    }
    #pragma unroll
    for (int t=0; t<tile; ++t) {
        float sum = wave_reduce_sum(partial[t]);
        if (!lane && t<count)
            (is_z ? z : out)[size_t(first+t)*(is_z ? val : conv)+channel] = sum;
    }
}
#endif

extern "C" __global__ __launch_bounds__(128) void qwen_deltanet_in_proj(
    const uint8_t* __restrict__ w_qkv,    // Q8_0 [n_embd, conv_dim]
    const uint8_t* __restrict__ w_gate,   // Q8_0 [n_embd, val_dim]
    const float* __restrict__ w_alpha,    // F32  [n_embd, H_v]
    const float* __restrict__ w_beta,     // F32  [n_embd, H_v]
    const float* __restrict__ ssm_dt_bias,// F32  [H_v]
    const float* __restrict__ ssm_a,      // F32  [H_v] (already -exp(A_log))
    const Q8ActBlock* __restrict__ x_q8_in,
    const float* __restrict__ x_norm_in,
    float* __restrict__ qkv_out,          // [M, conv_dim]
    float* __restrict__ z_out,            // [M, val_dim]
    float* __restrict__ g_out,            // [M, H_v]
    float* __restrict__ beta_out,         // [M, H_v]
    int n_embd,
    int conv_dim,
    int val_dim,
    int h_v
) {
    const int token = blockIdx.y;
#ifdef QWEN_GDN_TILE
    constexpr int q8_wgs = 0; // Q8 rows are handled by qwen_gdn_tile.
#else
    const int q8_wgs = (conv_dim + val_dim + 15) >> 4;
#endif

    if (int(blockIdx.x) < q8_wgs) {
        extern __shared__ unsigned char smem_raw[];
        Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
        const int n_blks32 = n_embd >> 5;
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8_in + size_t(token) * n_blks32);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_lds);
        for (int i = threadIdx.x; i < n_blks32 * 10; i += 128) {
            dst_u32[i] = src_u32[i];
        }
        __syncthreads();

        const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
        const int sub_lane = threadIdx.x & 7;
        if (row < conv_dim) {
            float sum = dot_row_q8_0(w_qkv + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
            if (sub_lane == 0) qkv_out[size_t(token) * conv_dim + row] = sum;
        } else if (row < conv_dim + val_dim) {
            const int z_row = row - conv_dim;
            float sum = dot_row_q8_0(w_gate + size_t(z_row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
            if (sub_lane == 0) z_out[size_t(token) * val_dim + z_row] = sum;
        }
        return;
    }

#ifdef QWEN_GDN_PARALLEL
    // One workgroup per control row. Each physical wave computes two
    // logical MMVF waves, preserving the original 0+4, 1+5, ... tree.
    const int row = int(blockIdx.x) - q8_wgs;
    const bool beta = row >= h_v;
    const int h = beta ? row - h_v : row;
    const float* wr = (beta ? w_beta : w_alpha) + size_t(h)*n_embd;
    const float* x = x_norm_in + size_t(token)*n_embd;
    const int tid = threadIdx.x;
    float a = 0, b = 0;
    for (int c = 2*tid; c < n_embd; c += 512) {
        a = fmaf(x[c], wr[c], a);
        if (c+1 < n_embd) a = fmaf(x[c+1], wr[c+1], a);
        if (c+256 < n_embd) b = fmaf(x[c+256], wr[c+256], b);
        if (c+257 < n_embd) b = fmaf(x[c+257], wr[c+257], b);
    }
    __shared__ float pair[4];
    const float sum = wave_reduce_sum(a) + wave_reduce_sum(b);
    if (!(tid & 31)) pair[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        const float acc = (pair[0]+pair[2]) + (pair[1]+pair[3]);
        const size_t off = size_t(token)*h_v + h;
        if (beta) beta_out[off] = sigmoid_f32(acc);
        else g_out[off] = ssm_a[h]*softplus_f32(acc+ssm_dt_bias[h]);
    }
#else
    // Last 2 WGs compute alpha (32 rows) and beta (32 rows) in FP32 (4 rows per WG? 4 waves = 4 rows/pass -> 8 passes for 32 rows!)
    const int which = int(blockIdx.x) - q8_wgs; // 0 = alpha->g, 1 = beta->sigmoid
    const int warp = threadIdx.x >> 5;          // 0..3
    const int lane = threadIdx.x & 31;
    const float* x = x_norm_in + size_t(token) * n_embd;
    const float* w_mat = (which == 0) ? w_alpha : w_beta;

    for (int h = warp; h < h_v; h += 4) {
        const float* wr = w_mat + size_t(h) * n_embd;
#ifdef QWEN_GDN_MMVF
        const float acc = dot_mmvf(x, wr, n_embd, lane);
#else
        float acc = 0.0f;
        for (int c = lane * 4; c < n_embd; c += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(x + c);
            const float4 wv = *reinterpret_cast<const float4*>(wr + c);
            acc = fmaf(xv.x, wv.x, acc);
            acc = fmaf(xv.y, wv.y, acc);
            acc = fmaf(xv.z, wv.z, acc);
            acc = fmaf(xv.w, wv.w, acc);
        }
        acc = wave_reduce_sum(acc);
#endif
        if (lane == 0) {
            if (which == 0) {
                g_out[size_t(token) * h_v + h] = ssm_a[h] * softplus_f32(acc + ssm_dt_bias[h]);
            } else {
                beta_out[size_t(token) * h_v + h] = sigmoid_f32(acc);
            }
        }
    }
#endif
}

// Single-step or M-token sequential Conv1D (kernel=4) + SiLU + per-128-dim L2 Norm on Q and K!
// Grid: (conv_dim / 128, 1), Block: (128, 1)
// Each WG owns one 128-dim head of Q (0..H_k-1), K (H_k..2*H_k-1), or V (2*H_k..2*H_k+H_v-1)!
extern "C" __global__ __launch_bounds__(128) void qwen_gdn_conv_silu_l2(
    const float* __restrict__ qkv_in,     // [M, conv_dim]
    const float* __restrict__ conv_w,     // [4, conv_dim] (4 contiguous taps per channel)
    float* __restrict__ conv_state,       // [conv_dim, 3] (3 contiguous history taps per channel)
    float* __restrict__ qkv_conv_out,     // [M, conv_dim]
    int conv_dim,
    int two_key_dim, // 2 * H_k * 128 = 4096 (channels < two_key_dim get 128-dim L2 norm!)
    int M,
    float eps
#ifdef Q4_JOURNAL
    ,float* saved
#endif
) {
    __shared__ float warp_sq[4];
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float4 w4 = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float s0 = conv_state[ch * 3 + 0];
    float s1 = conv_state[ch * 3 + 1];
    float s2 = conv_state[ch * 3 + 2];

    const bool is_qk = (ch < two_key_dim);
    for (int t = 0; t < M; ++t) {
        const float x_new = qkv_in[size_t(t) * conv_dim + ch];
#ifdef QWEN_GDN_ORDER
        float y = fmaf(w4.w, x_new, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0)));
#else
        float y = w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * x_new;
#endif
        s0 = s1;
        s1 = s2;
        s2 = x_new;
        y = silu_f32(y);

        if (is_qk) {
#ifdef QWEN_GDN_ORDER
            // ggml build_gdn_l2_norm uses rms_norm(eps/n) and a separate scale.
            __shared__ float values[128];
            values[threadIdx.x] = y;
            __syncthreads();
            float sq = 0;
            if (!warp) {
                const float* p = values + lane*4;
                sq = fmaf(p[0], p[0], p[1]*p[1]);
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
#ifdef Q4_JOURNAL
        if(t+1<M){
            float* dst=saved+3*(t*conv_dim+ch);
            dst[0]=s0;dst[1]=s1;dst[2]=s2;
        }
#endif
        qkv_conv_out[size_t(t) * conv_dim + ch] = y;
    }

    conv_state[ch * 3 + 0] = s0;
    conv_state[ch * 3 + 1] = s1;
    conv_state[ch * 3 + 2] = s2;
}

#ifdef Q4_JOURNAL
// Phase 7-B2: 4-node 2-Branch Tree [0:root, 1:top1, 2:top2, 3:top1_child] GDN conv1d (0 B extra VRAM).
extern "C" __global__ __launch_bounds__(128) void qwen_gdn_conv_silu_l2_tree(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ qkv_conv_out,
    int conv_dim,
    int two_key_dim,
    float eps,
    float* saved
) {
    __shared__ float warp_sq[4];
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4 w4 = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float s0 = conv_state[ch * 3 + 0];
    float s1 = conv_state[ch * 3 + 1];
    float s2 = conv_state[ch * 3 + 2];
    float r0 = 0.f, r1 = 0.f, r2 = 0.f;
    float t1_0 = 0.f, t1_1 = 0.f, t1_2 = 0.f;
    const bool is_qk = (ch < two_key_dim);
    for (int t = 0; t < 4; ++t) {
        if (t == 2) { s0 = r0; s1 = r1; s2 = r2; }
        else if (t == 3) { s0 = t1_0; s1 = t1_1; s2 = t1_2; }
        const float x_new = qkv_in[size_t(t) * conv_dim + ch];
#ifdef QWEN_GDN_ORDER
        float y = fmaf(w4.w, x_new, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0)));
#else
        float y = w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * x_new;
#endif
        s0 = s1; s1 = s2; s2 = x_new;
        y = silu_f32(y);
        if (is_qk) {
#ifdef QWEN_GDN_ORDER
            __shared__ float values[128];
            values[threadIdx.x] = y;
            __syncthreads();
            float sq = 0;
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
        if (t == 0) { r0 = s0; r1 = s1; r2 = s2; }
        else if (t == 1) { t1_0 = s0; t1_1 = s1; t1_2 = s2; }
        if (t < 3) {
            float* dst = saved + 3 * (t * conv_dim + ch);
            dst[0] = s0; dst[1] = s1; dst[2] = s2;
        }
        qkv_conv_out[size_t(t) * conv_dim + ch] = y;
    }
    conv_state[ch * 3 + 0] = s0;
    conv_state[ch * 3 + 1] = s1;
    conv_state[ch * 3 + 2] = s2;
}
#endif

// High-bandwidth Gated DeltaNet state update across M tokens (M=1 in decode Graph, M>=1 in prefill).
// State S_v=128, H_k=16, H_v=32. CRITICAL: iq1 = h_idx % H_k!
// Grid: (H_v, 8) = (32, 8) = 256 WGs, Block: (128, 1) -> 8 lanes per column, 16 columns per WG!
#ifdef QWEN_PREFIX_STATE
extern "C" __global__ __launch_bounds__(128) void dense_gdn_record(
    const float* __restrict__ pre_conv, float* __restrict__ journal,
#else
extern "C" __global__ __launch_bounds__(128) void qwen_gdn_state_step(
#endif
    const float* __restrict__ qkv_conv, // [M, conv_dim] where Q=[0..key_dim), K=[key_dim..2*key_dim), V=[2*key_dim..conv_dim)
    const float* __restrict__ g_in,     // [M, H_v]
    const float* __restrict__ beta_in,  // [M, H_v]
    float* __restrict__ ssm_state,      // [H_v, 128, 128] (stored transposed: M[col][i] = S[i][col], i contiguous!)
    float* __restrict__ raw_out,        // [M, H_v * 128]
    int conv_dim,
    int h_k,
    int h_v,
    int M
#ifdef Q4_JOURNAL
    ,float* saved
#endif
) {
    const int h_idx = blockIdx.x;       // 0..31
    const int col_grp = blockIdx.y;     // 0..7 (16 cols each)
    const int col_local = threadIdx.x >> 3; // 0..15
    const int lane_in_col = threadIdx.x & 7; // 0..7 (16 rows per lane!)
    const int col = col_grp * 16 + col_local;

    const int iq1 = h_idx % h_k; // CRITICAL reference rule: h_idx % H_k!
    const int key_dim = h_k * 128;
    const float scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    float* head_state = ssm_state + (size_t(h_idx) * 128 + col) * 128;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = head_state[r * 8 + lane_in_col];
    }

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
#ifdef QWEN_PREFIX_STATE
        // One row per position: raw convolution input, normalized K, decay, delta.
        // Save the exact rounded multipliers of the recurrent FMA, never invert decay.
        float* rec = journal + size_t(t)*(conv_dim + key_dim + h_v + h_v*128);
        const int tid = (h_idx*gridDim.y+col_grp)*blockDim.x + threadIdx.x;
        const int nth = gridDim.x*gridDim.y*blockDim.x;
        for (int c=tid;c<conv_dim;c+=nth)
            rec[c]=pre_conv[size_t(t)*conv_dim+c];
        for (int c=tid;c<key_dim;c+=nth)
            rec[conv_dim+c]=row_qkv[key_dim+c];
        if (!lane_in_col) {
            if (!col) rec[conv_dim+key_dim+h_idx]=g_val;
            rec[conv_dim+key_dim+h_v+h_idx*128+col]=delta_col;
        }
#endif

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(g_val, s_reg[r], k_reg[r] * delta_col);
            out_part = fmaf(s_reg[r], q_reg[r], out_part);
        }
#ifdef Q4_JOURNAL
        if(t+1<M){
            float* dst=saved+size_t(t)*h_v*128*128+(head_state-ssm_state);
            #pragma unroll
            for(int r=0;r<16;r++)dst[r*8+lane_in_col]=s_reg[r];
        }
#endif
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

#ifdef Q4_JOURNAL
// Phase 7-B2: 4-node 2-Branch Tree [0:root, 1:top1, 2:top2, 3:top1_child] GDN state step (0 B extra VRAM).
extern "C" __global__ __launch_bounds__(128) void qwen_gdn_state_step_tree(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float* __restrict__ ssm_state,
    float* __restrict__ raw_out,
    int conv_dim,
    int h_k,
    int h_v,
    float* saved
) {
    const int h_idx = blockIdx.x;
    const int col_grp = blockIdx.y;
    const int col_local = threadIdx.x >> 3;
    const int lane_in_col = threadIdx.x & 7;
    const int col = col_grp * 16 + col_local;
    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const float scale = 0.08838834764831845f;
    const size_t state_off = (size_t(h_idx) * 128 + col) * 128;
    float* head_state = ssm_state + state_off;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = head_state[r * 8 + lane_in_col];
    for (int t = 0; t < 4; ++t) {
        if (t == 2 || t == 3) {
            const float* src = saved + size_t(t - 2) * h_v * 128 * 128 + state_off;
            #pragma unroll
            for (int r = 0; r < 16; ++r) s_reg[r] = src[r * 8 + lane_in_col];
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
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(g_val, s_reg[r], k_reg[r] * delta_col);
            out_part = fmaf(s_reg[r], q_reg[r], out_part);
        }
        if (t < 3) {
            float* dst = saved + size_t(t) * h_v * 128 * 128 + state_off;
            #pragma unroll
            for (int r = 0; r < 16; ++r) dst[r * 8 + lane_in_col] = s_reg[r];
        }
        const float out_col = sub8_reduce_sum(out_part) * scale;
        if (lane_in_col == 0) raw_out[(size_t(t) * h_v + h_idx) * 128 + col] = out_col;
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) head_state[r * 8 + lane_in_col] = s_reg[r];
}
#endif

#ifndef QWEN_PREFIX_STATE
#ifndef Q4_JOURNAL
// Phase 6-A3: 100% bit-exact LDS-staged GDN state recurrence (16x fewer global Q/K loads,
// expf computed once per token instead of 128x). Preserves exact FP32 rounding order.
extern "C" __global__ __launch_bounds__(128) void q4_gdn_state_lds(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float* __restrict__ ssm_state,
    float* __restrict__ raw_out,
    int conv_dim,
    int h_k,
    int h_v,
    int M
) {
    __shared__ float s_k[16][128];
    __shared__ float s_q[16][128];
    __shared__ float s_g[16];
    __shared__ float s_b[16];

    const int h_idx = blockIdx.x;
    const int col_grp = blockIdx.y;
    const int tid = threadIdx.x;
    const int col_local = tid >> 3;
    const int lane_in_col = tid & 7;
    const int col = col_grp * 16 + col_local;

    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const float scale = 0.08838834764831845f;

    float* head_state = ssm_state + (size_t(h_idx) * 128 + col) * 128;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = head_state[r * 8 + lane_in_col];
    }

    const int ld_t = tid >> 5;
    const int ld_d = (tid & 31) * 4;

    for (int t0 = 0; t0 < M; t0 += 16) {
        const int nt = (M - t0) < 16 ? (M - t0) : 16;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int dt = pass * 4 + ld_t;
            if (dt < nt) {
                const float* row_qkv = qkv_conv + size_t(t0 + dt) * conv_dim;
                *reinterpret_cast<float4*>(&s_q[dt][ld_d]) = *reinterpret_cast<const float4*>(row_qkv + iq1 * 128 + ld_d);
                *reinterpret_cast<float4*>(&s_k[dt][ld_d]) = *reinterpret_cast<const float4*>(row_qkv + key_dim + iq1 * 128 + ld_d);
            }
        }
        if (tid < nt) {
            const size_t idx_gb = size_t(t0 + tid) * h_v + h_idx;
            s_g[tid] = expf(g_in[idx_gb]);
            s_b[tid] = beta_in[idx_gb];
        }
        __syncthreads();

        for (int dt = 0; dt < nt; ++dt) {
            const int t = t0 + dt;
            const float g_val = s_g[dt];
            const float beta_val = s_b[dt];
            const float v_col = qkv_conv[size_t(t) * conv_dim + 2 * key_dim + h_idx * 128 + col];
            const float* k_t = s_k[dt];
            const float* q_t = s_q[dt];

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
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        head_state[r * 8 + lane_in_col] = s_reg[r];
    }
}

#ifdef Q4_JOURNAL
// Phase 7-B2: 4-node 2-Branch Tree [0:root, 1:top1, 2:top2, 3:top1_child] GDN state step (0 B extra VRAM).
extern "C" __global__ __launch_bounds__(128) void qwen_gdn_state_step_tree(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    float* __restrict__ ssm_state,
    float* __restrict__ raw_out,
    int conv_dim,
    int h_k,
    int h_v,
    float* saved
) {
    const int h_idx = blockIdx.x;
    const int col_grp = blockIdx.y;
    const int col_local = threadIdx.x >> 3;
    const int lane_in_col = threadIdx.x & 7;
    const int col = col_grp * 16 + col_local;
    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;
    const float scale = 0.08838834764831845f;
    const size_t state_off = (size_t(h_idx) * 128 + col) * 128;
    float* head_state = ssm_state + state_off;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = head_state[r * 8 + lane_in_col];
    for (int t = 0; t < 4; ++t) {
        if (t == 2 || t == 3) {
            const float* src = saved + size_t(t - 2) * h_v * 128 * 128 + state_off;
            #pragma unroll
            for (int r = 0; r < 16; ++r) s_reg[r] = src[r * 8 + lane_in_col];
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
        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(g_val, s_reg[r], k_reg[r] * delta_col);
            out_part = fmaf(s_reg[r], q_reg[r], out_part);
        }
        if (t < 3) {
            float* dst = saved + size_t(t) * h_v * 128 * 128 + state_off;
            #pragma unroll
            for (int r = 0; r < 16; ++r) dst[r * 8 + lane_in_col] = s_reg[r];
        }
        const float out_col = sub8_reduce_sum(out_part) * scale;
        if (lane_in_col == 0) raw_out[(size_t(t) * h_v + h_idx) * 128 + col] = out_col;
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) head_state[r * 8 + lane_in_col] = s_reg[r];
}
#endif
#endif
#endif

// Epilogue: per-128-dim RMSNorm(ssm_norm) * SiLU(z) + direct Q8ActBlock quantization!
// Grid: (H_v, M) = (32, M), Block: (128, 1)
extern "C" __global__ __launch_bounds__(128) void qwen_gdn_norm_gate_pack(
    const float* __restrict__ raw_in,    // [M, H_v * 128]
    const float* __restrict__ z_in,      // [M, H_v * 128]
    const float* __restrict__ ssm_norm,  // [128]
    Q8ActBlock* __restrict__ q8_out,     // [M, H_v * 4]
    int h_v,
    float eps
#ifdef QWEN_TRACE_GDN
    , float* __restrict__ trace
#endif
) {
    __shared__ float warp_sq[4];
    __shared__ float normed[128];
    const int h = blockIdx.x;
    const int token = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t base = (size_t(token) * h_v + h) * 128;
    const float v = raw_in[base + tid];
#ifdef QWEN_GDN_MMVF
    normed[tid] = v;
    __syncthreads();
    float sq = 0;
    if (!warp) {
        const float* p = normed + 4*lane;
        sq = fmaf(p[0],p[0],p[1]*p[1]);
        sq = fmaf(p[2],p[2],sq);
        sq = wave_reduce_sum(fmaf(p[3],p[3],sq));
    }
#else
    float sq = wave_reduce_sum(v * v);
#endif
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 4) ? warp_sq[lane] : 0.0f;
        tot = wave_reduce_sum(tot);
        if (lane == 0) warp_sq[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

#ifdef QWEN4_FORWARD
    const float gated = (v * warp_sq[0]) * ssm_norm[tid] * sigmoid_f32(z_in[base + tid]);
#else
    const float gated = (v * warp_sq[0]) * ssm_norm[tid] * silu_f32(z_in[base + tid]);
#endif
#ifdef QWEN_TRACE_GDN
    const size_t i = (base + tid) * 4;
    trace[i] = warp_sq[0];
    trace[i+1] = (v * warp_sq[0]) * ssm_norm[tid];
    trace[i+2] = silu_f32(z_in[base + tid]);
    trace[i+3] = gated;
#endif
    normed[tid] = gated;
    __syncthreads();

    // First 32 threads (4 blocks x 8 lanes) pack normed[0..127] into 4 Q8ActBlocks!
    if (tid < 32) {
        const int b_local = tid >> 3; // 0..3
        const int sub_lane = tid & 7; // 0..7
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
        if (sub_lane == 0) {
            set_q8_meta(dst, d, s4);
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Gated Full GQA Attention Kernels (10 layers in Qwen3.6-35B-A3B)
// -----------------------------------------------------------------------------

// Fused Q+Gate [q_gate_dim=8192] + K [kv_dim=512] + V [kv_dim=512] Q8_0 projections!
// Grid: ((q_gate_dim + 2*kv_dim + 15)/16, M), Block: (128, 1), Dynamic LDS: n_blks32 * 40 bytes
extern "C" __global__ __launch_bounds__(128) void qwen_gqa_qkv_proj(
    const uint8_t* __restrict__ w_q, // Q8_0 [n_embd, q_gate_dim]
    const uint8_t* __restrict__ w_k, // Q8_0 [n_embd, kv_dim]
    const uint8_t* __restrict__ w_v, // Q8_0 [n_embd, kv_dim]
    const Q8ActBlock* __restrict__ x_q8_in,
    float* __restrict__ qg_out,      // [M, q_gate_dim]
    float* __restrict__ k_out,       // [M, kv_dim]
    float* __restrict__ v_out,       // [M, kv_dim]
    int n_embd,
    int q_gate_dim,
    int kv_dim
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    const int token = blockIdx.y;
    const int n_blks32 = n_embd >> 5;

    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8_in + size_t(token) * n_blks32);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_lds);
    for (int i = threadIdx.x; i < n_blks32 * 10; i += 128) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    const int sub_lane = threadIdx.x & 7;
    if (row < q_gate_dim) {
        float sum = dot_row_q8_0(w_q + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
        if (sub_lane == 0) qg_out[size_t(token) * q_gate_dim + row] = sum;
    } else if (row < q_gate_dim + kv_dim) {
        const int kr = row - q_gate_dim;
        float sum = dot_row_q8_0(w_k + size_t(kr) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
        if (sub_lane == 0) k_out[size_t(token) * kv_dim + kr] = sum;
    } else if (row < q_gate_dim + 2 * kv_dim) {
        const int vr = row - q_gate_dim - kv_dim;
        float sum = dot_row_q8_0(w_v + size_t(vr) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
        if (sub_lane == 0) v_out[size_t(token) * kv_dim + vr] = sum;
    }
}

// De-interleave Q+Gate, apply 256-dim Q/K RMSNorm, apply 64-dim NeoX RoPE, and store FP16 K/V cache!
// Grid: (n_head + n_head_kv, M) = (18, M), Block: (256, 1) (assumes head_dim == 256)
extern "C" __global__ __launch_bounds__(256) void qwen_gqa_qknorm_rope_kv(
    const float* __restrict__ qg_in,      // [M, n_head * 512]
    const float* __restrict__ k_in,       // [M, n_head_kv * 256]
    const float* __restrict__ v_in,       // [M, n_head_kv * 256]
    const float* __restrict__ q_norm_w,   // [256]
    const float* __restrict__ k_norm_w,   // [256]
    const int* __restrict__ d_pos,        // device base position (*d_pos + token)
    float* __restrict__ q_out,            // [M, n_head * 256]
    float* __restrict__ gate_out,         // [M, n_head * 256]
    __half* __restrict__ k_cache,         // [max_ctx, n_head_kv * 256]
    __half* __restrict__ v_cache,         // [max_ctx, n_head_kv * 256]
    int n_head,
    int n_head_kv,
    int rope_dim,     // 64
    float freq_base,  // 10000000.0f
    float eps
) {
    __shared__ float warp_sq[8];
    __shared__ float vec[256];

    const int idx = blockIdx.x;
    const int token = blockIdx.y;
    const int d = threadIdx.x; // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;
    const int pos = d_pos[0] + token;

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
        v_cache[(size_t(pos) * n_head_kv + kv_h) * 256 + d] = __float2half(vv);
    }

#ifdef QWEN_GQA_ORDER
    vec[d] = raw_val;
    __syncthreads();
    float sq = 0;
    if (d < blockDim.x / 4) {
        const float* p = vec + 4*d;
        sq = fmaf(p[0], p[0], p[1]*p[1]);
        sq = fmaf(p[2], p[2], sq);
        sq = fmaf(p[3], p[3], sq);
    }
    sq = wave_reduce_sum(sq);
#else
    float sq = wave_reduce_sum(raw_val * raw_val);
#endif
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

    const int half_rope = rope_dim >> 1; // 32
#ifdef QWEN4_FORWARD
    // Match the paired M-RoPE write to the FP16 KV cache.
    if (!is_q && d < rope_dim) {
        if (d < half_rope) {
            const float angle = float(pos) * powf(freq_base, float(d));
            const float c = cosf(angle), s = sinf(angle);
            const float x = vec[d], y = vec[d + half_rope];
            __half* dst=k_cache+(size_t(pos)*n_head_kv+idx-n_head)*blockDim.x;
            dst[d]=static_cast<__half>(x*c-y*s);
            // gfx1100: low contracts directly to FP16, high rounds to FP32
            // before the store. Both paths matter at half-way values.
            volatile float high=x*s+y*c;
            dst[d+half_rope]=__float2half(high);
        }
        return;
    }
#endif
    float out_val = vec[d];
    if (d < half_rope) {
#ifdef QWEN_GQA_ORDER
        const float theta = float(pos) * powf(freq_base, float(d));
#else
        const float theta = float(pos) * powf(freq_base, -2.0f * float(d) / float(rope_dim));
#endif
        const float c = cosf(theta);
        const float s = sinf(theta);
        out_val = vec[d] * c - vec[d + half_rope] * s;
    } else if (d < rope_dim) {
        const int k = d - half_rope;
#ifdef QWEN_GQA_ORDER
        const float theta = float(pos) * powf(freq_base, float(k));
#else
        const float theta = float(pos) * powf(freq_base, -2.0f * float(k) / float(rope_dim));
#endif
        const float c = cosf(theta);
        const float s = sinf(theta);
        out_val = vec[k] * s + vec[d] * c;
    }

    if (is_q) {
        q_out[(size_t(token) * n_head + idx) * 256 + d] = out_val;
    } else {
        const int kv_h = idx - n_head;
        k_cache[(size_t(pos) * n_head_kv + kv_h) * 256 + d] = __float2half(out_val);
    }
}

#ifdef Q4_JOURNAL
// Phase 7-B2: 4-node 2-Branch Tree QK-norm + M-RoPE + KV write.
// Writes KV to distinct slots [pos, pos+1, pos+2, pos+3] while applying RoPE at [pos, pos+1, pos+1, pos+2].
extern "C" __global__ __launch_bounds__(256) void qwen_gqa_qknorm_rope_kv_tree(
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
    float eps
) {
    __shared__ float warp_sq[8];
    __shared__ float vec[256];
    const int idx = blockIdx.x;
    const int token = blockIdx.y;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const int kv_slot = d_pos[0] + token;
    const int rope_pos = d_pos[0] + (token == 0 ? 0 : (token <= 2 ? 1 : 2));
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
        v_cache[(size_t(kv_slot) * n_head_kv + kv_h) * 256 + d] = __float2half(vv);
    }
#ifdef QWEN_GQA_ORDER
    vec[d] = raw_val;
    __syncthreads();
    float sq = 0;
    if (d < blockDim.x / 4) {
        const float* p = vec + 4 * d;
        sq = fmaf(p[0], p[0], p[1] * p[1]);
        sq = fmaf(p[2], p[2], sq);
        sq = fmaf(p[3], p[3], sq);
    }
    sq = wave_reduce_sum(sq);
#else
    float sq = wave_reduce_sum(raw_val * raw_val);
#endif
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
#ifdef QWEN4_FORWARD
    if (!is_q && d < rope_dim) {
        if (d < half_rope) {
            const float angle = float(rope_pos) * powf(freq_base, float(d));
            const float c = cosf(angle), s = sinf(angle);
            const float x = vec[d], y = vec[d + half_rope];
            __half* dst = k_cache + (size_t(kv_slot) * n_head_kv + idx - n_head) * blockDim.x;
            dst[d] = static_cast<__half>(x * c - y * s);
            volatile float high = x * s + y * c;
            dst[d + half_rope] = __float2half(high);
        }
        return;
    }
#endif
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
        k_cache[(size_t(kv_slot) * n_head_kv + kv_h) * 256 + d] = __float2half(out_val);
    }
}
#endif

// Split-KV GQA: grid (n_head, num_splits, M). Each query sees only its causal prefix.
// Online softmax within each split -> writes partial (max, lse_sum, acc[256]).
extern "C" __global__ __launch_bounds__(128) void qwen_gqa_decode_split(
    const float* __restrict__ q_in,       // [n_head * 256]
    const __half* __restrict__ k_cache,   // [max_ctx, n_head_kv * 256]
    const __half* __restrict__ v_cache,   // [max_ctx, n_head_kv * 256]
    const int* __restrict__ d_pos,        // current pos (attends to 0..=*d_pos)
    float* __restrict__ split_meta,       // [n_head, 16, 2] (m_i, l_i)
    float* __restrict__ split_acc,        // [n_head, 16, 256]
    int n_head,
    int n_head_kv,
    float scale
) {
    __shared__ float q_lds[256];
    const int token = blockIdx.z;
    const int qh = token * n_head + blockIdx.x;
    const int split = blockIdx.y;
    const int num_splits = gridDim.y;
    const int kvh = blockIdx.x / (n_head / n_head_kv);
    const int kv_stride = n_head_kv * 256;

    const int tid = threadIdx.x; // 0..127 (4 waves of 32)
    const int warp = tid >> 5;   // 0..3 (4 tokens processed in parallel per step!)
    const int lane = tid & 31;   // 0..31 (8 dims per lane: lane*8 .. lane*8+7)

    q_lds[tid] = q_in[qh * 256 + tid] * scale;
    q_lds[tid + 128] = q_in[qh * 256 + tid + 128] * scale;
    __syncthreads();

    const int seq_len = d_pos[0] + token + 1;
    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int t_start = split * chunk;
    const int t_end = min(seq_len, t_start + chunk);

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int d0 = lane * 8;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = q_lds[d0 + j];

    for (int t = t_start + warp; t < t_end; t += 4) {
        const __half* kp = k_cache + size_t(t) * kv_stride + kvh * 256 + d0;
        const __half* vp = v_cache + size_t(t) * kv_stride + kvh * 256 + d0;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = fmaf(q_reg[j], __half2float(kp[j]), dot);
        }
        dot = wave_reduce_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = acc[j] * alpha + p * __half2float(vp[j]);
        }
    }

    // Merge the 4 warps inside this split via LDS
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][256];
    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm_acc[warp][d0 + j] = acc[j];
    }
    __syncthreads();

    float m_tot = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) m_tot = fmaxf(m_tot, sm_m[w]);

    float l_tot = 0.0f;
    float w_scale[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        w_scale[w] = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_tot);
        l_tot += sm_l[w] * w_scale[w];
    }

    const size_t meta_idx = (size_t(qh) * num_splits + split) * 2;
    if (tid == 0) {
        split_meta[meta_idx + 0] = m_tot;
        split_meta[meta_idx + 1] = l_tot;
    }
    float* dst = split_acc + (size_t(qh) * num_splits + split) * 256;
    for (int d = tid; d < 256; d += 128) {
        dst[d] = sm_acc[0][d] * w_scale[0] + sm_acc[1][d] * w_scale[1]
               + sm_acc[2][d] * w_scale[2] + sm_acc[3][d] * w_scale[3];
    }
}

// Combine 16 Split-KV partitions, multiply by sigmoid(gate), and pack directly into Q8ActBlock!
// Grid: (n_head, 1, M), Block: (256, 1)
__device__ static __forceinline__ void pack_gqa_head(
    const float* out_head, Q8ActBlock* q8_out, int qh, int d, int dim) {
    if (d < dim / 4) {
        const int b_local = d >> 3; // 0..7
        const int sub_lane = d & 7; // 0..7
        const int off = b_local * 32 + sub_lane * 4;
        const float v0 = out_head[off + 0];
        const float v1 = out_head[off + 1];
        const float v2 = out_head[off + 2];
        const float v3 = out_head[off + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sc = amax / 127.0f;
        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int s4 = 0;
        const int32_t packed = pack_s8x4(v0, v1, v2, v3, sc, inv_sc, s4);
        s4 += __shfl_xor(s4, 4, 32);
        s4 += __shfl_xor(s4, 2, 32);
        s4 += __shfl_xor(s4, 1, 32);
        Q8ActBlock& dst = q8_out[qh * (dim / 32) + b_local];
        dst.qs[sub_lane] = packed;
        if (sub_lane == 0) {
            set_q8_meta(dst, sc, s4);
        }
    }
}

#ifdef QWEN_GQA_TREE
__device__ static __forceinline__ void tree_softmax(
    float* scores, float* shared, int n, int dim, int d, int lane) {
    const int nw = dim/32;
    float peak = -INFINITY;
    for (int t=d; t<n; t+=dim) peak = fmaxf(peak, scores[t]);
    for (int mask=16; mask; mask>>=1) peak=fmaxf(peak,__shfl_xor(peak,mask,32));
    if (!lane) shared[d/32]=peak;
    __syncthreads();
    peak = lane<nw ? shared[lane] : -INFINITY;
    for (int mask=16; mask; mask>>=1) peak=fmaxf(peak,__shfl_xor(peak,mask,32));
    __syncthreads();
#ifdef QWEN4_FORWARD
    // Reproduce the reduction tree for the padded GGML KV length.
    const int logical = n <= 256 ? 256 : n <= 512 ? 512 : 1024;
    for (int i=d;i<logical;i+=dim) {
        float sum=0;
        for(int t=i;t<n;t+=logical){
            scores[t]=expf(scores[t]-peak);
            sum+=scores[t];
        }
        sum=wave_reduce_sum(sum);
        if(!lane) shared[i/32]=sum;
    }
    __syncthreads();
    float inv=1.f/wave_reduce_sum(lane<logical/32?shared[lane]:0.f);
    for(int t=d;t<n;t+=dim) scores[t]=scores[t]*inv;
    __syncthreads();
    // Store FP32 before rounding the probability to half, including ties.
    for(int t=d;t<n;t+=dim) scores[t]=__half2float(__float2half(scores[t]));
#else
    float sum = 0;
    for (int t=d; t<n; t+=dim) {
        scores[t]=expf(scores[t]-peak);
        sum += scores[t];
    }
    sum=wave_reduce_sum(sum);
    if (!lane) shared[d/32]=sum;
    __syncthreads();
    float inv = 1.0f / wave_reduce_sum(lane<nw ? shared[lane] : 0.0f);
    for (int t=d; t<n; t+=dim) scores[t]=__half2float(__float2half(scores[t]*inv));
#endif
    __syncthreads();
}
#endif

#ifdef QWEN_GQA_PARALLEL
// Grid (partitions, heads, tokens), one score per workgroup iteration. Preserve
// the adjacent float2 dot, wave sum and cross-wave XOR tree of gqa_half_v.
extern "C" __global__ void qwen_gqa_scores(
    const float* q, const __half* k, const int* pos, float* scores,
    int kv_heads, int dim, int capacity, float scale) {
    __shared__ float partial[32];
    const int h = blockIdx.z*gridDim.y + blockIdx.y, kvh = blockIdx.y / (gridDim.y / kv_heads);
    const int d = threadIdx.x, lane = d & 31;
    const int j = 2*d;
    const int n = *pos + blockIdx.z + 1;
    const float a = q[h*dim+j], b = q[h*dim+j+1];
    for (int t = blockIdx.x; t < n; t += gridDim.x) {
        const int off = (t*kv_heads+kvh)*dim+j;
        float v = fmaf(b, __half2float(k[off+1]), a*__half2float(k[off]));
        v = wave_reduce_sum(v);
        if (!lane) partial[d/32] = v;
        __syncthreads();
        if (d < 32) {
            const float total = wave_reduce_sum(lane < blockDim.x/32 ? partial[lane] : 0.0f);
            if (!lane) scores[h*capacity+t] = total*scale;
        }
        __syncthreads();
    }
}

extern "C" __global__ void qwen_gqa_probs(float* buf, const int* pos, int capacity) {
    __shared__ float shared[32];
    const int dim = blockDim.x, d = threadIdx.x, lane = d & 31;
    const int n = *pos+blockIdx.z+1;
    float* scores = buf + (blockIdx.z*gridDim.x + blockIdx.x)*capacity;
    tree_softmax(scores, shared, n, dim, d, lane);
}

// Grid (Q8 blocks, heads, tokens). Each wave handles four adjacent output
// components. The token pair assigned to each lane is unchanged.
extern "C" __global__ void qwen_gqa_values(
    const float* probs, const float* gate, const __half* v, const int* pos,
    Q8ActBlock* output, int kv_heads, int dim, int capacity) {
    __shared__ float row[32];
    const int h = blockIdx.z*gridDim.y + blockIdx.y, kvh = blockIdx.y / (gridDim.y / kv_heads);
    const int d = threadIdx.x, lane = d & 31, j = 4*(d >> 5);
    const int first = 32*blockIdx.x+j, n = *pos+blockIdx.z+1;
    const int stride = kv_heads*dim;
    const float* p = probs + h*capacity;
    float sums[4] = {};
    for (int t=2*lane; t<n; t+=64) {
        const int off = t*stride+kvh*dim+first;
        #pragma unroll
        for (int r=0; r<4; ++r) {
            float pair = __half2float(__float2half(__half2float(v[off+r])*p[t]));
            if (t+1<n) pair += __half2float(__float2half(__half2float(v[off+stride+r])*p[t+1]));
            sums[r] += pair;
        }
    }
    #pragma unroll
    for (int r=0; r<4; ++r) {
        const float acc = wave_reduce_sum(sums[r]);
        if (!lane) row[j+r] = acc*sigmoid_f32(gate[h*dim+first+r]);
    }
    __syncthreads();
    pack_gqa_head(row, output, h*gridDim.x + blockIdx.x, d, 32);
}
#endif

#ifdef QWEN_GQA_HALF_V
// One wave per score. Keep the normalized probability and its product
// with the cached V rounded to binary16, then accumulate in float.
extern "C" __global__ void qwen_gqa_half_v(
    const float* q, const float* gate, const __half* k, const __half* v,
    const int* pos, Q8ActBlock* output, int heads, int kv_heads, float scale) {
    extern __shared__ float shared[];
    const int dim = blockDim.x;
    const int d = threadIdx.x, lane = d & 31;
    const int n = *pos + blockIdx.y + 1;
    const int qh = blockIdx.y * heads + blockIdx.x;
    const int kvh = blockIdx.x / (heads / kv_heads);
    float* scores = shared + dim;
#ifdef QWEN_GQA_ORDER
    // One thread per adjacent pair, then reduce wave sums in XOR order.
    const int pairs = dim/2;
    const int waves = pairs/32;
    for (int t = d / pairs; t < n + (n & 1); t += 2) {
        const int j = (d % pairs)*2;
        float dot = 0;
        if (t < n) {
            const int base = (t*kv_heads + kvh)*dim + j;
            dot = fmaf(q[qh*dim+j+1], __half2float(k[base+1]), q[qh*dim+j]*__half2float(k[base]));
        }
        dot = wave_reduce_sum(dot);
        if (!lane) shared[d/32] = dot;
        __syncthreads();
        if (d % pairs < 32) {
            const int w = d/32;
            float total = wave_reduce_sum(lane < waves ? shared[w+lane] : 0.0f);
            if (!lane && t < n) scores[t] = total * scale;
        }
        __syncthreads();
    }
#else
    for (int t = d / 32; t < n; t += dim / 32) {
        float dot = 0;
        for (int j = lane * (dim/32); j < (lane+1) * (dim/32); ++j)
            dot = fmaf(q[qh*dim+j] * scale, __half2float(k[(t*kv_heads+kvh)*dim+j]), dot);
        dot = wave_reduce_sum(dot);
        if (!lane) scores[t] = dot;
    }
#endif
    __syncthreads();
#ifdef QWEN_GQA_TREE
    tree_softmax(scores, shared, n, dim, d, lane);
#ifdef QWEN4_FORWARD
    // MMVF accumulates two independent FP16 lanes per logical thread.
    // With more than 512 KV slots a lane receives multiple fused products.
    const int padded=((n+255)/256)*256;
    const int passes=(padded+511)/512;
    const int value_waves=(padded+64*passes-1)/(64*passes);
    for(int j=d/32;j<dim;j+=dim/32){
        float partial=0;
        for(int w=0;w<value_waves;++w){
            __half even=__float2half(0.f),odd=even;
            for(int t=2*(32*w+lane);t<n;t+=value_waves*64){
                const int off=(t*kv_heads+kvh)*dim+j;
                even=__hfma(v[off],__float2half(scores[t]),even);
                if(t+1<n)odd=__hfma(v[off+kv_heads*dim],__float2half(scores[t+1]),odd);
            }
            float pair=wave_reduce_sum(__half2float(even)+__half2float(odd));
            if(lane==w)partial=pair;
        }
        float acc=wave_reduce_sum(partial);
        if(!lane)shared[j]=acc*sigmoid_f32(gate[qh*dim+j]);
    }
#else
    // One wave per output component. Sum adjacent rounded products first.
    for (int j=d/32; j<dim; j+=dim/32) {
        float acc=0;
        for (int t=2*lane; t<n; t+=64) {
            int off=(t*kv_heads+kvh)*dim+j;
            float pair=__half2float(__float2half(__half2float(v[off])*scores[t]));
            if (t+1<n) pair+=__half2float(__float2half(__half2float(v[off+kv_heads*dim])*scores[t+1]));
            acc+=pair;
        }
        acc=wave_reduce_sum(acc);
        if (!lane) shared[j]=acc*sigmoid_f32(gate[qh*dim+j]);
    }
#endif
#else
    if (d == 0) {
        float mx = -INFINITY, sum = 0;
        for (int t = 0; t < n; ++t) mx = fmaxf(mx, scores[t]);
        for (int t = 0; t < n; ++t) sum += (scores[t] = expf(scores[t]-mx));
        for (int t = 0; t < n; ++t) scores[t] = __half2float(__float2half(scores[t]/sum));
    }
    __syncthreads();
    float acc = 0;
    for (int t = 0; t < n; ++t) {
        float value = __half2float(v[(t*kv_heads+kvh)*dim+d]);
        acc += __half2float(__float2half(value * scores[t]));
    }
    shared[d] = acc * sigmoid_f32(gate[qh*dim+d]);
#endif
    __syncthreads();
    pack_gqa_head(shared, output, qh, d, dim);
}
#endif

extern "C" __global__ __launch_bounds__(256) void qwen_gqa_decode_combine_gate_pack(
    const float* __restrict__ split_meta, // [n_head, num_splits, 2]
    const float* __restrict__ split_acc,  // [n_head, num_splits, 256]
    const float* __restrict__ gate_in,    // [n_head * 256]
    Q8ActBlock* __restrict__ q8_out,      // [n_head * 8]
    int num_splits
) {
    __shared__ float out_head[256];
    const int qh = blockIdx.z * gridDim.x + blockIdx.x;
    const int d = threadIdx.x; // 0..255

    const float* meta = split_meta + size_t(qh) * num_splits * 2;
    const float* accs = split_acc + size_t(qh) * num_splits * 256;

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, meta[s * 2 + 0]);
    }
    float l_sum = 0.0f;
    float num = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = meta[s * 2 + 0];
        if (ms == -INFINITY) continue;
        const float ws = expf(ms - m_max);
        l_sum += meta[s * 2 + 1] * ws;
        num += accs[s * 256 + d] * ws;
    }
    const float attn_val = (l_sum > 0.0f) ? (num / l_sum) : 0.0f;
    out_head[d] = attn_val * sigmoid_f32(gate_in[qh * 256 + d]);
    __syncthreads();

    pack_gqa_head(out_head, q8_out, qh, d, blockDim.x);
}

//Causal GQA Prefill Attention + Gate + Q8ActBlock Pack: Grid = (n_head, M), Block = (128, 1)
extern "C" __global__ __launch_bounds__(128) void qwen_gqa_prefill_attn_gate_pack(
    const float* __restrict__ q_in,     // [M, n_head * 256]
    const float* __restrict__ gate_in,  // [M, n_head * 256]
    const __half* __restrict__ k_cache, // [max_ctx, n_head_kv * 256]
    const __half* __restrict__ v_cache, // [max_ctx, n_head_kv * 256]
    const int* __restrict__ d_pos,      // base pos of token 0 in batch
    Q8ActBlock* __restrict__ q8_out,    // [M, n_head * 8]
    int n_head,
    int n_head_kv,
    float scale
) {
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][256];
    __shared__ float out_head[256];

    const int qh = blockIdx.x;
    const int token = blockIdx.y;
    const int kvh = qh / (n_head / n_head_kv);
    const int kv_stride = n_head_kv * 256;
    const int seq_len = d_pos[0] + token + 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 8;

    const float* qp = q_in + (size_t(token) * n_head + qh) * 256 + d0;
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) q_reg[j] = qp[j] * scale;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = warp; t < seq_len; t += 4) {
        const __half* kp = k_cache + size_t(t) * kv_stride + kvh * 256 + d0;
        const __half* vp = v_cache + size_t(t) * kv_stride + kvh * 256 + d0;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(q_reg[j], __half2float(kp[j]), dot);
        dot = wave_reduce_sum(dot);

        const float m_new = fmaxf(m_w, dot);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * __half2float(vp[j]);
    }

    if (lane == 0) { sm_m[warp] = m_w; sm_l[warp] = l_w; }
    #pragma unroll
    for (int j = 0; j < 8; ++j) sm_acc[warp][d0 + j] = acc[j];
    __syncthreads();

    float m_tot = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) m_tot = fmaxf(m_tot, sm_m[w]);
    float l_tot = 0.0f;
    float ws[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        ws[w] = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_tot);
        l_tot += sm_l[w] * ws[w];
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float* gp = gate_in + (size_t(token) * n_head + qh) * 256;
    for (int d = tid; d < 256; d += 128) {
        float val = (sm_acc[0][d] * ws[0] + sm_acc[1][d] * ws[1]
                   + sm_acc[2][d] * ws[2] + sm_acc[3][d] * ws[3]) * inv_l;
        out_head[d] = val * sigmoid_f32(gp[d]);
    }
    __syncthreads();

    if (tid < 64) {
        const int b_local = tid >> 3;
        const int sub_lane = tid & 7;
        const int off = b_local * 32 + sub_lane * 4;
        const float v0 = out_head[off + 0], v1 = out_head[off + 1], v2 = out_head[off + 2], v3 = out_head[off + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sc = amax / 127.0f;
        const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int s4 = 0;
        const int32_t packed = pack_s8x4(v0, v1, v2, v3, sc, inv_sc, s4);
        s4 += __shfl_xor(s4, 4, 32);
        s4 += __shfl_xor(s4, 2, 32);
        s4 += __shfl_xor(s4, 1, 32);
        Q8ActBlock& dst = q8_out[(size_t(token) * n_head + qh) * 8 + b_local];
        dst.qs[sub_lane] = packed;
        if (sub_lane == 0) { set_q8_meta(dst, sc, s4); }
    }
}

// -----------------------------------------------------------------------------
// 6. MoE Router (256 experts + Shared Expert gate) & Fused 9-Expert FFN
// -----------------------------------------------------------------------------

// Grid: ((n_expert + 1 + 3)/4, M) = (65, M), Block: (128, 1) (4 waves = 4 rows/WG)
extern "C" __global__ __launch_bounds__(128) void qwen_moe_router_scores(
    const float* __restrict__ w_router,    // F32 [n_embd, n_expert]
    const float* __restrict__ w_shexp_gate,// F32 [n_embd]
    const float* __restrict__ x_norm_in,   // F32 [M, n_embd]
    float* __restrict__ scores_out,        // F32 [M, n_expert + 1]
    int n_embd,
    int n_expert
) {
    const int token = blockIdx.y;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row > n_expert) return;
    const int lane = threadIdx.x & 31;

    const float* x = x_norm_in + size_t(token) * n_embd;
    const float* wr = (row < n_expert) ? (w_router + size_t(row) * n_embd) : w_shexp_gate;

#ifdef QWEN_ROUTER_MMVF
    const float acc = dot_mmvf(x, wr, n_embd, lane);
#else
    float acc = 0.0f;
    for (int c = lane * 4; c < n_embd; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x + c);
        const float4 wv = *reinterpret_cast<const float4*>(wr + c);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    acc = wave_reduce_sum(acc);
#endif
    if (lane == 0) {
        scores_out[size_t(token) * (n_expert + 1) + row] = acc;
    }
}

// Softmax over 256 experts, select exact top-8, normalize top-8 weights to sum=1,
// and compute shared expert sigmoid gate as weight[8]!
// Grid: (M, 1), Block: (256, 1) (assumes n_expert == 256, top_k == 8)
extern "C" __global__ __launch_bounds__(256) void qwen_moe_top8_select(
    const float* __restrict__ scores_in, // [M, 257]
    int* __restrict__ top_ids_out,       // [M, 8]
    float* __restrict__ weights_out,     // [M, 9] (0..7 = normalized top-8, 8 = sigmoid(shexp_gate))
    float expert_scale                   // 1.0f in qwen35moe
) {
    __shared__ float probs[256];
    __shared__ float warp_max[8];
    __shared__ float warp_sum[8];

    const int token = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* sc = scores_in + size_t(token) * 257;
    const float val = sc[tid];

    float m = val;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) m = fmaxf(m, __shfl_xor(m, offset, 32));
    if (lane == 0) warp_max[warp] = m;
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? warp_max[lane] : -INFINITY;
        #pragma unroll
        for (int offset = 4; offset >= 1; offset >>= 1) gm = fmaxf(gm, __shfl_xor(gm, offset, 32));
        if (lane == 0) warp_max[0] = gm;
    }
    __syncthreads();

    const float p = expf(val - warp_max[0]);
#ifdef QWEN_TOPK_WAVE
    // Match the reference warp's strided ownership of expert probabilities.
    probs[tid] = p;
    __syncthreads();
    if (warp == 0) {
        float subtotal = 0.0f;
        for (int i = lane; i < 256; i += 32) subtotal += probs[i];
        const float denom = wave_reduce_sum(subtotal);
        if (lane == 0) warp_sum[0] = 1.0f / denom;
    }
#else
    float s = wave_reduce_sum(p);
    if (lane == 0) warp_sum[warp] = s;
    __syncthreads();

    if (warp == 0) {
        float gs = (lane < 8) ? warp_sum[lane] : 0.0f;
        gs = wave_reduce_sum(gs);
        if (lane == 0) warp_sum[0] = 1.0f / gs;
    }
#endif
    __syncthreads();

    probs[tid] = p * warp_sum[0];
    __syncthreads();

    if (tid == 0) {
        int chosen[8];
        float chosen_p[8];
        float sum_top = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best_p = -1.0f;
            int best_i = 0;
            for (int e = 0; e < 256; ++e) {
                float pe = probs[e];
                if (pe > best_p) {
                    best_p = pe;
                    best_i = e;
                }
            }
            chosen[k] = best_i;
            chosen_p[k] = best_p;
            probs[best_i] = -2.0f; // mark selected
            sum_top += best_p;
        }
#ifdef QWEN_TOPK_WAVE
        // Each probability contributes to its original expert lane, even
        // when several of the selected experts belong to the same lane.
        float sums[32] = {};
        for (int k = 0; k < 8; ++k) sums[chosen[k] & 31] += chosen_p[k];
        for (int stride = 16; stride; stride >>= 1) {
            for (int i = 0; i < stride; ++i) sums[i] += sums[i+stride];
        }
        sum_top = sums[0];
#elif defined(QWEN_TOPK_RANK)
        // Separate SUM_ROWS receives the eight gathered probabilities in rank order.
        const float even = (chosen_p[0]+chosen_p[4]) + (chosen_p[2]+chosen_p[6]);
        const float odd = (chosen_p[1]+chosen_p[5]) + (chosen_p[3]+chosen_p[7]);
        sum_top = even + odd;
#endif
#ifndef QWEN_TOPK_DIV
        const float inv_top = (sum_top > 0.0f) ? (expert_scale / sum_top) : 0.0f;
#endif
        int* dst_ids = top_ids_out + size_t(token) * 8;
        float* dst_w = weights_out + size_t(token) * 9;
        for (int k = 0; k < 8; ++k) {
            dst_ids[k] = chosen[k];
#ifdef QWEN_TOPK_DIV
            dst_w[k] = sum_top > 0.0f ? __fdiv_rn(chosen_p[k], sum_top) * expert_scale : 0.0f;
#else
            dst_w[k] = chosen_p[k] * inv_top;
#endif
        }
        dst_w[8] = sigmoid_f32(sc[256]);
    }
}

// Compute Gate + Up + SiLU*Up AND pack straight to Q8ActBlock for ALL 8 routed experts + 1 shared expert!
// Grid: (ffn_dim / 32, 9, M) = (16, 9, M), Block: (256, 1) (32 rows per WG, 8 lanes per row!), Dynamic LDS: n_blks32 * 40
#ifdef QWEN_GATE_PAIR
// One wave per expert. Preserve the order of slots within each expert.
// -1 denotes an unpaired slot, -2 a slot written by the earlier partner.
extern "C" __global__ void qwen_pair_slots(const int* ids, int* mates, int count) {
    int pending = -1;
    for (int base=0; base<count; base+=32) {
        const int i = base + threadIdx.x;
        unsigned mask = __ballot(i<count && ids[i]==int(blockIdx.x));
        while (mask) {
            int next = base + __ffs(mask)-1;
            mask &= mask-1;
            if (pending<0) pending = next;
            else {
                if (!threadIdx.x) {
                    mates[pending] = next;
                    mates[next] = -2;
                }
                pending = -1;
            }
        }
    }
    if (!threadIdx.x && pending>=0) mates[pending] = -1;
}

__device__ static __forceinline__ void gate_pair_dot(int fmt, const uint8_t* w,
        size_t row, const Q8ActBlock* x, int cols, int lane, float* out) {
    const int n = cols/256;
    if (fmt==12) dot_k_rows<false,2>(w+row*n*144,x,n,lane,out);
    else dot_k_rows<true,2>(w+row*n*176,x,n,lane,out);
}
#endif
extern "C" __global__ __launch_bounds__(256) void qwen_moe_gate_up_silu_pack(
    const uint8_t* __restrict__ w_gate_exps, // [n_embd, ffn_dim, 256] (Q4_K or Q5_K)
    int gate_fmt,
    const uint8_t* __restrict__ w_up_exps,   // [n_embd, ffn_dim, 256] (Q4_K or Q5_K)
    int up_fmt,
    const uint8_t* __restrict__ w_gate_shexp,// [n_embd, ffn_dim] (Q8_0)
    const uint8_t* __restrict__ w_up_shexp,  // [n_embd, ffn_dim] (Q8_0)
    const Q8ActBlock* __restrict__ x_q8_in,  // [M, n_embd/32]
    const int* __restrict__ top_ids_in,      // [M, 8]
    Q8ActBlock* __restrict__ inter_q8_out,   // [M, 9, ffn_dim/32]
    int n_embd,
    int ffn_dim // 512
#ifdef QWEN_GATE_PAIR
    , const int* mates, int routed
#endif
#ifdef QWEN_TRACE_MOE
    , float* __restrict__ probe
#endif
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    __shared__ float inter_vals[32];

    const int blk32 = blockIdx.x; // 0..15 (32 rows of ffn_dim)
    const int slot = blockIdx.y;  // 0..7 = routed, 8 = shared
    const int token = blockIdx.z;

#ifdef QWEN_GATE_PAIR
    const int mate = slot<routed ? mates[token*routed+slot] : -1;
    if (mate==-2) return;
    const int rows = mate>=0 ? 2 : 1;
#else
    constexpr int routed = 8, rows = 1;
#endif
    const int n_blks32 = n_embd >> 5;
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(x_q8_in + size_t(token) * n_blks32);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_lds);
    for (int i = threadIdx.x; i < n_blks32 * 10; i += 256) {
        dst_u32[i] = src_u32[i];
    }
#ifdef QWEN_GATE_PAIR
    if (rows==2) {
        const auto* second = reinterpret_cast<const uint32_t*>(x_q8_in + size_t(mate/routed)*n_blks32);
        for (int i=threadIdx.x; i<n_blks32*10; i+=256) dst_u32[n_blks32*10+i] = second[i];
    }
#endif
    __syncthreads();

    const int local_row = threadIdx.x >> 3; // 0..31
    const int sub_lane = threadIdx.x & 7;   // 0..7
    const int row = blk32 * 32 + local_row;

#ifdef QWEN_GATE_PAIR
    float gates[2], ups[2];
    if (rows==2) {
        size_t er = size_t(top_ids_in[token*routed+slot])*ffn_dim+row;
        gate_pair_dot(gate_fmt,w_gate_exps,er,x_lds,n_embd,sub_lane,gates);
        gate_pair_dot(up_fmt,w_up_exps,er,x_lds,n_embd,sub_lane,ups);
    }
#else
    float gates[1], ups[1];
#endif
    if (rows==1) {
        if (slot < routed) {
            const int exp_id = top_ids_in[size_t(token) * routed + slot];
            const size_t exp_row = size_t(exp_id) * ffn_dim + row;
            gates[0] = dot_row_any(gate_fmt, w_gate_exps, exp_row, x_lds, n_embd, sub_lane);
            ups[0]   = dot_row_any(up_fmt,   w_up_exps,   exp_row, x_lds, n_embd, sub_lane);
        } else {
            gates[0] = dot_row_q8_0(w_gate_shexp + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
            ups[0]   = dot_row_q8_0(w_up_shexp   + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
        }
    }
    for (int t=0; t<rows; ++t) {
        if (sub_lane == 0) {
#ifdef QWEN_TRACE_MOE
            probe[(slot * ffn_dim + row) * 2] = gates[0];
            probe[(slot * ffn_dim + row) * 2 + 1] = ups[0];
#endif
            inter_vals[local_row] = silu_f32(gates[t]) * ups[t];
        }
        __syncthreads();

        // First 8 threads pack inter_vals[0..31] into 1 Q8ActBlock!
        if (threadIdx.x < 8) {
            const int sl = threadIdx.x;
            const float v0 = inter_vals[sl * 4 + 0];
            const float v1 = inter_vals[sl * 4 + 1];
            const float v2 = inter_vals[sl * 4 + 2];
            const float v3 = inter_vals[sl * 4 + 3];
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
            const int ffn_blks = ffn_dim >> 5;
            size_t dst_slot = size_t(token)*(routed+1)+slot;
#ifdef QWEN_GATE_PAIR
            if (t) dst_slot = mate + mate/routed;
#endif
            Q8ActBlock& dst = inter_q8_out[dst_slot * ffn_blks + blk32];
            dst.qs[sl] = packed;
            if (sl == 0) {
                set_q8_meta(dst, d, s4);
            }
        }
        if (rows==2 && t==0) __syncthreads();
    }
}

// Compute Down projection across all 8 routed experts + 1 shared expert, multiply by weights[0..8],
// sum deterministically in registers, add ffn_residual, and write hidden_out!
// Grid: ((n_embd + 15)/16, M) = (128, M), Block: (128, 1), Dynamic LDS: 9 * (ffn_dim/32) * 40 = 5,760 bytes!
extern "C" __global__ __launch_bounds__(128) void qwen_moe_down_accum_add(
    const uint8_t* __restrict__ w_down_exps, // [ffn_dim, n_embd, 256] (Q5_K or Q6_K)
    int down_fmt,
    const uint8_t* __restrict__ w_down_shexp,// [ffn_dim, n_embd] (Q8_0)
    const Q8ActBlock* __restrict__ inter_q8, // [M, 9, ffn_dim/32]
    const int* __restrict__ top_ids_in,      // [M, 8]
    const float* __restrict__ weights_in,    // [M, 9]
    const float* __restrict__ residual_in,   // [M, n_embd]
    float* __restrict__ hidden_out,          // [M, n_embd]
    int n_embd,
    int ffn_dim // 512
#ifdef QWEN_TRACE_MOE
    , float* __restrict__ probe
#endif
) {
#if defined(QWEN_SEPARATE_MOE_SUM) || defined(QWEN_SEPARATE_SHARED)
#pragma clang fp contract(off)
#endif
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* inter_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);

    const int token = blockIdx.y;
    const int ffn_blks = ffn_dim >> 5; // 16
    const int total_blks = 9 * ffn_blks; // 144 (5,760 B)

    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(inter_q8 + size_t(token) * total_blks);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(inter_lds);
    for (int i = threadIdx.x; i < total_blks * 10; i += 128) {
        dst_u32[i] = src_u32[i];
    }
    __syncthreads();

    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= n_embd) return;
    const int sub_lane = threadIdx.x & 7;

    const int* top_ids = top_ids_in + size_t(token) * 8;
    const float* ws = weights_in + size_t(token) * 9;

    float total = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        const int exp_id = top_ids[slot];
        const size_t exp_row = size_t(exp_id) * n_embd + row;
        const float dval =
#ifdef QWEN_DOWN_Q6
            down_fmt == 14 ? dot_q6_ordered(
                w_down_exps + exp_row * size_t(ffn_dim / 256) * 210,
                inter_lds + slot * ffn_blks, ffn_dim / 256, sub_lane) :
#endif
            dot_row_any(down_fmt, w_down_exps, exp_row, inter_lds + slot * ffn_blks, ffn_dim, sub_lane);
#ifdef QWEN_TRACE_MOE
        if (sub_lane == 0) probe[slot * n_embd + row] = dval;
#endif
#ifdef QWEN_SEPARATE_MOE_SUM
        total += ws[slot] * dval;
#else
        total = fmaf(ws[slot], dval, total);
#endif
    }
    const float sh_val = dot_row_q8_0(w_down_shexp + size_t(row) * ffn_blks * 34, inter_lds + 8 * ffn_blks, ffn_blks, sub_lane);
#ifdef QWEN_TRACE_MOE
    if (sub_lane == 0) probe[8 * n_embd + row] = sh_val;
#endif
#if defined(QWEN_SEPARATE_MOE_SUM) || defined(QWEN_SEPARATE_SHARED)
    total += ws[8] * sh_val;
#else
    total = fmaf(ws[8], sh_val, total);
#endif

    if (sub_lane == 0) {
        const size_t idx = size_t(token) * n_embd + row;
        hidden_out[idx] = total + residual_in[idx];
    }
}

#ifdef QWEN_DOWN_PAIR
__device__ static __forceinline__ void dot_q6_pair(
    const uint8_t* row, const Q8ActBlock* x, int blocks, int lane, float* out) {
    float partial[2][4] = {};
    const int off = (lane & 3) * 2;
    const int group = lane >> 2;
    for (int wave = 0; wave < 2; ++wave) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float local[2] = {};
            const int half_idx = r & 1;
            for (int b = 2*wave + (r >> 1); b < blocks; b += 4) {
                const uint8_t* w = row + size_t(b)*210;
                float pair[2] = {};
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int g = 4*half_idx + group + 2*i;
                    int dot[2] = {};
                    #pragma unroll
                    for (int j = off; j < off+2; ++j) {
                        const uint32_t lo = load_u32_align2(w + 64*half_idx + 32*group + 4*j);
                        const uint32_t hi = load_u32_align2(w + 128 + 32*half_idx + 4*j);
                        const uint32_t q = ((lo >> (4*i)) & 0x0f0f0f0fu)
                            | (((hi >> (2*group + 4*i)) & 0x03030303u) << 4);
                        #pragma unroll
                        for (int t=0; t<2; ++t) {
                            const auto a = x[8*(t*blocks+b)+g].qs[j];
                            dot[t] = __builtin_amdgcn_sudot4(true,q,true,a,dot[t],false);
                            dot[t] = __builtin_amdgcn_sudot4(true,0xe0e0e0e0u,true,a,dot[t],false);
                        }
                    }
                    const int scale = int(int8_t(w[192 + 2*g + off/4]));
                    #pragma unroll
                    for (int t=0; t<2; ++t)
                        pair[t] = fmaf(x[8*(t*blocks+b)+g].d,float(dot[t]*scale),pair[t]);
                }
                #pragma unroll
                for (int t=0; t<2; ++t) local[t] += load_f16_align2(w+208)*pair[t];
            }
            #pragma unroll
            for (int t=0; t<2; ++t) partial[t][r] += local[t];
        }
    }
    out[0] = fold32(partial[0]);
    out[1] = fold32(partial[1]);
}
#endif

#ifdef QWEN_DOWN_PAIR
// Reuse the Gate/Up pairing. Project both inputs before separately folding
// the slots in router order, independent of how the pairs are scheduled.
extern "C" __global__ __launch_bounds__(256) void qwen_down_pair(
        const uint8_t* w, int fmt, const Q8ActBlock* input, const int* ids,
        const int* mates, float* projected, int width, int cols, int routed) {
    const int slot = blockIdx.y;
    const int mate = mates[slot];
    if (mate == -2) return;
    const int nb = cols/32;
    const int words = nb*sizeof(Q8ActBlock)/sizeof(uint32_t);
    extern __shared__ unsigned char smem_raw[];
    auto* x = reinterpret_cast<Q8ActBlock*>(smem_raw);
    auto* dst = reinterpret_cast<uint32_t*>(x);
    for (int t=0; t<(mate<0 ? 1 : 2); ++t) {
        int s = t ? mate : slot;
        const auto* src = reinterpret_cast<const uint32_t*>(input + size_t(s+s/routed)*nb);
        for (int i=threadIdx.x; i<words; i+=blockDim.x) dst[t*words+i] = src[i];
    }
    __syncthreads();
    const int row = blockIdx.x*(blockDim.x/8) + threadIdx.x/8;
    if (row >= width) return;
    const int lane = threadIdx.x & 7;
    const size_t er = size_t(ids[slot])*width+row;
    float v[2];
    if (fmt==14) {
        const auto* wr = w + er*(cols/256)*210;
        if (mate>=0) dot_q6_pair(wr,x,cols/256,lane,v);
        else v[0] = dot_q6_ordered(wr,x,cols/256,lane);
    } else if (mate>=0) gate_pair_dot(fmt,w,er,x,cols,lane,v);
    else v[0] = dot_row_any(fmt,w,er,x,cols,lane);
    if (!lane) {
        projected[size_t(slot)*width+row] = v[0];
        if (mate>=0) projected[size_t(mate)*width+row] = v[1];
    }
}

extern "C" __global__ __launch_bounds__(256) void qwen_down_fold(
        const uint8_t* shared_w, const Q8ActBlock* input, const float* projected,
        const float* weights, const float* residual, float* out,
        int width, int cols, int routed) {
#pragma clang fp contract(off)
    const int token = blockIdx.y;
    const int nb = cols/32;
    const int row = blockIdx.x*(blockDim.x/8) + threadIdx.x/8;
    const int lane = threadIdx.x & 7;
    const size_t base = size_t(token)*(routed+1);
    if (row>=width) return;
    float shared = dot_row_q8_0(shared_w+size_t(row)*nb*34,input+(base+routed)*nb,nb,lane);
    if (!lane) {
        float total = 0;
        for (int s=0; s<routed; ++s)
            total = fmaf(weights[base+s],projected[(size_t(token)*routed+s)*width+row],total);
        total += weights[base+routed]*shared;
        const size_t i = size_t(token)*width+row;
        out[i] = total+residual[i];
    }
}
#endif

#ifdef QWEN_MOE_WAVE1
// Phase 15-C V2: 100% bit-exact LDS-cached + 32-bit unaligned Q8_0/Q6_K +
// parallel-control + parallel-top8 + 96-CU-balanced decode kernels for qwen35moe.
// Zero WMMA, zero VGPR spills, identical IEEE-754 FMA & reduction order to baseline.

__device__ static __forceinline__ void copy_lds_q8(
    void* __restrict__ dst_lds,
    const void* __restrict__ src_glb,
    int n_blks32,
    int tid,
    int block_threads
) {
    const int n_u32 = n_blks32 * 10;
    const int n_u4 = n_u32 >> 2;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_glb);
    uint4* d4 = reinterpret_cast<uint4*>(dst_lds);
    for (int i = tid; i < n_u4; i += block_threads) {
        d4[i] = s4[i];
    }
    const int tail_base = n_u4 << 2;
    if (tail_base < n_u32) {
        const uint32_t* s1 = reinterpret_cast<const uint32_t*>(src_glb);
        uint32_t* d1 = reinterpret_cast<uint32_t*>(dst_lds);
        for (int i = tail_base + tid; i < n_u32; i += block_threads) {
            d1[i] = s1[i];
        }
    }
}

// 100% bit-exact 32-lane coalesced Wave-per-row Q8_0 dot product:
// All 32 lanes read 4 consecutive Q8_0 blocks (136 contiguous bytes) per coalesced Wave32 load
// (unrolled x2 = 272 B in flight), then lanes 0..7 fold b0..b0+7 in exact sequential fmaf order.
__device__ static __forceinline__ float dot_row_q8_0_wave32(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_blks32,
    int lane // 0..31
) {
    const int g = lane >> 3; // 0..3
    const int s = lane & 7;  // 0..7
    float acc = 0.0f;
    int b0 = 0;
    for (; b0 + 8 <= n_blks32; b0 += 8) {
        const int ba = b0 + g;
        const int bb = b0 + 4 + g;
        const uint8_t* blka = w_row + size_t(ba) * 34;
        const uint8_t* blkb = w_row + size_t(bb) * 34;
        const uint32_t w4a = load_u32_unaligned(blka + 2 + s * 4);
        const uint32_t w4b = load_u32_unaligned(blkb + 2 + s * 4);
        const float wda = load_f16_align2(blka);
        const float wdb = load_f16_align2(blkb);

        const float sa0 = wda * x_q8[ba].d;
        const float da0 = float(__builtin_amdgcn_sudot4(true, w4a, true, x_q8[ba].qs[s], 0, false));
        const float sb0 = wdb * x_q8[bb].d;
        const float db0 = float(__builtin_amdgcn_sudot4(true, w4b, true, x_q8[bb].qs[s], 0, false));

        const float sa1 = __shfl_xor(sa0, 8, 32), da1 = __shfl_xor(da0, 8, 32);
        const float sa2 = __shfl_xor(sa0, 16, 32), da2 = __shfl_xor(da0, 16, 32);
        const float sa3 = __shfl_xor(sa1, 16, 32), da3 = __shfl_xor(da1, 16, 32);

        const float sb1 = __shfl_xor(sb0, 8, 32), db1 = __shfl_xor(db0, 8, 32);
        const float sb2 = __shfl_xor(sb0, 16, 32), db2 = __shfl_xor(db0, 16, 32);
        const float sb3 = __shfl_xor(sb1, 16, 32), db3 = __shfl_xor(db1, 16, 32);

        if (g == 0) {
            acc = fmaf(sa0, da0, acc);
            acc = fmaf(sa1, da1, acc);
            acc = fmaf(sa2, da2, acc);
            acc = fmaf(sa3, da3, acc);
            acc = fmaf(sb0, db0, acc);
            acc = fmaf(sb1, db1, acc);
            acc = fmaf(sb2, db2, acc);
            acc = fmaf(sb3, db3, acc);
        }
    }
    for (; b0 + 4 <= n_blks32; b0 += 4) {
        const int ba = b0 + g;
        const uint8_t* blka = w_row + size_t(ba) * 34;
        const uint32_t w4a = load_u32_unaligned(blka + 2 + s * 4);
        const float sa0 = load_f16_align2(blka) * x_q8[ba].d;
        const float da0 = float(__builtin_amdgcn_sudot4(true, w4a, true, x_q8[ba].qs[s], 0, false));
        const float sa1 = __shfl_xor(sa0, 8, 32), da1 = __shfl_xor(da0, 8, 32);
        const float sa2 = __shfl_xor(sa0, 16, 32), da2 = __shfl_xor(da0, 16, 32);
        const float sa3 = __shfl_xor(sa1, 16, 32), da3 = __shfl_xor(da1, 16, 32);
        if (g == 0) {
            acc = fmaf(sa0, da0, acc);
            acc = fmaf(sa1, da1, acc);
            acc = fmaf(sa2, da2, acc);
            acc = fmaf(sa3, da3, acc);
        }
    }
    if (g == 0) {
        for (; b0 < n_blks32; ++b0) {
            const uint8_t* blk = w_row + size_t(b0) * 34;
            const float wd = load_f16_align2(blk);
            const uint32_t w4 = load_u32_unaligned(blk + 2 + s * 4);
            const int dot = __builtin_amdgcn_sudot4(true, w4, true, x_q8[b0].qs[s], 0, false);
            acc = fmaf(wd * x_q8[b0].d, float(dot), acc);
        }
        acc = sub8_reduce_sum(acc);
    }
    return acc;
}

__device__ static __forceinline__ float dot_row_q8_0_fast(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_blks32,
    int sub_lane // 0..7
) {
    float acc = 0.0f;
    const int grp_base = (threadIdx.x & 31) & ~7;
    int b0 = 0;
    for (; b0 + 8 <= n_blks32; b0 += 8) {
        const float wd_lane = load_f16_align2(w_row + size_t(b0 + sub_lane) * 34);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wd = __shfl(wd_lane, grp_base + k, 32);
            const uint32_t w4 = load_u32_unaligned(w_row + size_t(b0 + k) * 34 + 2 + sub_lane * 4);
            const int dot = __builtin_amdgcn_sudot4(true, w4, true, x_q8[b0 + k].qs[sub_lane], 0, false);
            acc = fmaf(wd * x_q8[b0 + k].d, float(dot), acc);
        }
    }
    for (; b0 < n_blks32; ++b0) {
        const uint8_t* blk = w_row + size_t(b0) * 34;
        const float wd = load_f16_align2(blk);
        const uint32_t w4 = load_u32_unaligned(blk + 2 + sub_lane * 4);
        const int dot = __builtin_amdgcn_sudot4(true, w4, true, x_q8[b0].qs[sub_lane], 0, false);
        acc = fmaf(wd * x_q8[b0].d, float(dot), acc);
    }
    return sub8_reduce_sum(acc);
}

__device__ static __forceinline__ float dot_row_q6_k_fast(
    const uint8_t* __restrict__ w_row,
    const Q8ActBlock* __restrict__ x_q8,
    int n_sb256,
    int sub_lane // 0..7
) {
    float acc = 0.0f;
    const int is = (sub_lane >= 4) ? 1 : 0;
    for (int sb = 0; sb < n_sb256; ++sb) {
        const uint8_t* w = w_row + size_t(sb) * 210;
        const float d = load_f16_align2(w + 208);
        const int8_t* sc_all = reinterpret_cast<const int8_t*>(w + 192);
        const Q8ActBlock* xb = x_q8 + sb * 8;

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = w + h * 64;
            const uint8_t* qh = w + 128 + h * 32;
            const int8_t* sc = sc_all + h * 8;

            const uint32_t ql0 = load_u32_unaligned(ql + 0 + sub_lane * 4);
            const uint32_t ql1 = load_u32_unaligned(ql + 32 + sub_lane * 4);
            const uint32_t qh0 = load_u32_unaligned(qh + sub_lane * 4);

            const uint32_t q1 = u6x4_to_s8x4((ql0 & 0x0F0F0F0Fu) | (((qh0 >> 0) & 0x03030303u) << 4));
            const uint32_t q2 = u6x4_to_s8x4((ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4));
            const uint32_t q3 = u6x4_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4));
            const uint32_t q4 = u6x4_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4));

            const int dot0 = __builtin_amdgcn_sudot4(true, q1, true, xb[4 * h + 0].qs[sub_lane], 0, false);
            const int dot1 = __builtin_amdgcn_sudot4(true, q2, true, xb[4 * h + 1].qs[sub_lane], 0, false);
            const int dot2 = __builtin_amdgcn_sudot4(true, q3, true, xb[4 * h + 2].qs[sub_lane], 0, false);
            const int dot3 = __builtin_amdgcn_sudot4(true, q4, true, xb[4 * h + 3].qs[sub_lane], 0, false);

            acc = fmaf(d * float(sc[is + 0]) * xb[4 * h + 0].d, float(dot0), acc);
            acc = fmaf(d * float(sc[is + 2]) * xb[4 * h + 1].d, float(dot1), acc);
            acc = fmaf(d * float(sc[is + 4]) * xb[4 * h + 2].d, float(dot2), acc);
            acc = fmaf(d * float(sc[is + 6]) * xb[4 * h + 3].d, float(dot3), acc);
        }
    }
    return sub8_reduce_sum(acc);
}

__device__ static __forceinline__ float dot_row_any_fast(
    int fmt,
    const uint8_t* __restrict__ w_base,
    size_t row,
    const Q8ActBlock* __restrict__ x_q8,
    int cols,
    int sub_lane
) {
    if (fmt == 8) {
        const int n_blks32 = cols >> 5;
        return dot_row_q8_0_fast(w_base + row * size_t(n_blks32) * 34, x_q8, n_blks32, sub_lane);
    } else if (fmt == 12) {
        const int n_sb = cols >> 8;
        return dot_row_q4_k(w_base + row * size_t(n_sb) * 144, x_q8, n_sb, sub_lane);
    } else if (fmt == 13) {
        const int n_sb = cols >> 8;
        return dot_row_q5_k(w_base + row * size_t(n_sb) * 176, x_q8, n_sb, sub_lane);
    } else if (fmt == 14) {
        const int n_sb = cols >> 8;
        return dot_row_q6_k_fast(w_base + row * size_t(n_sb) * 210, x_q8, n_sb, sub_lane);
    }
    return dot_row_any(fmt, w_base, row, x_q8, cols, sub_lane);
}

// Grid: ((conv_dim + val_dim + 3)/4 + (2*h_v + 3)/4, 1, 1), Block: (128, 1, 1), Dynamic LDS: n_blks32 * 40
extern "C" __global__ __launch_bounds__(128) void qwen_deltanet_in_proj_w1(
    const uint8_t* __restrict__ w_qkv,
    const uint8_t* __restrict__ w_gate,
    const float* __restrict__ w_alpha,
    const float* __restrict__ w_beta,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const Q8ActBlock* __restrict__ x_q8_in,
    const float* __restrict__ x_norm_in,
    float* __restrict__ qkv_out,
    float* __restrict__ z_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int n_embd,
    int conv_dim,
    int val_dim,
    int h_v
) {
    const int q8_wgs = (conv_dim + val_dim + 3) >> 2;
    const int bx = int(blockIdx.x);
    if (bx < q8_wgs) {
        extern __shared__ unsigned char smem_raw[];
        Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
        const int n_blks32 = n_embd >> 5;
        copy_lds_q8(x_lds, x_q8_in, n_blks32, threadIdx.x, 128);
        __syncthreads();

        const int row = bx * 4 + (threadIdx.x >> 5);
        const int lane = threadIdx.x & 31;
        if (row < conv_dim) {
            float sum = dot_row_q8_0_wave32(w_qkv + size_t(row) * n_blks32 * 34, x_lds, n_blks32, lane);
            if (lane == 0) qkv_out[row] = sum;
        } else if (row < conv_dim + val_dim) {
            const int z_row = row - conv_dim;
            float sum = dot_row_q8_0_wave32(w_gate + size_t(z_row) * n_blks32 * 34, x_lds, n_blks32, lane);
            if (lane == 0) z_out[z_row] = sum;
        }
        return;
    }

    // 4 parallel control rows per WG (16 WGs = all 64 alpha/beta rows in 1 wave, zero 2-CU tail).
    const int ctrl_row = (bx - q8_wgs) * 4 + (threadIdx.x >> 5);
    const bool is_beta = ctrl_row >= h_v;
    const int h = is_beta ? (ctrl_row - h_v) : ctrl_row;
    if (h >= h_v) return;
    const int lane = threadIdx.x & 31;
    const float* wr = (is_beta ? w_beta : w_alpha) + size_t(h) * n_embd;
    float acc = 0.0f;
    for (int c = lane * 4; c < n_embd; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x_norm_in + c);
        const float4 wv = *reinterpret_cast<const float4*>(wr + c);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        if (is_beta) {
            beta_out[h] = sigmoid_f32(acc);
        } else {
            g_out[h] = ssm_a[h] * softplus_f32(acc + ssm_dt_bias[h]);
        }
    }
}

// Grid: ((rows + 3)/4, 1, 1) = (512, 1, 1), Block: (128, 1, 1), Dynamic LDS: (cols/32) * 40
extern "C" __global__ __launch_bounds__(128) void qwen_q8_0_proj_w1(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x_q8_in,
    const float* __restrict__ residual_in,
    float* __restrict__ y_out,
    int rows,
    int cols
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    const int n_blks32 = cols >> 5;
    copy_lds_q8(x_lds, x_q8_in, n_blks32, threadIdx.x, 128);
    __syncthreads();

    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    float sum = dot_row_q8_0_wave32(w + size_t(row) * n_blks32 * 34, x_lds, n_blks32, lane);
    if (lane == 0) {
        if (residual_in) sum += residual_in[row];
        y_out[row] = sum;
    }
}

// Grid: ((qgd + 2*kvd + 3)/4, 1, 1) = (2304, 1, 1), Block: (128, 1, 1), Dynamic LDS: n_blks32 * 40
extern "C" __global__ __launch_bounds__(128) void qwen_gqa_qkv_proj_w1(
    const uint8_t* __restrict__ w_q,
    const uint8_t* __restrict__ w_k,
    const uint8_t* __restrict__ w_v,
    const Q8ActBlock* __restrict__ x_q8_in,
    float* __restrict__ qg_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int n_embd,
    int qgd,
    int kvd
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    const int n_blks32 = n_embd >> 5;
    copy_lds_q8(x_lds, x_q8_in, n_blks32, threadIdx.x, 128);
    __syncthreads();

    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row < qgd) {
        float sum = dot_row_q8_0_wave32(w_q + size_t(row) * n_blks32 * 34, x_lds, n_blks32, lane);
        if (lane == 0) qg_out[row] = sum;
    } else if (row < qgd + kvd) {
        const int r = row - qgd;
        float sum = dot_row_q8_0_wave32(w_k + size_t(r) * n_blks32 * 34, x_lds, n_blks32, lane);
        if (lane == 0) k_out[r] = sum;
    } else if (row < qgd + 2 * kvd) {
        const int r = row - qgd - kvd;
        float sum = dot_row_q8_0_wave32(w_v + size_t(r) * n_blks32 * 34, x_lds, n_blks32, lane);
        if (lane == 0) v_out[r] = sum;
    }
}

// Grid: (n_expert + 1, 1, 1) = (257, 1, 1), Block: (32, 1, 1), LDS: 0
extern "C" __global__ __launch_bounds__(32) void qwen_moe_router_scores_w1(
    const float* __restrict__ w_router,
    const float* __restrict__ w_shexp_gate,
    const float* __restrict__ x_norm_in,
    float* __restrict__ scores_out,
    int n_embd,
    int n_expert
) {
    const int row = int(blockIdx.x);
    if (row > n_expert) return;
    const int lane = threadIdx.x & 31;
    const float* wr = (row < n_expert) ? (w_router + size_t(row) * n_embd) : w_shexp_gate;
    float acc = 0.0f;
    for (int c = lane * 4; c < n_embd; c += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x_norm_in + c);
        const float4 wv = *reinterpret_cast<const float4*>(wr + c);
        acc = fmaf(xv.x, wv.x, acc);
        acc = fmaf(xv.y, wv.y, acc);
        acc = fmaf(xv.z, wv.z, acc);
        acc = fmaf(xv.w, wv.w, acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) {
        scores_out[row] = acc;
    }
}

// Grid: (1, 1, 1), Block: (256, 1, 1): bit-exact parallel top-8 selection (replaces 2,048-iter tid==0 loop!)
extern "C" __global__ __launch_bounds__(256) void qwen_moe_top8_select_w1(
    const float* __restrict__ scores_in,
    int* __restrict__ top_ids_out,
    float* __restrict__ weights_out,
    float expert_scale
) {
    __shared__ float warp_max[8];
    __shared__ int warp_idx[8];
    __shared__ float warp_sum[8];
    __shared__ int chosen_id_s;
    __shared__ int chosen_ids[8];
    __shared__ float chosen_ps[8];

    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float val = scores_in[tid];
    float m = val;
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) m = fmaxf(m, __shfl_xor(m, offset, 32));
    if (lane == 0) warp_max[warp] = m;
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? warp_max[lane] : -INFINITY;
        #pragma unroll
        for (int offset = 4; offset >= 1; offset >>= 1) gm = fmaxf(gm, __shfl_xor(gm, offset, 32));
        if (lane == 0) warp_max[0] = gm;
    }
    __syncthreads();

    const float p = expf(val - warp_max[0]);
    float s = wave_reduce_sum(p);
    if (lane == 0) warp_sum[warp] = s;
    __syncthreads();

    if (warp == 0) {
        float gs = (lane < 8) ? warp_sum[lane] : 0.0f;
        gs = wave_reduce_sum(gs);
        if (lane == 0) warp_sum[0] = 1.0f / gs;
    }
    __syncthreads();

    float my_p = p * warp_sum[0];

    // 8 parallel argmax passes (exact smallest-index tie-break matching serial `pe > best_p` over e=0..255).
    for (int k = 0; k < 8; ++k) {
        float bv = my_p;
        int bi = tid;
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            float ov = __shfl_xor(bv, offset, 32);
            int oi = __shfl_xor(bi, offset, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            warp_max[warp] = bv;
            warp_idx[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? warp_max[lane] : -1.0f;
            int gi = (lane < 8) ? warp_idx[lane] : 0;
            #pragma unroll
            for (int offset = 4; offset >= 1; offset >>= 1) {
                float ov = __shfl_xor(gv, offset, 32);
                int oi = __shfl_xor(gi, offset, 32);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0) {
                chosen_id_s = gi;
                chosen_ids[k] = gi;
                chosen_ps[k] = gv;
            }
        }
        __syncthreads();
        if (tid == chosen_id_s) {
            my_p = -2.0f;
        }
    }

    if (tid == 0) {
        float sum_top = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum_top += chosen_ps[k];
        }
        const float inv_top = (sum_top > 0.0f) ? (expert_scale / sum_top) : 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            top_ids_out[k] = chosen_ids[k];
            weights_out[k] = chosen_ps[k] * inv_top;
        }
        weights_out[8] = sigmoid_f32(scores_in[256]);
    }
}

// Grid: (ffn_dim / 32, 9, 1), Block: (256, 1, 1), Dynamic LDS: n_blks32 * 40
extern "C" __global__ __launch_bounds__(256) void qwen_moe_gate_up_silu_pack_w1(
    const uint8_t* __restrict__ w_gate_exps,
    int gate_fmt,
    const uint8_t* __restrict__ w_up_exps,
    int up_fmt,
    const uint8_t* __restrict__ w_gate_shexp,
    const uint8_t* __restrict__ w_up_shexp,
    const Q8ActBlock* __restrict__ x_q8_in,
    const int* __restrict__ top_ids_in,
    Q8ActBlock* __restrict__ inter_q8_out,
    int n_embd,
    int ffn_dim
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    __shared__ float inter_vals[32];

    const int blk32 = blockIdx.x;
    const int slot = blockIdx.y;
    const int n_blks32 = n_embd >> 5;
    copy_lds_q8(x_lds, x_q8_in, n_blks32, threadIdx.x, 256);
    __syncthreads();

    const int local_row = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = blk32 * 32 + local_row;

    float g_val, u_val;
    if (slot < 8) {
        const int exp_id = top_ids_in[slot];
        const size_t exp_row = size_t(exp_id) * ffn_dim + row;
        g_val = dot_row_any_fast(gate_fmt, w_gate_exps, exp_row, x_lds, n_embd, sub_lane);
        u_val = dot_row_any_fast(up_fmt,   w_up_exps,   exp_row, x_lds, n_embd, sub_lane);
    } else {
        g_val = dot_row_q8_0_fast(w_gate_shexp + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
        u_val = dot_row_q8_0_fast(w_up_shexp   + size_t(row) * n_blks32 * 34, x_lds, n_blks32, sub_lane);
    }
    if (sub_lane == 0) {
        inter_vals[local_row] = silu_f32(g_val) * u_val;
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        const int sl = threadIdx.x;
        const float v0 = inter_vals[sl * 4 + 0];
        const float v1 = inter_vals[sl * 4 + 1];
        const float v2 = inter_vals[sl * 4 + 2];
        const float v3 = inter_vals[sl * 4 + 3];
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
        const int ffn_blks = ffn_dim >> 5;
        Q8ActBlock& dst = inter_q8_out[size_t(slot) * ffn_blks + blk32];
        dst.qs[sl] = packed;
        if (sl == 0) {
            set_q8_meta(dst, d, s4);
        }
    }
}

// Grid: ((n_embd + 7)/8, 1, 1) = (256, 1, 1), Block: (64, 1, 1), Dynamic LDS: 9 * (ffn_dim/32) * 40
extern "C" __global__ __launch_bounds__(64) void qwen_moe_down_accum_add_w1(
    const uint8_t* __restrict__ w_down_exps,
    int down_fmt,
    const uint8_t* __restrict__ w_down_shexp,
    const Q8ActBlock* __restrict__ inter_q8,
    const int* __restrict__ top_ids_in,
    const float* __restrict__ weights_in,
    const float* __restrict__ residual_in,
    float* __restrict__ hidden_out,
    int n_embd,
    int ffn_dim
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* inter_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    const int ffn_blks = ffn_dim >> 5;
    const int total_blks = 9 * ffn_blks;
    copy_lds_q8(inter_lds, inter_q8, total_blks, threadIdx.x, 64);
    __syncthreads();

    const int row = int(blockIdx.x) * 8 + (threadIdx.x >> 3);
    if (row >= n_embd) return;
    const int sub_lane = threadIdx.x & 7;

    float total = 0.0f;
    for (int slot = 0; slot < 8; ++slot) {
        const int exp_id = top_ids_in[slot];
        const size_t exp_row = size_t(exp_id) * n_embd + row;
        const float dval = dot_row_any_fast(down_fmt, w_down_exps, exp_row, inter_lds + slot * ffn_blks, ffn_dim, sub_lane);
        total = fmaf(weights_in[slot], dval, total);
    }
    const float sh_val = dot_row_q8_0_fast(w_down_shexp + size_t(row) * ffn_blks * 34, inter_lds + 8 * ffn_blks, ffn_blks, sub_lane);
    total = fmaf(weights_in[8], sh_val, total);

    if (sub_lane == 0) {
        hidden_out[row] = total + residual_in[row];
    }
}

// Grid: ((vocab + 15)/16, 1, 1), Block: (128, 1, 1), Dynamic LDS: n_blks32 * 40
extern "C" __global__ __launch_bounds__(128) void qwen_vocab_proj_w1(
    const uint8_t* __restrict__ w,
    int fmt,
    const Q8ActBlock* __restrict__ x_q8_in,
    float* __restrict__ scores_out,
    Choice* __restrict__ groups_out,
    int vocab,
    int cols
) {
    extern __shared__ unsigned char smem_raw[];
    Q8ActBlock* x_lds = reinterpret_cast<Q8ActBlock*>(smem_raw);
    __shared__ float row_vals[16];
    __shared__ int row_ids[16];

    const int n_blks32 = cols >> 5;
    copy_lds_q8(x_lds, x_q8_in, n_blks32, threadIdx.x, 128);
    __syncthreads();

    const int local_row = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row = int(blockIdx.x) * 16 + local_row;

    float val = -INFINITY;
    if (row < vocab) {
        val = dot_row_any_fast(fmt, w, size_t(row), x_lds, cols, sub_lane);
        if (sub_lane == 0 && scores_out) {
            scores_out[row] = val;
        }
    }
    if (sub_lane == 0) {
        row_vals[local_row] = val;
        row_ids[local_row] = (row < vocab) ? row : -1;
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        float best_v = row_vals[threadIdx.x];
        int best_i = row_ids[threadIdx.x];
        #pragma unroll
        for (int offset = 8; offset >= 1; offset >>= 1) {
            float ov = __shfl_xor(best_v, offset, 32);
            int oi = __shfl_xor(best_i, offset, 32);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (threadIdx.x == 0) {
            groups_out[blockIdx.x] = Choice{best_v, best_i};
        }
    }
}
#endif
