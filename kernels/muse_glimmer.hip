// Muse Glimmer 1.5 30B (INT4-Q4_K) pure HIP kernels.
// Standalone, Wave32 (RDNA3/4), zero WMMA on RDNA4, zero VGPR spills.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

struct Q8ActBlock {
    float d;
    float s;
    int32_t qs[8];
};
static_assert(sizeof(Q8ActBlock) == 40, "Q8ActBlock must be 40 bytes");

__device__ static __forceinline__ float load_f16_align2(const uint8_t* p) {
    uint16_t bits;
    bits = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

__device__ static __forceinline__ float wave_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ static __forceinline__ float wave_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ static __forceinline__ float block256_reduce_sum(float v, float* sh8) {
    const int tid = threadIdx.x;
    v = wave_reduce_sum(v);
    if ((tid & 31) == 0) sh8[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    if (tid < 8) total = sh8[tid];
    total = wave_reduce_sum(total);
    if (tid == 0) sh8[0] = total;
    __syncthreads();
    return sh8[0];
}

// 1. Decode Q4_K token embedding row and apply unweighted RMSNorm (eps = 1e-5).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_embed_q4k_norm(
    const uint8_t* __restrict__ w,
    float* __restrict__ out,
    int token,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    const int tid = threadIdx.x;
    const size_t row_bytes = size_t(dim / 256) * 144;
    const uint8_t* row = w + size_t(token) * row_bytes;
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const uint8_t* b = row + size_t(j >> 8) * 144;
        const float d = load_f16_align2(b);
        const float dmin = load_f16_align2(b + 2);
        const uint8_t* sc = b + 4;
        const int g = (j & 255) >> 5;
        const int l = j & 31;
        const int s = (g < 4) ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
        const int m = (g < 4) ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
        const int q = (b[16 + 32 * (g >> 1) + l] >> (4 * (g & 1))) & 15;
        const float val = (d * float(s)) * float(q) - (dmin * float(m));
        out[j] = val;
        sq = fmaf(val, val, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    for (int j = tid; j < dim; j += 256) {
        out[j] *= inv;
    }
}

// 2. Weighted RMSNorm + Q8ActBlock packing (used for Pre-Attn, Pre-FFN, Final Norm).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_rms_norm_pack(
    const float* __restrict__ x,
    const float* __restrict__ w,
    Q8ActBlock* __restrict__ packed,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    __shared__ int8_t qbuf[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = x[j];
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    const int nblk = dim >> 5;
    for (int blk = wid; blk < nblk; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = x[idx] * inv * w[idx];
        const float amax = wave_reduce_max(fabsf(v));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane < 8) {
            const int base = (wid << 5) + (lane << 2);
            const uint32_t packed4 =
                (uint32_t(uint8_t(qbuf[base + 0]))) |
                (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
                (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
                (uint32_t(uint8_t(qbuf[base + 3])) << 24);
            packed[blk].qs[lane] = static_cast<int32_t>(packed4);
        }
        if (lane == 0) {
            packed[blk].d = d;
            packed[blk].s = sum_v;
        }
    }
}

// 3. Pack FP32 vector into Q8ActBlock (dim multiple of 256).
// Grid: (dim / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_pack_q8(
    const float* __restrict__ x,
    Q8ActBlock* __restrict__ packed,
    int dim
) {
    __shared__ int8_t qbuf[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x * 8 + wid;
    const int idx = (blk << 5) + lane;
    if (idx >= dim) return;
    const float v = x[idx];
    const float amax = wave_reduce_max(fabsf(v));
    const float sum_v = wave_reduce_sum(v);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qbuf[tid] = static_cast<int8_t>(rintf(v * id));
    __syncwarp();
    if (lane < 8) {
        const int base = (wid << 5) + (lane << 2);
        const uint32_t packed4 =
            (uint32_t(uint8_t(qbuf[base + 0]))) |
            (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
            (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
            (uint32_t(uint8_t(qbuf[base + 3])) << 24);
        packed[blk].qs[lane] = static_cast<int32_t>(packed4);
    }
    if (lane == 0) {
        packed[blk].d = d;
        packed[blk].s = sum_v;
    }
}

// 4. SwiGLU(gate, up) + Q8ActBlock packing (dim multiple of 256).
// Grid: (dim / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_swiglu_pack(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    Q8ActBlock* __restrict__ packed,
    int dim
) {
    __shared__ int8_t qbuf[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x * 8 + wid;
    const int idx = (blk << 5) + lane;
    if (idx >= dim) return;
    const float g = gate[idx];
    const float v = (g / (1.0f + expf(-g))) * up[idx];
    const float amax = wave_reduce_max(fabsf(v));
    const float sum_v = wave_reduce_sum(v);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qbuf[tid] = static_cast<int8_t>(rintf(v * id));
    __syncwarp();
    if (lane < 8) {
        const int base = (wid << 5) + (lane << 2);
        const uint32_t packed4 =
            (uint32_t(uint8_t(qbuf[base + 0]))) |
            (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
            (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
            (uint32_t(uint8_t(qbuf[base + 3])) << 24);
        packed[blk].qs[lane] = static_cast<int32_t>(packed4);
    }
    if (lane == 0) {
        packed[blk].d = d;
        packed[blk].s = sum_v;
    }
}

__device__ static __forceinline__ float q4k_pair_acc(
    const uint8_t* __restrict__ b,
    int pair,
    const Q8ActBlock& a0,
    const Q8ActBlock& a1,
    float acc
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(b));
    const float d = dd.x;
    const float dmin = dd.y;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(b);
    const uint32_t sc0 = hdr[1];
    const uint32_t sc1 = hdr[2];
    const uint32_t sc2 = hdr[3];
    int s0, m0, s1, m1;
    if (pair < 2) {
        const int sh = pair * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (pair - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
    const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
    const uint4 qlo = qp4[0];
    const uint4 qhi = qp4[1];
    int dot0 = 0;
    dot0 = __builtin_amdgcn_sudot4(true, qlo.x & 0x0f0f0f0fu, true, a0.qs[0], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qlo.y & 0x0f0f0f0fu, true, a0.qs[1], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qlo.z & 0x0f0f0f0fu, true, a0.qs[2], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qlo.w & 0x0f0f0f0fu, true, a0.qs[3], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.x & 0x0f0f0f0fu, true, a0.qs[4], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.y & 0x0f0f0f0fu, true, a0.qs[5], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.z & 0x0f0f0f0fu, true, a0.qs[6], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.w & 0x0f0f0f0fu, true, a0.qs[7], dot0, false);
    acc = fmaf(d * a0.d, float(s0 * dot0), fmaf(-dmin * float(m0), a0.s, acc));
    int dot1 = 0;
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.x >> 4) & 0x0f0f0f0fu, true, a1.qs[0], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.y >> 4) & 0x0f0f0f0fu, true, a1.qs[1], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.z >> 4) & 0x0f0f0f0fu, true, a1.qs[2], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.w >> 4) & 0x0f0f0f0fu, true, a1.qs[3], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.x >> 4) & 0x0f0f0f0fu, true, a1.qs[4], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.y >> 4) & 0x0f0f0f0fu, true, a1.qs[5], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.z >> 4) & 0x0f0f0f0fu, true, a1.qs[6], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.w >> 4) & 0x0f0f0f0fu, true, a1.qs[7], dot1, false);
    return fmaf(d * a1.d, float(s1 * dot1), fmaf(-dmin * float(m1), a1.s, acc));
}

// 5. Q4_K x Q8ActBlock GEMV (1 wave per row, 4 rows per CTA; nibble-pair coalesced loads).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_gemv(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const uint8_t* row_w = w + size_t(row) * size_t(nb_super) * 144;
    float acc = 0.0f;
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const uint8_t* b = row_w + size_t(p_tot >> 2) * 144;
        const int g0 = p_tot << 1;
        acc = q4k_pair_acc(b, p_tot & 3, x[g0], x[g0 + 1], acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// 5b. Fused Q + Gate + K + V projection (nibble-pair loads, exact same reduction order as mg_q4k_gemv).
// Grid: ((2*q_dim + 2*kv_dim + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qkvg_q4k(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total = 2 * q_dim + 2 * kv_dim;
    if (row >= total) return;
    const uint8_t* w;
    float* y;
    int local_row;
    if (row < q_dim) {
        w = wq; y = yq; local_row = row;
    } else if (row < 2 * q_dim) {
        w = wg; y = yg; local_row = row - q_dim;
    } else if (row < 2 * q_dim + kv_dim) {
        w = wk; y = yk; local_row = row - 2 * q_dim;
    } else {
        w = wv; y = yv; local_row = row - 2 * q_dim - kv_dim;
    }
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const uint8_t* row_w = w + size_t(local_row) * size_t(nb_super) * 144;
    float acc = 0.0f;
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const uint8_t* b = row_w + size_t(p_tot >> 2) * 144;
        const int g0 = p_tot << 1;
        acc = q4k_pair_acc(b, p_tot & 3, x[g0], x[g0 + 1], acc);
    }
    acc = wave_reduce_sum(acc);
    if (lane == 0) y[local_row] = acc;
}

// 5c. Fused FFN Gate + Up + SwiGLU (shares Q8ActBlock pair in registers, nibble-pair loads).
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_ffn_gu_swiglu_q4k(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t row_off = size_t(row) * size_t(nb_super) * 144;
    const uint8_t* rw_g = wg + row_off;
    const uint8_t* rw_u = wu + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const int g0 = p_tot << 1;
        const Q8ActBlock a0 = x[g0];
        const Q8ActBlock a1 = x[g0 + 1];
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        acc_g = q4k_pair_acc(rw_g + sb_off, pair, a0, a1, acc_g);
        acc_u = q4k_pair_acc(rw_u + sb_off, pair, a0, a1, acc_u);
    }
    acc_g = wave_reduce_sum(acc_g);
    acc_u = wave_reduce_sum(acc_u);
    if (lane == 0) {
        out_act[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
    }
}

// 6. QK-Norm + NORM RoPE (SWA layers only) + FP16 KV Cache Store.
// Grid: (n_head + n_kv, 1, 1), Block: (128, 1, 1)  [head_dim == 128]
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    int pos,
    int kv_slot,
    int apply_rope,
    float eps,
    float theta
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    float* ptr = is_q ? (q + h * 128) : (k + h * 128);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[h * 128 + tid]);
    }
}

// 7. GQA Attention (SWA ring or Global) + sigmoid output gate.
// Grid: (n_head, 1, 1), Block: (128, 1, 1)  [head_dim == 128]
extern "C" __global__ __launch_bounds__(128) void mg_gqa_attn_gated(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos,
    int swa_window,
    int swa_slots,
    float kq_scale
) {
    __shared__ float sh_dot[4];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv_h = h / (n_head / n_kv);
    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;

    const float q_val = q[h * 128 + tid];
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int t = start; t <= pos; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128 + size_t(tid);
        const float k_val = __half2float(k_cache[base]);
        float prod = wave_reduce_sum(q_val * k_val);
        if ((tid & 31) == 0) sh_dot[tid >> 5] = prod;
        __syncthreads();
        const float score = (sh_dot[0] + sh_dot[1] + sh_dot[2] + sh_dot[3]) * kq_scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        const float v_val = __half2float(v_cache[base]);
        acc = fmaf(acc, alpha, p * v_val);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
        __syncthreads();
    }

    const float g = gate[h * 128 + tid];
    const float sig = 1.0f / (1.0f + expf(-g));
    out[h * 128 + tid] = (acc / l_i) * sig;
}

// 7b. Phase 1-B Split-KV Group-4 GQA (zero barriers inside KV loop, 4 FP32/lane in registers).
// Grid: (n_splits, n_head / 4, 1), Block: (128, 1, 1)  [head_dim == 128]
// When n_splits == 1, writes directly to `out` with sigmoid(gate) fused.
// When n_splits > 1, writes partial (m, l, unnormalized o[128]) to scratch for deterministic combine.
extern "C" __global__ __launch_bounds__(128) void mg_gqa_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    const int split = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const int total_len = pos - start + 1;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int t_begin = start + split * chunk;
    const int t_end = min(start + (split + 1) * chunk, pos + 1);

    const float4 q4 = reinterpret_cast<const float4*>(q + h * 128)[lane];
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_begin; t < t_end; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&k_raw.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&k_raw.y);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);

        float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
        const float score = wave_reduce_sum(dot) * kq_scale;

        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);

        const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&v_raw.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&v_raw.y);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);

        o0 = fmaf(o0, alpha, p * vf0.x);
        o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x);
        o3 = fmaf(o3, alpha, p * vf1.y);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
    }

    if (n_splits == 1) {
        const float inv_l = 1.0f / l_i;
        const float4 g4 = reinterpret_cast<const float4*>(gate + h * 128)[lane];
        float4 res;
        res.x = (o0 * inv_l) / (1.0f + expf(-g4.x));
        res.y = (o1 * inv_l) / (1.0f + expf(-g4.y));
        res.z = (o2 * inv_l) / (1.0f + expf(-g4.z));
        res.w = (o3 * inv_l) / (1.0f + expf(-g4.w));
        reinterpret_cast<float4*>(out + h * 128)[lane] = res;
    } else {
        const int idx = h * n_splits + split;
        if (lane == 0) {
            part_m[idx] = m_i;
            part_l[idx] = l_i;
        }
        reinterpret_cast<float4*>(part_o + size_t(idx) * 128)[lane] = make_float4(o0, o1, o2, o3);
    }
}

// 7c. Deterministic Split-KV Combine + sigmoid(gate) fusion (strict ascending split order).
// Grid: (n_head, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_split_combine_gated(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_splits
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int base_idx = h * n_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base_idx + s] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base_idx + s]);
        }
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base_idx + s];
        if (ls > 0.0f) {
            const float w = expf(part_m[base_idx + s] - m_max);
            l_sum = fmaf(ls, w, l_sum);
            o_sum = fmaf(part_o[size_t(base_idx + s) * 128 + tid], w, o_sum);
        }
    }
    const float g = gate[h * 128 + tid];
    const float sig = 1.0f / (1.0f + expf(-g));
    out[h * 128 + tid] = (o_sum / l_sum) * sig;
}

// 8. Post-Attn / Post-FFN RMSNorm (fixed eps = 1e-8) + residual add.
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_post_norm_add(
    const float* __restrict__ branch,
    const float* __restrict__ post_w,
    float* __restrict__ residual,
    int dim
) {
    __shared__ float sh[8];
    const int tid = threadIdx.x;
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = branch[j];
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + 1e-8f);
    for (int j = tid; j < dim; j += 256) {
        residual[j] += branch[j] * inv * post_w[j];
    }
}

// 9. Final logit scale + tanh softcap.
// Grid: ((vocab + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_logit_scale_softcap(
    float* __restrict__ logits,
    int vocab,
    float scale,
    float softcap
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= vocab) return;
    float v = logits[idx] * scale;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    logits[idx] = v;
}

// 10. Deterministic two-stage argmax (tie-break smaller ID).
extern "C" __global__ __launch_bounds__(256) void mg_argmax_pass1(
    const float* __restrict__ logits,
    int vocab,
    float* __restrict__ blk_val,
    int* __restrict__ blk_id
) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int tid = threadIdx.x;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        const float v = logits[i];
        if (isnan(v) || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (tid < d) {
            const float ov = sv[tid + d];
            const int oi = si[tid + d];
            if (isnan(ov) || (!isnan(sv[tid]) && (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_val[blockIdx.x] = sv[0];
        blk_id[blockIdx.x] = si[0];
    }
}

extern "C" __global__ __launch_bounds__(128) void mg_argmax_pass2(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_id,
    int count,
    int* __restrict__ out_id
) {
    __shared__ float sv[128];
    __shared__ int si[128];
    const int tid = threadIdx.x;
    sv[tid] = (tid < count) ? blk_val[tid] : -INFINITY;
    si[tid] = (tid < count) ? blk_id[tid] : 0x7fffffff;
    __syncthreads();
    for (int d = 64; d > 0; d >>= 1) {
        if (tid < d) {
            const float ov = sv[tid + d];
            const int oi = si[tid + d];
            if (isnan(ov) || (!isnan(sv[tid]) && (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = isnan(sv[0]) ? -1 : si[0];
}

// ============================================================================
// Phase 1-B2: Batched Prefill Kernels (M <= 128, BM = 8 weight reuse, exact Q4_K)
// ============================================================================

struct Q4KPair {
    float ds0, dm0, ds1, dm1;
    uint4 qlo, qhi;
};

__device__ static __forceinline__ Q4KPair q4k_pair_load(const uint8_t* __restrict__ b, int pair) {
    Q4KPair p;
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(b));
    const float d = dd.x;
    const float dmin = dd.y;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(b);
    const uint32_t sc0 = hdr[1];
    const uint32_t sc1 = hdr[2];
    const uint32_t sc2 = hdr[3];
    int s0, m0, s1, m1;
    if (pair < 2) {
        const int sh = pair * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (pair - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
    p.ds0 = d * float(s0);
    p.dm0 = -dmin * float(m0);
    p.ds1 = d * float(s1);
    p.dm1 = -dmin * float(m1);
    const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
    p.qlo = qp4[0];
    p.qhi = qp4[1];
    return p;
}

__device__ static __forceinline__ float q4k_pair_apply(
    const Q4KPair& p,
    const Q8ActBlock& a0,
    const Q8ActBlock& a1,
    float acc
) {
    int dot0 = 0;
    dot0 = __builtin_amdgcn_sudot4(true, p.qlo.x & 0x0f0f0f0fu, true, a0.qs[0], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qlo.y & 0x0f0f0f0fu, true, a0.qs[1], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qlo.z & 0x0f0f0f0fu, true, a0.qs[2], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qlo.w & 0x0f0f0f0fu, true, a0.qs[3], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qhi.x & 0x0f0f0f0fu, true, a0.qs[4], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qhi.y & 0x0f0f0f0fu, true, a0.qs[5], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qhi.z & 0x0f0f0f0fu, true, a0.qs[6], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, p.qhi.w & 0x0f0f0f0fu, true, a0.qs[7], dot0, false);
    acc = fmaf(p.ds0 * a0.d, float(dot0), fmaf(p.dm0, a0.s, acc));
    int dot1 = 0;
    dot1 = __builtin_amdgcn_sudot4(true, (p.qlo.x >> 4) & 0x0f0f0f0fu, true, a1.qs[0], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qlo.y >> 4) & 0x0f0f0f0fu, true, a1.qs[1], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qlo.z >> 4) & 0x0f0f0f0fu, true, a1.qs[2], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qlo.w >> 4) & 0x0f0f0f0fu, true, a1.qs[3], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qhi.x >> 4) & 0x0f0f0f0fu, true, a1.qs[4], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qhi.y >> 4) & 0x0f0f0f0fu, true, a1.qs[5], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qhi.z >> 4) & 0x0f0f0f0fu, true, a1.qs[6], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (p.qhi.w >> 4) & 0x0f0f0f0fu, true, a1.qs[7], dot1, false);
    return fmaf(p.ds1 * a1.d, float(dot1), fmaf(p.dm1, a1.s, acc));
}

// B1. Batched Q4_K token embedding + unweighted RMSNorm (eps = 1e-5).
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_embed_q4k_norm_batch(
    const uint8_t* __restrict__ w,
    float* __restrict__ out,
    const uint32_t* __restrict__ tokens,
    int M,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const uint32_t token = tokens[m];
    const size_t row_bytes = size_t(dim / 256) * 144;
    const uint8_t* row = w + size_t(token) * row_bytes;
    float* dst = out + size_t(m) * size_t(dim);
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const uint8_t* b = row + size_t(j >> 8) * 144;
        const float d = load_f16_align2(b);
        const float dmin = load_f16_align2(b + 2);
        const uint8_t* sc = b + 4;
        const int g = (j & 255) >> 5;
        const int l = j & 31;
        const int s = (g < 4) ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
        const int m_sc = (g < 4) ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
        const int q = (b[16 + 32 * (g >> 1) + l] >> (4 * (g & 1))) & 15;
        const float val = (d * float(s)) * float(q) - (dmin * float(m_sc));
        dst[j] = val;
        sq = fmaf(val, val, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    for (int j = tid; j < dim; j += 256) {
        dst[j] *= inv;
    }
}

// B2. Batched weighted RMSNorm + Q8ActBlock packing.
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_rms_norm_pack_batch(
    const float* __restrict__ x,
    const float* __restrict__ w,
    Q8ActBlock* __restrict__ packed,
    int M,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    __shared__ int8_t qbuf[256];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xm = x + size_t(m) * size_t(dim);
    const int nblk = dim >> 5;
    Q8ActBlock* pm = packed + size_t(m) * size_t(nblk);
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = xm[j];
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    for (int blk = wid; blk < nblk; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = xm[idx] * inv * w[idx];
        const float amax = wave_reduce_max(fabsf(v));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane < 8) {
            const int base = (wid << 5) + (lane << 2);
            const uint32_t packed4 =
                (uint32_t(uint8_t(qbuf[base + 0]))) |
                (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
                (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
                (uint32_t(uint8_t(qbuf[base + 3])) << 24);
            pm[blk].qs[lane] = static_cast<int32_t>(packed4);
        }
        if (lane == 0) {
            pm[blk].d = d;
            pm[blk].s = sum_v;
        }
    }
}

// B3. Batched FP32 -> Q8ActBlock packing.
// Grid: (dim / 256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_pack_q8_batch(
    const float* __restrict__ x,
    Q8ActBlock* __restrict__ packed,
    int M,
    int dim
) {
    __shared__ int8_t qbuf[256];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x * 8 + wid;
    const int idx = (blk << 5) + lane;
    if (idx >= dim) return;
    const float* xm = x + size_t(m) * size_t(dim);
    Q8ActBlock* pm = packed + size_t(m) * size_t(dim >> 5);
    const float v = xm[idx];
    const float amax = wave_reduce_max(fabsf(v));
    const float sum_v = wave_reduce_sum(v);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qbuf[tid] = static_cast<int8_t>(rintf(v * id));
    __syncwarp();
    if (lane < 8) {
        const int base = (wid << 5) + (lane << 2);
        const uint32_t packed4 =
            (uint32_t(uint8_t(qbuf[base + 0]))) |
            (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
            (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
            (uint32_t(uint8_t(qbuf[base + 3])) << 24);
        pm[blk].qs[lane] = static_cast<int32_t>(packed4);
    }
    if (lane == 0) {
        pm[blk].d = d;
        pm[blk].s = sum_v;
    }
}

// B4. Batched Q4_K x Q8ActBlock GEMM (BM = 8 tokens per wave, exact reduction order).
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_gemm_bm8(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    if (m_cnt <= 0) return;
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint8_t* row_w = w + size_t(row) * size_t(nb_super) * 144;
    const Q8ActBlock* x0 = x + size_t(m0) * x_stride;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const Q4KPair wp = q4k_pair_load(row_w + size_t(p_tot >> 2) * 144, p_tot & 3);
        const int g0 = p_tot << 1;
        if (m_cnt == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        } else {
            for (int k = 0; k < m_cnt; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        }
    }
    for (int k = 0; k < m_cnt; ++k) {
        const float v = wave_reduce_sum(acc[k]);
        if (lane == 0) y[size_t(m0 + k) * size_t(N) + size_t(row)] = v;
    }
}

// B5. Batched fused Q + Gate + K + V projection (BM = 8).
// Grid: ((2*q_dim + 2*kv_dim + 3) / 4, (M + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qkvg_q4k_bm8(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total = 2 * q_dim + 2 * kv_dim;
    if (row >= total) return;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    if (m_cnt <= 0) return;

    const uint8_t* w;
    float* y;
    int local_row;
    int y_stride;
    if (row < q_dim) {
        w = wq; y = yq; local_row = row; y_stride = q_dim;
    } else if (row < 2 * q_dim) {
        w = wg; y = yg; local_row = row - q_dim; y_stride = q_dim;
    } else if (row < 2 * q_dim + kv_dim) {
        w = wk; y = yk; local_row = row - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; local_row = row - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }

    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint8_t* row_w = w + size_t(local_row) * size_t(nb_super) * 144;
    const Q8ActBlock* x0 = x + size_t(m0) * x_stride;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const Q4KPair wp = q4k_pair_load(row_w + size_t(p_tot >> 2) * 144, p_tot & 3);
        const int g0 = p_tot << 1;
        if (m_cnt == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        } else {
            for (int k = 0; k < m_cnt; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        }
    }
    for (int k = 0; k < m_cnt; ++k) {
        const float v = wave_reduce_sum(acc[k]);
        if (lane == 0) y[size_t(m0 + k) * size_t(y_stride) + size_t(local_row)] = v;
    }
}

// B6. Batched fused FFN Gate + Up + SwiGLU (BM = 8).
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_ffn_gu_swiglu_q4k_bm8(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int m0 = blockIdx.y * 8;
    const int m_cnt = min(8, M - m0);
    if (m_cnt <= 0) return;

    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t row_off = size_t(row) * size_t(nb_super) * 144;
    const uint8_t* rw_g = wg + row_off;
    const uint8_t* rw_u = wu + row_off;
    const Q8ActBlock* x0 = x + size_t(m0) * x_stride;

    float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const Q4KPair wpg = q4k_pair_load(rw_g + sb_off, pair);
        const Q4KPair wpu = q4k_pair_load(rw_u + sb_off, pair);
        const int g0 = p_tot << 1;
        if (m_cnt == 8) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                const Q8ActBlock a0 = xk[g0];
                const Q8ActBlock a1 = xk[g0 + 1];
                acc_g[k] = q4k_pair_apply(wpg, a0, a1, acc_g[k]);
                acc_u[k] = q4k_pair_apply(wpu, a0, a1, acc_u[k]);
            }
        } else {
            for (int k = 0; k < m_cnt; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                const Q8ActBlock a0 = xk[g0];
                const Q8ActBlock a1 = xk[g0 + 1];
                acc_g[k] = q4k_pair_apply(wpg, a0, a1, acc_g[k]);
                acc_u[k] = q4k_pair_apply(wpu, a0, a1, acc_u[k]);
            }
        }
    }
    for (int k = 0; k < m_cnt; ++k) {
        const float g = wave_reduce_sum(acc_g[k]);
        const float u = wave_reduce_sum(acc_u[k]);
        if (lane == 0) {
            out_act[size_t(m0 + k) * size_t(N) + size_t(row)] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// B7. Batched QK-Norm + NORM RoPE (SWA only) + FP16 KV Cache Store.
// Grid: (n_head + n_kv, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv_batch(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    int pos0,
    int swa_slots,
    int apply_rope,
    float eps,
    float theta,
    int M
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int pos = pos0 + m;
    const int kv_slot = (swa_slots > 0) ? (pos % swa_slots) : pos;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    const size_t q_off = size_t(m) * size_t(n_head) * 128 + size_t(h) * 128;
    const size_t kv_off = size_t(m) * size_t(n_kv) * 128 + size_t(h) * 128;
    float* ptr = is_q ? (q + q_off) : (k + kv_off);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[kv_off + size_t(tid)]);
    }
}

// B8. Batched Causal GQA Attention + sigmoid output gate (Group-4, Bc=8 LDS K/V sharing, 0-bit exact 1-split).
// Grid: (n_head / 4, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_prefill_gated(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int pos = pos0 + m;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wid;
    const int kv_h = (blockIdx.x * 4) / (n_head / n_kv);

    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
    const float4 q4 = (h < n_head) ? reinterpret_cast<const float4*>(q + q_off)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int total_len = pos - start + 1;
    const int n_blks = (total_len + 7) >> 3;
    int blk_slot = (swa_slots > 0) ? (start % swa_slots) : start;

    for (int b = 0; b < n_blks; ++b) {
        const int tb_cnt = min(8, total_len - (b << 3));
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k_idx = wid * 2 + u;
            if (k_idx < tb_cnt) {
                int slot = blk_slot + k_idx;
                if (swa_slots > 0 && slot >= swa_slots) slot -= swa_slots;
                const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
                sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            }
        }
        __syncthreads();

        if (h < n_head) {
            if (tb_cnt == 8) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint2 k_raw = sm_k[k][lane];
                    const uint2 v_raw = sm_v[k][lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
                    const float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
                    const float score = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale)));
                    const float m_new = fmaxf(m_i, score);
                    float alpha = 1.0f;
                    float p;
                    if (__builtin_expect(m_new > m_i, 0)) {
                        alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                        p = 1.0f;
                    } else {
                        p = expf(score - m_new);
                    }
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));
                    o0 = fmaf(o0, alpha, p * vf0.x);
                    o1 = fmaf(o1, alpha, p * vf0.y);
                    o2 = fmaf(o2, alpha, p * vf1.x);
                    o3 = fmaf(o3, alpha, p * vf1.y);
                    l_i = fmaf(l_i, alpha, p);
                    m_i = m_new;
                }
            } else {
                for (int k = 0; k < tb_cnt; ++k) {
                    const uint2 k_raw = sm_k[k][lane];
                    const uint2 v_raw = sm_v[k][lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
                    const float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
                    const float score = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale)));
                    const float m_new = fmaxf(m_i, score);
                    float alpha = 1.0f;
                    float p;
                    if (__builtin_expect(m_new > m_i, 0)) {
                        alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                        p = 1.0f;
                    } else {
                        p = expf(score - m_new);
                    }
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));
                    o0 = fmaf(o0, alpha, p * vf0.x);
                    o1 = fmaf(o1, alpha, p * vf0.y);
                    o2 = fmaf(o2, alpha, p * vf1.x);
                    o3 = fmaf(o3, alpha, p * vf1.y);
                    l_i = fmaf(l_i, alpha, p);
                    m_i = m_new;
                }
            }
        }
        __syncthreads();
        blk_slot += 8;
        if (swa_slots > 0 && blk_slot >= swa_slots) blk_slot -= swa_slots;
    }

    if (h >= n_head) return;
    const float inv_l = 1.0f / l_i;
    const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
    float4 res;
    res.x = (o0 * inv_l) / (1.0f + expf(-g4.x));
    res.y = (o1 * inv_l) / (1.0f + expf(-g4.y));
    res.z = (o2 * inv_l) / (1.0f + expf(-g4.z));
    res.w = (o3 * inv_l) / (1.0f + expf(-g4.w));
    reinterpret_cast<float4*>(out + q_off)[lane] = res;
}

// B8d. Position-canonical 4-Query KV-Shared 4-Split Exact Causal GQA (0-bit identical to mg_gqa_split_kv(n_splits=4) + combine).
// Each query computes its own canonical split [q_lo[i], q_hi[i]) depending ONLY on its own `pos` (never on M or pos0),
// while all 4 queries share global K/V loads, zero modulo, and single wave-uniform expf/iter.
// Grid: (n_head, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_split4(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][4];
    __shared__ float sh_l[4][4];
    __shared__ float sh_o[4][4][128];

    const int h = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (h >= n_head || m_base >= M) return;
    const int kv_h = h / (n_head / n_kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4 q4[4];
    int q_lo[4];
    int q_hi[4];
    int t_lo = 0x7fffffff;
    int t_hi = -1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        if (m < M) {
            const int pos = pos0 + m;
            const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
            const int total_len = pos - start + 1;
            const int chunk = (total_len + 3) >> 2;
            const int lo = start + wid * chunk;
            const int hi = min(start + (wid + 1) * chunk, pos + 1);
            q_lo[i] = lo;
            q_hi[i] = hi;
            if (lo < hi) {
                if (lo < t_lo) t_lo = lo;
                if (hi > t_hi) t_hi = hi;
            }
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q_lo[i] = 0;
            q_hi[i] = 0;
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (t_lo < t_hi) {
        int slot = (swa_slots > 0) ? (t_lo % swa_slots) : t_lo;
        for (int t = t_lo; t < t_hi; ++t) {
            const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
            const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (t >= q_lo[i] && t < q_hi[i]) {
                    const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                    const float score = wave_reduce_sum(dot) * kq_scale;
                    const float m_new = fmaxf(m_i[i], score);
                    const float alpha = expf(m_i[i] - m_new);
                    const float p = expf(score - m_new);
                    o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                    o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                    o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                    o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                    l_i[i] = fmaf(l_i[i], alpha, p);
                    m_i[i] = m_new;
                }
            }
            if (swa_slots > 0) {
                if (++slot == swa_slots) slot = 0;
            } else {
                ++slot;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (lane == 0) {
            sh_m[i][wid] = m_i[i];
            sh_l[i][wid] = l_i[i];
        }
        sh_o[i][wid][lane * 4 + 0] = o0[i];
        sh_o[i][wid][lane * 4 + 1] = o1[i];
        sh_o[i][wid][lane * 4 + 2] = o2[i];
        sh_o[i][wid][lane * 4 + 3] = o3[i];
    }
    __syncthreads();

    const int m_out = m_base + wid;
    if (m_out < M) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) m_max = fmaxf(m_max, sh_m[wid][s]);
        }
        float l_sum = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ls = sh_l[wid][s];
            if (ls > 0.0f) {
                const float w = expf(sh_m[wid][s] - m_max);
                l_sum = fmaf(ls, w, l_sum);
                r0 = fmaf(sh_o[wid][s][lane * 4 + 0], w, r0);
                r1 = fmaf(sh_o[wid][s][lane * 4 + 1], w, r1);
                r2 = fmaf(sh_o[wid][s][lane * 4 + 2], w, r2);
                r3 = fmaf(sh_o[wid][s][lane * 4 + 3], w, r3);
            }
        }
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 / l_sum) * (1.0f / (1.0f + expf(-g4.x)));
        res.y = (r1 / l_sum) * (1.0f / (1.0f + expf(-g4.y)));
        res.z = (r2 / l_sum) * (1.0f / (1.0f + expf(-g4.z)));
        res.w = (r3 / l_sum) * (1.0f / (1.0f + expf(-g4.w)));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// B8b. 4-Query KV-Shared Split-4 Batched Causal GQA Attention + sigmoid output gate.
// Each CTA processes 1 head x 4 query tokens, splitting KV across 4 waves (16x less KV traffic/latency vs B8).
// Grid: (n_head, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_batch_q4_split4(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][4];
    __shared__ float sh_l[4][4];
    __shared__ float sh_o[4][4][128];

    const int h = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (h >= n_head || m_base >= M) return;
    const int kv_h = h / (n_head / n_kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4 q4[4];
    int q_pos[4];
    int q_start[4];
    bool q_valid[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        q_valid[i] = (m < M);
        q_pos[i] = pos0 + m;
        q_start[i] = (swa_window > 0 && q_pos[i] >= swa_window) ? (q_pos[i] - swa_window + 1) : 0;
        if (q_valid[i]) {
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const int last_m = min(M - 1, m_base + 3);
    const int t_min = q_start[0];
    const int t_max = pos0 + last_m;
    const int total_t = t_max - t_min + 1;
    const int chunk = (total_t + 3) >> 2;
    const int t_lo = t_min + wid * chunk;
    const int t_hi = min(t_max + 1, t_lo + chunk);

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int t = t_lo; t < t_hi; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
        const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (q_valid[i] && t >= q_start[i] && t <= q_pos[i]) {
                const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                const float score = wave_reduce_sum(dot) * kq_scale;
                const float m_new = fmaxf(m_i[i], score);
                const float alpha = (l_i[i] > 0.0f) ? expf(m_i[i] - m_new) : 0.0f;
                const float p = expf(score - m_new);
                o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                l_i[i] = fmaf(l_i[i], alpha, p);
                m_i[i] = m_new;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (lane == 0) {
            sh_m[i][wid] = m_i[i];
            sh_l[i][wid] = l_i[i];
        }
        sh_o[i][wid][lane * 4 + 0] = o0[i];
        sh_o[i][wid][lane * 4 + 1] = o1[i];
        sh_o[i][wid][lane * 4 + 2] = o2[i];
        sh_o[i][wid][lane * 4 + 3] = o3[i];
    }
    __syncthreads();

    // Wave `wid` combines and writes query `m_base + wid`.
    const int m_out = m_base + wid;
    if (m_out < M) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) m_max = fmaxf(m_max, sh_m[wid][s]);
        }
        float l_tot = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) {
                const float w = expf(sh_m[wid][s] - m_max);
                l_tot = fmaf(w, sh_l[wid][s], l_tot);
                r0 = fmaf(w, sh_o[wid][s][lane * 4 + 0], r0);
                r1 = fmaf(w, sh_o[wid][s][lane * 4 + 1], r1);
                r2 = fmaf(w, sh_o[wid][s][lane * 4 + 2], r2);
                r3 = fmaf(w, sh_o[wid][s][lane * 4 + 3], r3);
            }
        }
        const float inv_l = 1.0f / l_tot;
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 * inv_l) / (1.0f + expf(-g4.x));
        res.y = (r1 * inv_l) / (1.0f + expf(-g4.y));
        res.z = (r2 * inv_l) / (1.0f + expf(-g4.z));
        res.w = (r3 * inv_l) / (1.0f + expf(-g4.w));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// B8c. Parallel online-softmax DFlash2 draft attention (head == 128, 4 waves/CTA split over history).
// Exact same signature as draft_attention; eliminates tid==0 serial 2048-token softmax bottleneck.
// Grid: (heads, rows, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_draft_attention_fast(
    const float* __restrict__ q,
    const __half* __restrict__ hk,
    const __half* __restrict__ hv,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    float* __restrict__ out,
    int heads,
    int kv,
    int head,
    int first,
    int rows,
    int window
) {
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][128];

    const int h = blockIdx.x;
    const int t_q = blockIdx.y;
    const int g = h / (heads / kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int lo = max(0, first + t_q - window + 1);
    const int length = first + rows - lo;
    const int chunk = (length + 3) >> 2;
    const int j_lo = wid * chunk;
    const int j_hi = min(length, j_lo + chunk);

    const size_t q_off = (size_t(t_q) * size_t(heads) + size_t(h)) * 128;
    const float4 q4 = reinterpret_cast<const float4*>(q + q_off)[lane];
    const float scale = rsqrtf(float(head));

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int j = j_lo; j < j_hi; ++j) {
        const int p = lo + j;
        const size_t base = (size_t(p < first ? (p % window) : (p - first)) * size_t(kv) + size_t(g)) * 128;
        float2 kf0, kf1, vf0, vf1;
        if (p < first) {
            const uint2 kr = reinterpret_cast<const uint2*>(hk + base)[lane];
            kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
            kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            const uint2 vr = reinterpret_cast<const uint2*>(hv + base)[lane];
            vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
            vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
        } else {
            const float4 kr = reinterpret_cast<const float4*>(bk + base)[lane];
            kf0 = make_float2(__half2float(__float2half(kr.x)), __half2float(__float2half(kr.y)));
            kf1 = make_float2(__half2float(__float2half(kr.z)), __half2float(__float2half(kr.w)));
            const float4 vr = reinterpret_cast<const float4*>(bv + base)[lane];
            vf0 = make_float2(__half2float(__float2half(vr.x)), __half2float(__float2half(vr.y)));
            vf1 = make_float2(__half2float(__float2half(vr.z)), __half2float(__float2half(vr.w)));
        }
        const float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
        const float score = wave_reduce_sum(dot) * scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float w = expf(score - m_new);
        o0 = fmaf(o0, alpha, w * vf0.x);
        o1 = fmaf(o1, alpha, w * vf0.y);
        o2 = fmaf(o2, alpha, w * vf1.x);
        o3 = fmaf(o3, alpha, w * vf1.y);
        l_i = fmaf(l_i, alpha, w);
        m_i = m_new;
    }

    if (lane == 0) {
        sh_m[wid] = m_i;
        sh_l[wid] = l_i;
    }
    sh_o[wid][lane * 4 + 0] = o0;
    sh_o[wid][lane * 4 + 1] = o1;
    sh_o[wid][lane * 4 + 2] = o2;
    sh_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[s] > 0.0f) m_max = fmaxf(m_max, sh_m[s]);
        }
        float l_tot = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[s] > 0.0f) {
                const float w = expf(sh_m[s] - m_max);
                l_tot = fmaf(w, sh_l[s], l_tot);
                r0 = fmaf(w, sh_o[s][lane * 4 + 0], r0);
                r1 = fmaf(w, sh_o[s][lane * 4 + 1], r1);
                r2 = fmaf(w, sh_o[s][lane * 4 + 2], r2);
                r3 = fmaf(w, sh_o[s][lane * 4 + 3], r3);
            }
        }
        const float inv_l = 1.0f / l_tot;
        reinterpret_cast<float4*>(out + q_off)[lane] = make_float4(r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
    }
}

// B9. Batched Post-Attn / Post-FFN RMSNorm (fixed eps = 1e-8) + residual add.
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_post_norm_add_batch(
    const float* __restrict__ branch,
    const float* __restrict__ post_w,
    float* __restrict__ residual,
    int M,
    int dim
) {
    __shared__ float sh[8];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* bm = branch + size_t(m) * size_t(dim);
    float* rm = residual + size_t(m) * size_t(dim);
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = bm[j];
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + 1e-8f);
    for (int j = tid; j < dim; j += 256) {
        rm[j] += bm[j] * inv * post_w[j];
    }
}

// ============================================================================
// Phase 1-C: DFlash 2 Drafter + BM = 16 Batched Verify / Prefill Kernels
// ============================================================================

__device__ static __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

// C1. Tap target layer input residual into concatenated [M, n_taps * d] features buffer.
// Grid: ((d / 4 + 255) / 256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_tap_feature(
    const float* __restrict__ residual,
    float* __restrict__ features,
    int d,
    int n_taps,
    int slot,
    int M
) {
    const int m = blockIdx.y;
    const int i4 = blockIdx.x * 256 + threadIdx.x;
    const int d4 = d >> 2;
    if (m >= M || i4 >= d4) return;
    const float4 v = reinterpret_cast<const float4*>(residual + size_t(m) * size_t(d))[i4];
    float* dst = features + (size_t(m) * size_t(n_taps) + size_t(slot)) * size_t(d);
    reinterpret_cast<float4*>(dst)[i4] = v;
}

// C2. Raw Q4_K token embedding lookup (no RMSNorm, used by DFlash2 draft noise block).
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_embed_q4k_raw_batch(
    const uint8_t* __restrict__ w,
    float* __restrict__ out,
    const uint32_t* __restrict__ tokens,
    int M,
    int dim
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const uint32_t token = tokens[m];
    const size_t row_bytes = size_t(dim / 256) * 144;
    const uint8_t* row = w + size_t(token) * row_bytes;
    float* dst = out + size_t(m) * size_t(dim);
    for (int j = tid; j < dim; j += 256) {
        const uint8_t* b = row + size_t(j >> 8) * 144;
        const float d = load_f16_align2(b);
        const float dmin = load_f16_align2(b + 2);
        const uint8_t* sc = b + 4;
        const int g = (j & 255) >> 5;
        const int l = j & 31;
        const int s = (g < 4) ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
        const int m_sc = (g < 4) ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
        const int q = (b[16 + 32 * (g >> 1) + l] >> (4 * (g & 1))) & 15;
        dst[j] = (d * float(s)) * float(q) - (dmin * float(m_sc));
    }
}

// C3. BF16 x FP32 GEMM (BM = 16 weight reuse, for DFlash2 conv_proj & selector_hidden).
// Grid: ((N + 3) / 4, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_bf16_gemm_bm16(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int m0 = blockIdx.y * 16;
    const int m_cnt = min(16, M - m0);
    if (m_cnt <= 0) return;
    const int lane = threadIdx.x & 31;
    const int k8 = K >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + size_t(row) * size_t(K));
    const float* x0 = x + size_t(m0) * size_t(K);

    float acc[16] = {};
    for (int j8 = lane; j8 < k8; j8 += 32) {
        const uint4 raw = wrow[j8];
        const float w0 = bf16_to_f32(uint16_t(raw.x & 0xffffu));
        const float w1 = bf16_to_f32(uint16_t(raw.x >> 16));
        const float w2 = bf16_to_f32(uint16_t(raw.y & 0xffffu));
        const float w3 = bf16_to_f32(uint16_t(raw.y >> 16));
        const float w4 = bf16_to_f32(uint16_t(raw.z & 0xffffu));
        const float w5 = bf16_to_f32(uint16_t(raw.z >> 16));
        const float w6 = bf16_to_f32(uint16_t(raw.w & 0xffffu));
        const float w7 = bf16_to_f32(uint16_t(raw.w >> 16));
        const int j4 = j8 << 1;
        for (int k = 0; k < m_cnt; ++k) {
            const float4* xk = reinterpret_cast<const float4*>(x0 + size_t(k) * size_t(K));
            const float4 a = xk[j4];
            const float4 b = xk[j4 + 1];
            float s = acc[k];
            s = fmaf(w0, a.x, s);
            s = fmaf(w1, a.y, s);
            s = fmaf(w2, a.z, s);
            s = fmaf(w3, a.w, s);
            s = fmaf(w4, b.x, s);
            s = fmaf(w5, b.y, s);
            s = fmaf(w6, b.z, s);
            s = fmaf(w7, b.w, s);
            acc[k] = s;
        }
    }
    for (int k = 0; k < m_cnt; ++k) {
        const float v = wave_reduce_sum(acc[k]);
        if (lane == 0) y[size_t(m0 + k) * size_t(N) + size_t(row)] = v;
    }
}

// C4. DFlash2 Selector Lattice with BF16 predecessor/successor tables.
// Grid: ((k * k + 127) / 128, M - 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_dflash_lattice_bf16(
    const float* __restrict__ logits,
    const int* __restrict__ ids,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ prev_bf16,
    const uint16_t* __restrict__ next_bf16,
    float* __restrict__ lattice,
    int vocab,
    int rank,
    int k,
    int anchor
) {
    const int t = blockIdx.y + 1;
    const int pair = blockIdx.x * 128 + threadIdx.x;
    if (pair >= k * k) return;
    const int i = pair / k;
    const int j = pair % k;
    const int prior = (t == 1) ? anchor : ids[(t - 1) * k + i];
    const int id = ids[t * k + j];
    const uint16_t* prow = prev_bf16 + size_t(prior) * size_t(rank);
    const uint16_t* nrow = next_bf16 + size_t(id) * size_t(rank);
    const float* grow = gate + size_t(t) * size_t(rank);
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) {
        sum = fmaf(bf16_to_f32(nrow[r]), grow[r] * bf16_to_f32(prow[r]), sum);
    }
    lattice[(t - 1) * k * k + pair] = sum + logits[size_t(t) * size_t(vocab) + size_t(id)];
}

// C5. Batched Q4_K x Q8ActBlock GEMM (BM = 16 single-pass weight reuse, exact reduction order).
// Grid: ((N + 3) / 4, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_gemm_bm16(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int m0 = blockIdx.y * 16;
    const int m_cnt = min(16, M - m0);
    if (m_cnt <= 0) return;
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint8_t* row_w = w + size_t(row) * size_t(nb_super) * 144;
    const Q8ActBlock* x0 = x + size_t(m0) * x_stride;

    float acc[16] = {};
    if (m_cnt == 16) {
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const Q4KPair wp = q4k_pair_load(row_w + size_t(p_tot >> 2) * 144, p_tot & 3);
            const int g0 = p_tot << 1;
            #pragma unroll 4
            for (int k = 0; k < 16; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float v = wave_reduce_sum(acc[k]);
            if (lane == 0) y[size_t(m0 + k) * size_t(N) + size_t(row)] = v;
        }
    } else {
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const Q4KPair wp = q4k_pair_load(row_w + size_t(p_tot >> 2) * 144, p_tot & 3);
            const int g0 = p_tot << 1;
            for (int k = 0; k < m_cnt; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        }
        for (int k = 0; k < m_cnt; ++k) {
            const float v = wave_reduce_sum(acc[k]);
            if (lane == 0) y[size_t(m0 + k) * size_t(N) + size_t(row)] = v;
        }
    }
}

// C6. Batched fused Q + Gate + K + V projection (BM = 16).
// Grid: ((2*q_dim + 2*kv_dim + 3) / 4, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qkvg_q4k_bm16(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int total = 2 * q_dim + 2 * kv_dim;
    if (row >= total) return;
    const int m0 = blockIdx.y * 16;
    const int m_cnt = min(16, M - m0);
    if (m_cnt <= 0) return;

    const uint8_t* w;
    float* y;
    int local_row;
    int y_stride;
    if (row < q_dim) {
        w = wq; y = yq; local_row = row; y_stride = q_dim;
    } else if (row < 2 * q_dim) {
        w = wg; y = yg; local_row = row - q_dim; y_stride = q_dim;
    } else if (row < 2 * q_dim + kv_dim) {
        w = wk; y = yk; local_row = row - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; local_row = row - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }

    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint8_t* row_w = w + size_t(local_row) * size_t(nb_super) * 144;
    const Q8ActBlock* x0 = x + size_t(m0) * x_stride;

    float acc[16] = {};
    if (m_cnt == 16) {
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const Q4KPair wp = q4k_pair_load(row_w + size_t(p_tot >> 2) * 144, p_tot & 3);
            const int g0 = p_tot << 1;
            #pragma unroll 4
            for (int k = 0; k < 16; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float v = wave_reduce_sum(acc[k]);
            if (lane == 0) y[size_t(m0 + k) * size_t(y_stride) + size_t(local_row)] = v;
        }
    } else {
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const Q4KPair wp = q4k_pair_load(row_w + size_t(p_tot >> 2) * 144, p_tot & 3);
            const int g0 = p_tot << 1;
            for (int k = 0; k < m_cnt; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                acc[k] = q4k_pair_apply(wp, xk[g0], xk[g0 + 1], acc[k]);
            }
        }
        for (int k = 0; k < m_cnt; ++k) {
            const float v = wave_reduce_sum(acc[k]);
            if (lane == 0) y[size_t(m0 + k) * size_t(y_stride) + size_t(local_row)] = v;
        }
    }
}

// C7. Batched fused FFN Gate + Up + SwiGLU (BM = 16).
// Grid: ((N + 3) / 4, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_ffn_gu_swiglu_q4k_bm16(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int m0 = blockIdx.y * 16;
    const int m_cnt = min(16, M - m0);
    if (m_cnt <= 0) return;

    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t row_off = size_t(row) * size_t(nb_super) * 144;
    const uint8_t* rw_g = wg + row_off;
    const uint8_t* rw_u = wu + row_off;
    const Q8ActBlock* x0 = x + size_t(m0) * x_stride;

    float acc_g[16] = {};
    float acc_u[16] = {};
    if (m_cnt == 16) {
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const size_t sb_off = size_t(p_tot >> 2) * 144;
            const int pair = p_tot & 3;
            const int g0 = p_tot << 1;
            {
                const Q4KPair wpg = q4k_pair_load(rw_g + sb_off, pair);
                #pragma unroll 4
                for (int k = 0; k < 16; ++k) {
                    const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                    acc_g[k] = q4k_pair_apply(wpg, xk[g0], xk[g0 + 1], acc_g[k]);
                }
            }
            {
                const Q4KPair wpu = q4k_pair_load(rw_u + sb_off, pair);
                #pragma unroll 4
                for (int k = 0; k < 16; ++k) {
                    const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                    acc_u[k] = q4k_pair_apply(wpu, xk[g0], xk[g0 + 1], acc_u[k]);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float g = wave_reduce_sum(acc_g[k]);
            const float u = wave_reduce_sum(acc_u[k]);
            if (lane == 0) {
                out_act[size_t(m0 + k) * size_t(N) + size_t(row)] = (g / (1.0f + expf(-g))) * u;
            }
        }
    } else {
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const size_t sb_off = size_t(p_tot >> 2) * 144;
            const int pair = p_tot & 3;
            const Q4KPair wpg = q4k_pair_load(rw_g + sb_off, pair);
            const Q4KPair wpu = q4k_pair_load(rw_u + sb_off, pair);
            const int g0 = p_tot << 1;
            for (int k = 0; k < m_cnt; ++k) {
                const Q8ActBlock* xk = x0 + size_t(k) * x_stride;
                const Q8ActBlock a0 = xk[g0];
                const Q8ActBlock a1 = xk[g0 + 1];
                acc_g[k] = q4k_pair_apply(wpg, a0, a1, acc_g[k]);
                acc_u[k] = q4k_pair_apply(wpu, a0, a1, acc_u[k]);
            }
        }
        for (int k = 0; k < m_cnt; ++k) {
            const float g = wave_reduce_sum(acc_g[k]);
            const float u = wave_reduce_sum(acc_u[k]);
            if (lane == 0) {
                out_act[size_t(m0 + k) * size_t(N) + size_t(row)] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

// C8. Batched two-stage deterministic argmax (M <= 16 rows in parallel, tie-break smaller ID).
// Pass 1 Grid: (128, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_argmax_batch_pass1(
    const float* __restrict__ logits,
    int vocab,
    float* __restrict__ blk_val,
    int* __restrict__ blk_id,
    int M
) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int m = blockIdx.y;
    if (m >= M) return;
    const float* row = logits + size_t(m) * size_t(vocab);
    const int tid = threadIdx.x;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        const float v = row[i];
        if (isnan(v) || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int d = 128; d > 0; d >>= 1) {
        if (tid < d) {
            const float ov = sv[tid + d];
            const int oi = si[tid + d];
            if (isnan(ov) || (!isnan(sv[tid]) && (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t off = size_t(m) * size_t(gridDim.x) + size_t(blockIdx.x);
        blk_val[off] = sv[0];
        blk_id[off] = si[0];
    }
}

// Pass 2 Grid: (1, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_argmax_batch_pass2(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_id,
    int count,
    int* __restrict__ out_ids,
    int M
) {
    __shared__ float sv[128];
    __shared__ int si[128];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const size_t base = size_t(m) * size_t(count);
    sv[tid] = (tid < count) ? blk_val[base + tid] : -INFINITY;
    si[tid] = (tid < count) ? blk_id[base + tid] : 0x7fffffff;
    __syncthreads();
    for (int d = 64; d > 0; d >>= 1) {
        if (tid < d) {
            const float ov = sv[tid + d];
            const int oi = si[tid + d];
            if (isnan(ov) || (!isnan(sv[tid]) && (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = isnan(sv[0]) ? -1 : si[0];
}

// ============================================================================
// Phase 1-F2 & 1-F3: GQA Group-4 KV-Shared Split-2 + Bit-Exact M=1 2-Row GEMV & Fused Epilogue
// ============================================================================

// F2. GQA Group-4 KV-Shared Split-2 Batched Causal Attention + sigmoid output gate.
// 1 CTA = 4 query heads sharing the same kv_h (n_head/n_kv multiple of 4) x 2 query tokens x 2 KV splits.
// Grid: (n_head / 4, (M + 1) / 2, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_gqa_batch_g4_split2(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][2][2];
    __shared__ float sh_l[4][2][2];
    __shared__ float sh_o[4][2][2][128];

    const int group4 = blockIdx.x;
    const int m_base = blockIdx.y * 2;
    const int wave = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int wid_h = wave & 3;        // 0..3 (4 query heads in this group)
    const int wid_s = wave >> 2;       // 0..1 (2 KV splits)
    const int h = group4 * 4 + wid_h;
    if (h >= n_head || m_base >= M) return;
    const int kv_h = h / (n_head / n_kv);

    const bool valid0 = (m_base < M);
    const bool valid1 = (m_base + 1 < M);
    const int pos_0 = pos0 + m_base;
    const int pos_1 = pos0 + m_base + 1;
    const int start0 = (swa_window > 0 && pos_0 >= swa_window) ? (pos_0 - swa_window + 1) : 0;
    const int start1 = (swa_window > 0 && pos_1 >= swa_window) ? (pos_1 - swa_window + 1) : 0;

    const float4 q0 = valid0 ? reinterpret_cast<const float4*>(q + (size_t(m_base) * size_t(n_head) + size_t(h)) * 128)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 q1 = valid1 ? reinterpret_cast<const float4*>(q + (size_t(m_base + 1) * size_t(n_head) + size_t(h)) * 128)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int t_min = start0;
    const int t_max = valid1 ? pos_1 : pos_0;
    const int total_t = t_max - t_min + 1;
    const int half_t = (total_t + 1) >> 1;
    const int t_lo = t_min + wid_s * half_t;
    const int t_hi = min(t_max + 1, t_lo + half_t);

    float m0 = -INFINITY, l0 = 0.0f, o00 = 0.0f, o01 = 0.0f, o02 = 0.0f, o03 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f, o10 = 0.0f, o11 = 0.0f, o12 = 0.0f, o13 = 0.0f;

    for (int t = t_lo; t < t_hi; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
        const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

        if (valid0 && t >= start0 && t <= pos_0) {
            const float dot = fmaf(q0.x, kf0.x, fmaf(q0.y, kf0.y, fmaf(q0.z, kf1.x, q0.w * kf1.y)));
            const float score = wave_reduce_sum(dot) * kq_scale;
            const float m_new = fmaxf(m0, score);
            const float alpha = (l0 > 0.0f) ? expf(m0 - m_new) : 0.0f;
            const float p = expf(score - m_new);
            o00 = fmaf(o00, alpha, p * vf0.x);
            o01 = fmaf(o01, alpha, p * vf0.y);
            o02 = fmaf(o02, alpha, p * vf1.x);
            o03 = fmaf(o03, alpha, p * vf1.y);
            l0 = fmaf(l0, alpha, p);
            m0 = m_new;
        }
        if (valid1 && t >= start1 && t <= pos_1) {
            const float dot = fmaf(q1.x, kf0.x, fmaf(q1.y, kf0.y, fmaf(q1.z, kf1.x, q1.w * kf1.y)));
            const float score = wave_reduce_sum(dot) * kq_scale;
            const float m_new = fmaxf(m1, score);
            const float alpha = (l1 > 0.0f) ? expf(m1 - m_new) : 0.0f;
            const float p = expf(score - m_new);
            o10 = fmaf(o10, alpha, p * vf0.x);
            o11 = fmaf(o11, alpha, p * vf0.y);
            o12 = fmaf(o12, alpha, p * vf1.x);
            o13 = fmaf(o13, alpha, p * vf1.y);
            l1 = fmaf(l1, alpha, p);
            m1 = m_new;
        }
    }

    if (lane == 0) {
        sh_m[wid_h][0][wid_s] = m0;
        sh_l[wid_h][0][wid_s] = l0;
        sh_m[wid_h][1][wid_s] = m1;
        sh_l[wid_h][1][wid_s] = l1;
    }
    sh_o[wid_h][0][wid_s][lane * 4 + 0] = o00;
    sh_o[wid_h][0][wid_s][lane * 4 + 1] = o01;
    sh_o[wid_h][0][wid_s][lane * 4 + 2] = o02;
    sh_o[wid_h][0][wid_s][lane * 4 + 3] = o03;
    sh_o[wid_h][1][wid_s][lane * 4 + 0] = o10;
    sh_o[wid_h][1][wid_s][lane * 4 + 1] = o11;
    sh_o[wid_h][1][wid_s][lane * 4 + 2] = o12;
    sh_o[wid_h][1][wid_s][lane * 4 + 3] = o13;
    __syncthreads();

    // Wave (wid_h, wid_s) combines and writes query (m_base + wid_s) for head h!
    const int m_out = m_base + wid_s;
    if (m_out < M) {
        const float la = sh_l[wid_h][wid_s][0];
        const float lb = sh_l[wid_h][wid_s][1];
        float m_max = -INFINITY;
        if (la > 0.0f) m_max = fmaxf(m_max, sh_m[wid_h][wid_s][0]);
        if (lb > 0.0f) m_max = fmaxf(m_max, sh_m[wid_h][wid_s][1]);
        const float wa = (la > 0.0f) ? expf(sh_m[wid_h][wid_s][0] - m_max) : 0.0f;
        const float wb = (lb > 0.0f) ? expf(sh_m[wid_h][wid_s][1] - m_max) : 0.0f;
        const float inv_l = 1.0f / fmaf(wb, lb, wa * la);
        const float r0 = fmaf(wb, sh_o[wid_h][wid_s][1][lane * 4 + 0], wa * sh_o[wid_h][wid_s][0][lane * 4 + 0]);
        const float r1 = fmaf(wb, sh_o[wid_h][wid_s][1][lane * 4 + 1], wa * sh_o[wid_h][wid_s][0][lane * 4 + 1]);
        const float r2 = fmaf(wb, sh_o[wid_h][wid_s][1][lane * 4 + 2], wa * sh_o[wid_h][wid_s][0][lane * 4 + 2]);
        const float r3 = fmaf(wb, sh_o[wid_h][wid_s][1][lane * 4 + 3], wa * sh_o[wid_h][wid_s][0][lane * 4 + 3]);
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 * inv_l) / (1.0f + expf(-g4.x));
        res.y = (r1 * inv_l) / (1.0f + expf(-g4.y));
        res.z = (r2 * inv_l) / (1.0f + expf(-g4.z));
        res.w = (r3 * inv_l) / (1.0f + expf(-g4.w));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// F3a. Fused Post-Norm + Residual Add + Next Weighted RMSNorm + Q8ActBlock Pack (100% bit-exact).
// Eliminates 104 launches & 104 global residual reads per token in M=1 decode.
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_post_norm_add_rms_pack(
    const float* __restrict__ branch,
    const float* __restrict__ post_w,
    float* __restrict__ residual,
    const float* __restrict__ next_norm_w,
    Q8ActBlock* __restrict__ packed,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    __shared__ int8_t qbuf[256];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Step 1: Post-Norm (eps = 1e-8) + residual add
    float sq_b = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = branch[j];
        sq_b = fmaf(v, v, sq_b);
    }
    const float total_sq_b = block256_reduce_sum(sq_b, sh);
    const float inv_b = rsqrtf(total_sq_b / float(dim) + 1e-8f);
    float sq_r = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float r = residual[j] + branch[j] * inv_b * post_w[j];
        residual[j] = r;
        sq_r = fmaf(r, r, sq_r);
    }

    // Step 2: Next Weighted RMSNorm + Q8ActBlock pack (exact same order as mg_rms_norm_pack)
    const float total_sq_r = block256_reduce_sum(sq_r, sh);
    const float inv_r = rsqrtf(total_sq_r / float(dim) + eps);
    const int nblk = dim >> 5;
    for (int blk = wid; blk < nblk; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = residual[idx] * inv_r * next_norm_w[idx];
        const float amax = wave_reduce_max(fabsf(v));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane < 8) {
            const int base = (wid << 5) + (lane << 2);
            const uint32_t packed4 =
                (uint32_t(uint8_t(qbuf[base + 0]))) |
                (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
                (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
                (uint32_t(uint8_t(qbuf[base + 3])) << 24);
            packed[blk].qs[lane] = static_cast<int32_t>(packed4);
        }
        if (lane == 0) {
            packed[blk].d = d;
            packed[blk].s = sum_v;
        }
    }
}

// F3b. 2-Row-per-Wave Q4_K x Q8ActBlock GEMV (halves x traffic, doubles HBM ILP, 100% bit-exact).
// Grid: ((N + 7) / 8, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_gemv_2row(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N
) {
    const int row0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    if (row0 >= N) return;
    const int row1 = row0 + 1;
    const bool has1 = (row1 < N);
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t row_bytes = size_t(nb_super) * 144;
    const uint8_t* rw0 = w + size_t(row0) * row_bytes;
    const uint8_t* rw1 = has1 ? (rw0 + row_bytes) : rw0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const int g0 = p_tot << 1;
        const Q8ActBlock a0 = x[g0];
        const Q8ActBlock a1 = x[g0 + 1];
        acc0 = q4k_pair_acc(rw0 + sb_off, pair, a0, a1, acc0);
        if (has1) acc1 = q4k_pair_acc(rw1 + sb_off, pair, a0, a1, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    if (lane == 0) y[row0] = acc0;
    if (has1) {
        acc1 = wave_reduce_sum(acc1);
        if (lane == 0) y[row1] = acc1;
    }
}

// F3c. 2-Row-per-Wave Fused Q + Gate + K + V GEMV (100% bit-exact).
// Assumes q_dim and kv_dim are even (4096, 1024).
// Grid: ((2*q_dim + 2*kv_dim + 7) / 8, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qkvg_q4k_2row(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim
) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    const int total = 2 * q_dim + 2 * kv_dim;
    if (row >= total) return;
    const uint8_t* w;
    float* y;
    int local_row;
    if (row < q_dim) {
        w = wq; y = yq; local_row = row;
    } else if (row < 2 * q_dim) {
        w = wg; y = yg; local_row = row - q_dim;
    } else if (row < 2 * q_dim + kv_dim) {
        w = wk; y = yk; local_row = row - 2 * q_dim;
    } else {
        w = wv; y = yv; local_row = row - 2 * q_dim - kv_dim;
    }
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t row_bytes = size_t(nb_super) * 144;
    const uint8_t* rw0 = w + size_t(local_row) * row_bytes;
    const uint8_t* rw1 = rw0 + row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const int g0 = p_tot << 1;
        const Q8ActBlock a0 = x[g0];
        const Q8ActBlock a1 = x[g0 + 1];
        acc0 = q4k_pair_acc(rw0 + sb_off, pair, a0, a1, acc0);
        acc1 = q4k_pair_acc(rw1 + sb_off, pair, a0, a1, acc1);
    }
    acc0 = wave_reduce_sum(acc0);
    acc1 = wave_reduce_sum(acc1);
    if (lane == 0) {
        y[local_row] = acc0;
        y[local_row + 1] = acc1;
    }
}

// F3d. 2-Row-per-Wave Fused FFN Gate + Up + SwiGLU GEMV (100% bit-exact).
// Grid: ((N + 7) / 8, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_ffn_gu_swiglu_q4k_2row(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N
) {
    const int row0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    if (row0 >= N) return;
    const int lane = threadIdx.x & 31;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t row_bytes = size_t(nb_super) * 144;
    const size_t off0 = size_t(row0) * row_bytes;
    const uint8_t* rwg0 = wg + off0;
    const uint8_t* rwg1 = rwg0 + row_bytes;
    const uint8_t* rwu0 = wu + off0;
    const uint8_t* rwu1 = rwu0 + row_bytes;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const int g0 = p_tot << 1;
        const Q8ActBlock a0 = x[g0];
        const Q8ActBlock a1 = x[g0 + 1];
        ag0 = q4k_pair_acc(rwg0 + sb_off, pair, a0, a1, ag0);
        ag1 = q4k_pair_acc(rwg1 + sb_off, pair, a0, a1, ag1);
        au0 = q4k_pair_acc(rwu0 + sb_off, pair, a0, a1, au0);
        au1 = q4k_pair_acc(rwu1 + sb_off, pair, a0, a1, au1);
    }
    ag0 = wave_reduce_sum(ag0);
    ag1 = wave_reduce_sum(ag1);
    au0 = wave_reduce_sum(au0);
    au1 = wave_reduce_sum(au1);
    if (lane == 0) {
        out_act[row0]     = (ag0 / (1.0f + expf(-ag0))) * au0;
        out_act[row0 + 1] = (ag1 / (1.0f + expf(-ag1))) * au1;
    }
}

// ============================================================================
// Phase 1-G1a/J3: Split-16 GQA Group-4 Block-8 LDS Loop-Flipped Attention for M <= 16 (8K/16K/32K DFlash2 Verify)
// 1 CTA = 1 KV split x 4 query heads (sharing Bc=8 K/V in 4 KiB LDS) x 4 query tokens (loop-flipped k outer).
// 100% FP32 online softmax (exp2f + rescale skip + readfirstlane SGPR scores), deterministic combine, all 5 ISAs.
// ============================================================================

// Grid: (n_splits, n_head / 4, (M + 3) / 4), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_m16_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    const int s = blockIdx.x;
    const int group4 = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || m_base >= M) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = group4 * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const bool full_tile = (m_cnt == 4);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    constexpr float LN2   = 0.69314718055994530942f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float mi[4];
    float li[4];
    float4 oi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        mi[i] = -INFINITY;
        li[i] = 0.0f;
        oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int t_min = start_first;
    const int t_max = pos_last;
    const int total_t = t_max - t_min + 1;
    const int chunk = (total_t + n_splits - 1) / n_splits;
    const int t_lo = t_min + s * chunk;
    const int t_hi = min(t_max + 1, t_lo + chunk);
    const int n_blks = (t_hi > t_lo) ? ((t_hi - t_lo + 7) >> 3) : 0;

    for (int b = 0; b < n_blks; ++b) {
        const int tb0 = t_lo + b * 8;
        const int tb_cnt = min(8, t_hi - tb0);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k_idx = wid * 2 + u;
            if (k_idx < tb_cnt) {
                const int t = tb0 + k_idx;
                const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
                const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
                sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            }
        }
        __syncthreads();

        const bool fast_blk = full_tile && (tb_cnt == 8) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
        if (fast_blk) {
            float sc[4][8];
            float m_blk[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint2 kr = sm_k[k][lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                    const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                    sc[i][k] = s_val;
                    m_blk[i] = fmaxf(m_blk[i], s_val);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float m_new = fmaxf(mi[i], m_blk[i]);
                if (m_new > mi[i]) {
                    const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                    oi[i].x *= alpha;
                    oi[i].y *= alpha;
                    oi[i].z *= alpha;
                    oi[i].w *= alpha;
                    li[i] *= alpha;
                    mi[i] = m_new;
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint2 vr = sm_v[k][lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = exp2f(sc[i][k] - mi[i]);
                    oi[i].x = fmaf(p, vf0.x, oi[i].x);
                    oi[i].y = fmaf(p, vf0.y, oi[i].y);
                    oi[i].z = fmaf(p, vf1.x, oi[i].z);
                    oi[i].w = fmaf(p, vf1.y, oi[i].w);
                    li[i] += p;
                }
            }
        } else {
            #pragma nounroll
            for (int k = 0; k < tb_cnt; ++k) {
                const int t = tb0 + k;
                const uint2 kr = sm_k[k][lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                const uint2 vr = sm_v[k][lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= m_cnt) continue;
                    const int pos_i = pos0 + m_base + i;
                    const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                    if (t < start_i || t > pos_i) continue;
                    const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                    const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                    const float m_new = fmaxf(mi[i], s_val);
                    const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                    const float p = exp2f(s_val - m_new);
                    oi[i].x = fmaf(oi[i].x, alpha, p * vf0.x);
                    oi[i].y = fmaf(oi[i].y, alpha, p * vf0.y);
                    oi[i].z = fmaf(oi[i].z, alpha, p * vf1.x);
                    oi[i].w = fmaf(oi[i].w, alpha, p * vf1.y);
                    li[i] = fmaf(li[i], alpha, p);
                    mi[i] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int m = m_base + i;
            const size_t idx = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane == 0) {
                part_m[idx] = (li[i] > 0.0f) ? (mi[i] * LN2) : -INFINITY;
                part_l[idx] = li[i];
            }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = oi[i];
        }
    }
}

// Grid: (n_head, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_m16_split_combine(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_splits,
    int M
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= n_head || m >= M) return;
    const size_t base = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits);

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            m_max = fmaxf(m_max, part_m[base + s]);
        }
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = expf(part_m[base + s] - m_max);
            l_tot = fmaf(w, ls, l_tot);
            acc = fmaf(w, part_o[(base + s) * 128 + tid], acc);
        }
    }
    const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128 + size_t(tid);
    const float g = gate[q_off];
    out[q_off] = (acc / l_tot) / (1.0f + expf(-g));
}

// ============================================================================
// Phase 1-G2a: Device-param Decode kernels (for HIP Graph replay) & Fused FFN Pack
// ============================================================================

// 1-dev. Decode Q4_K token embedding + unweighted RMSNorm reading token = d_params[0].
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_embed_q4k_norm_dev(
    const uint8_t* __restrict__ w,
    float* __restrict__ out,
    const int* __restrict__ d_params,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    const int tid = threadIdx.x;
    const int token = d_params[0];
    const size_t row_bytes = size_t(dim / 256) * 144;
    const uint8_t* row = w + size_t(token) * row_bytes;
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const uint8_t* b = row + size_t(j >> 8) * 144;
        const float d = load_f16_align2(b);
        const float dmin = load_f16_align2(b + 2);
        const uint8_t* sc = b + 4;
        const int g = (j & 255) >> 5;
        const int l = j & 31;
        const int s = (g < 4) ? (sc[g] & 63) : ((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
        const int m = (g < 4) ? (sc[g + 4] & 63) : ((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
        const int q = (b[16 + 32 * (g >> 1) + l] >> (4 * (g & 1))) & 15;
        const float val = (d * float(s)) * float(q) - (dmin * float(m));
        out[j] = val;
        sq = fmaf(val, val, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    for (int j = tid; j < dim; j += 256) {
        out[j] *= inv;
    }
}

// 6-dev. QK-Norm + NORM RoPE + FP16 KV Cache Store reading pos = d_params[1].
// Grid: (n_head + n_kv, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_slots,
    int apply_rope,
    float eps,
    float theta
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos = d_params[1];
    const int kv_slot = (swa_slots > 0) ? (pos % swa_slots) : pos;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    float* ptr = is_q ? (q + h * 128) : (k + h * 128);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[h * 128 + tid]);
    }
}

// 7b-dev. Split-KV Group-4 GQA reading pos = d_params[1].
// Grid: (n_splits, n_head / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    const int split = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.y * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);
    const int pos = d_params[1];

    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const int total_len = pos - start + 1;
    const int chunk = (total_len + n_splits - 1) / n_splits;
    const int t_begin = start + split * chunk;
    const int t_end = min(start + (split + 1) * chunk, pos + 1);

    const float4 q4 = reinterpret_cast<const float4*>(q + h * 128)[lane];
    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_begin; t < t_end; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&k_raw.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&k_raw.y);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);

        float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
        const float score = wave_reduce_sum(dot) * kq_scale;

        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);

        const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&v_raw.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&v_raw.y);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);

        o0 = fmaf(o0, alpha, p * vf0.x);
        o1 = fmaf(o1, alpha, p * vf0.y);
        o2 = fmaf(o2, alpha, p * vf1.x);
        o3 = fmaf(o3, alpha, p * vf1.y);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
    }

    if (n_splits == 1) {
        const float inv_l = 1.0f / l_i;
        const float4 g4 = reinterpret_cast<const float4*>(gate + h * 128)[lane];
        float4 res;
        res.x = (o0 * inv_l) / (1.0f + expf(-g4.x));
        res.y = (o1 * inv_l) / (1.0f + expf(-g4.y));
        res.z = (o2 * inv_l) / (1.0f + expf(-g4.z));
        res.w = (o3 * inv_l) / (1.0f + expf(-g4.w));
        reinterpret_cast<float4*>(out + h * 128)[lane] = res;
    } else {
        const int idx = h * n_splits + split;
        if (lane == 0) {
            part_m[idx] = m_i;
            part_l[idx] = l_i;
        }
        reinterpret_cast<float4*>(part_o + size_t(idx) * 128)[lane] = make_float4(o0, o1, o2, o3);
    }
}

// 5d. Bit-exact Fused FFN Gate + Up + SwiGLU + Q8ActBlock Pack (M=1).
// Eliminates mg_pack_q8 launch and global ffn_gate write/read (52x per token).
// Grid: (N / 32, 1, 1), Block: (256, 1, 1)  [N multiple of 32]
extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_pack_q4k(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    Q8ActBlock* __restrict__ packed_out,
    int K,
    int N
) {
    __shared__ float sh_act[32];
    __shared__ int8_t qbuf[32];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x;
    const int row_base = blk * 32;
    if (row_base >= N) return;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t row_stride = size_t(nb_super) * 144;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_r = r * 8 + wid;
        const int row = row_base + local_r;
        const size_t row_off = size_t(row) * row_stride;
        const uint8_t* rw_g = wg + row_off;
        const uint8_t* rw_u = wu + row_off;
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const int g0 = p_tot << 1;
            const Q8ActBlock a0 = x[g0];
            const Q8ActBlock a1 = x[g0 + 1];
            const size_t sb_off = size_t(p_tot >> 2) * 144;
            const int pair = p_tot & 3;
            acc_g = q4k_pair_acc(rw_g + sb_off, pair, a0, a1, acc_g);
            acc_u = q4k_pair_acc(rw_u + sb_off, pair, a0, a1, acc_u);
        }
        acc_g = wave_reduce_sum(acc_g);
        acc_u = wave_reduce_sum(acc_u);
        if (lane == 0) {
            sh_act[local_r] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float v = sh_act[lane];
        const float amax = wave_reduce_max(fabsf(v));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qbuf[lane] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane < 8) {
            const int base = lane << 2;
            const uint32_t packed4 =
                (uint32_t(uint8_t(qbuf[base + 0]))) |
                (uint32_t(uint8_t(qbuf[base + 1])) << 8) |
                (uint32_t(uint8_t(qbuf[base + 2])) << 16) |
                (uint32_t(uint8_t(qbuf[base + 3])) << 24);
            packed_out[blk].qs[lane] = static_cast<int32_t>(packed4);
        }
        if (lane == 0) {
            packed_out[blk].d = d;
            packed_out[blk].s = sum_v;
        }
    }
}

// ============================================================================
// Phase 1-G3b: Bit-Exact Tree Speculation Kernels (M <= 16)
// ============================================================================

// T1. Tree-aware Batched QK-Norm + NORM RoPE (uses pos0 + tree_depth[m]) + KV store at pos0 + m.
// Grid: (n_head + n_kv, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv_tree(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ tree_depth,
    int n_head,
    int n_kv,
    int pos0,
    int swa_slots,
    int apply_rope,
    float eps,
    float theta,
    int M
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int rope_pos = pos0 + tree_depth[m];
    const int kv_pos = pos0 + m;
    const int kv_slot = (swa_slots > 0) ? (kv_pos % swa_slots) : kv_pos;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    const size_t q_off = size_t(m) * size_t(n_head) * 128 + size_t(h) * 128;
    const size_t kv_off = size_t(m) * size_t(n_kv) * 128 + size_t(h) * 128;
    float* ptr = is_q ? (q + q_off) : (k + kv_off);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(rope_pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[kv_off + size_t(tid)]);
    }
}

// T2. Tree-aware Split-KV Group-4 GQA for M <= 16 (works for n_splits = 1..16).
// Past prefix t < pos0 attends normally (SWA-clamped by pos0 + tree_depth[m]);
// Tree nodes t = pos0 + j attend iff ((tree_mask[m] >> j) & 1) != 0.
// Grid: (n_splits, n_head / 4, (M + 3) / 4), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_m16_tree_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    const int* __restrict__ tree_depth,
    const uint32_t* __restrict__ tree_mask,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    const int s = blockIdx.x;
    const int group4 = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || m_base >= M) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = group4 * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    float4 q4[4];
    int q_start[4];
    uint32_t q_mask[4];
    bool q_valid[4];
    int t_min = pos0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        q_valid[i] = (m < M);
        if (q_valid[i]) {
            const int lpos = pos0 + tree_depth[m];
            q_start[i] = (swa_window > 0 && lpos >= swa_window) ? (lpos - swa_window + 1) : 0;
            q_mask[i] = tree_mask[m];
            if (q_start[i] < t_min) t_min = q_start[i];
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q_start[i] = pos0;
            q_mask[i] = 0u;
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const int last_m = min(M - 1, m_base + 3);
    const int t_max = pos0 + last_m;
    const int total_t = t_max - t_min + 1;
    const int chunk = (total_t + n_splits - 1) / n_splits;
    const int t_lo = t_min + s * chunk;
    const int t_hi = min(t_max + 1, t_lo + chunk);

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int t = t_lo; t < t_hi; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
        const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const bool attend = (t < pos0)
                ? (t >= q_start[i])
                : (((q_mask[i] >> (t - pos0)) & 1u) != 0u);
            if (q_valid[i] && attend) {
                const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                const float score = wave_reduce_sum(dot) * kq_scale;
                const float m_new = fmaxf(m_i[i], score);
                const float alpha = (l_i[i] > 0.0f) ? expf(m_i[i] - m_new) : 0.0f;
                const float p = expf(score - m_new);
                o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                l_i[i] = fmaf(l_i[i], alpha, p);
                m_i[i] = m_new;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (q_valid[i]) {
            const int m = m_base + i;
            const size_t idx = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane == 0) {
                part_m[idx] = m_i[i];
                part_l[idx] = l_i[i];
            }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(o0[i], o1[i], o2[i], o3[i]);
        }
    }
}

// T3. In-place KV cache compaction for winning tree path (path_nodes is strictly increasing, path_nodes[i] >= i).
// Grid: (n_kv, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_compact_kv_slots(
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int* __restrict__ path_nodes,
    int n_kv,
    int pos0,
    int swa_slots,
    int count
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= n_kv) return;
    for (int i = 1; i < count; ++i) {
        const int src_n = path_nodes[i];
        if (src_n != i) {
            const int src_p = pos0 + src_n;
            const int dst_p = pos0 + i;
            const int src_slot = (swa_slots > 0) ? (src_p % swa_slots) : src_p;
            const int dst_slot = (swa_slots > 0) ? (dst_p % swa_slots) : dst_p;
            const size_t src_off = (size_t(src_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
            const size_t dst_off = (size_t(dst_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
            k_cache[dst_off] = k_cache[src_off];
            v_cache[dst_off] = v_cache[src_off];
        }
        __syncthreads();
    }
}

// T4. In-place DFlash2 feature compaction for winning tree path.
// Grid: ((feat_cols + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_compact_features(
    float* __restrict__ features,
    const int* __restrict__ path_nodes,
    int feat_cols,
    int count
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= feat_cols) return;
    for (int i = 1; i < count; ++i) {
        const int src_n = path_nodes[i];
        if (src_n != i) {
            features[size_t(i) * size_t(feat_cols) + size_t(idx)] =
                features[size_t(src_n) * size_t(feat_cols) + size_t(idx)];
        }
    }
}

// ============================================================================
// Phase 1-H1: Load-Time Q4_K 16-Row Coalesced Interleaved Repack (0 B extra VRAM)
// Layout per (tile of 16 rows, super-block sb): 9 fields x 16 rows x 16 B = 2304 B
//   field 0: 16-byte Q4_K header [d, dmin, sc0, sc1, sc2] for rows 0..15
//   field 1..8: pair 0..3 (qlo, qhi) uint4 for rows 0..15
// 100% bit-exact, 100% coalesced 256-byte bursts for both M=1 and M=16/M=32.
// ============================================================================

// Grid: (n_tiles, nb_super, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_repack_q4k_16row(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int nb_super
) {
    const int tid = threadIdx.x;
    const int r = tid & 15;
    const int f = tid >> 4;
    if (f >= 9) return;
    const int tile = blockIdx.x;
    const int sb = blockIdx.y;
    const size_t src_idx = (size_t(tile * 16 + r) * size_t(nb_super) + size_t(sb)) * 9 + size_t(f);
    const size_t dst_idx = (size_t(tile) * size_t(nb_super) + size_t(sb)) * 144 + size_t(f * 16 + r);
    dst[dst_idx] = src[src_idx];
}

__device__ static __forceinline__ float q4k_pair_acc_rp(
    uint4 hdr,
    uint4 qlo,
    uint4 qhi,
    int pair,
    const Q8ActBlock& a0,
    const Q8ActBlock& a1,
    float acc
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    const float d = dd.x;
    const float dmin = dd.y;
    const uint32_t sc0 = hdr.y;
    const uint32_t sc1 = hdr.z;
    const uint32_t sc2 = hdr.w;
    int s0, m0, s1, m1;
    if (pair < 2) {
        const int sh = pair * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (pair - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
    int dot0 = 0;
    dot0 = __builtin_amdgcn_sudot4(true, qlo.x & 0x0f0f0f0fu, true, a0.qs[0], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qlo.y & 0x0f0f0f0fu, true, a0.qs[1], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qlo.z & 0x0f0f0f0fu, true, a0.qs[2], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qlo.w & 0x0f0f0f0fu, true, a0.qs[3], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.x & 0x0f0f0f0fu, true, a0.qs[4], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.y & 0x0f0f0f0fu, true, a0.qs[5], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.z & 0x0f0f0f0fu, true, a0.qs[6], dot0, false);
    dot0 = __builtin_amdgcn_sudot4(true, qhi.w & 0x0f0f0f0fu, true, a0.qs[7], dot0, false);
    acc = fmaf(d * a0.d, float(s0 * dot0), fmaf(-dmin * float(m0), a0.s, acc));
    int dot1 = 0;
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.x >> 4) & 0x0f0f0f0fu, true, a1.qs[0], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.y >> 4) & 0x0f0f0f0fu, true, a1.qs[1], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.z >> 4) & 0x0f0f0f0fu, true, a1.qs[2], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qlo.w >> 4) & 0x0f0f0f0fu, true, a1.qs[3], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.x >> 4) & 0x0f0f0f0fu, true, a1.qs[4], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.y >> 4) & 0x0f0f0f0fu, true, a1.qs[5], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.z >> 4) & 0x0f0f0f0fu, true, a1.qs[6], dot1, false);
    dot1 = __builtin_amdgcn_sudot4(true, (qhi.w >> 4) & 0x0f0f0f0fu, true, a1.qs[7], dot1, false);
    return fmaf(d * a1.d, float(s1 * dot1), fmaf(-dmin * float(m1), a1.s, acc));
}

__device__ static __forceinline__ float q4k_leaf_gemv_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActBlock* __restrict__ x,
    int nb_pairs,
    int r_start,
    int lane16
) {
    float acc = 0.0f;
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const uint4* tsb = tile_w + size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const uint4 hdr = tsb[lane16];
        const uint4 q0 = tsb[(1 + pair * 2) * 16 + lane16];
        const uint4 q1 = tsb[(2 + pair * 2) * 16 + lane16];
        const int g0 = p_tot << 1;
        acc = q4k_pair_acc_rp(hdr, q0, q1, pair, x[g0], x[g0 + 1], acc);
    }
    return acc;
}

__device__ static __forceinline__ float reduce_sh8_1row(const float sh[8][16], int r) {
    const float c0 = sh[0][r] + sh[4][r];
    const float c1 = sh[1][r] + sh[5][r];
    const float c2 = sh[2][r] + sh[6][r];
    const float c3 = sh[3][r] + sh[7][r];
    return (c0 + c2) + (c1 + c3);
}

// Coalesced 16-row repacked M=1 GEMV (exact 32-leaf binary tree reduction order).
// Grid: (N / 16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_q4k_gemv_rp(
    const uint4* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N
) {
    __shared__ float sh[8][16];
    const int tile = blockIdx.x;
    const int n0 = tile * 16;
    if (n0 >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const uint4* tile_w = w + size_t(tile) * size_t(nb_super) * 144;

    const float a02 = q4k_leaf_gemv_rp(tile_w, x, nb_pairs, wave + half_l * 16, lane16);
    const float p02 = a02 + __shfl_xor(a02, 16, 32);
    const float a13 = q4k_leaf_gemv_rp(tile_w, x, nb_pairs, wave + 8 + half_l * 16, lane16);
    const float p13 = a13 + __shfl_xor(a13, 16, 32);
    if (half_l == 0) {
        sh[wave][lane16] = p02 + p13;
    }
    __syncthreads();
    if (tid < 16 && n0 + tid < N) {
        y[n0 + tid] = reduce_sh8_1row(sh, tid);
    }
}

// Coalesced 16-row repacked M=1 Fused Q+Gate+K+V GEMV.
// Grid: ((2*q_dim + 2*kv_dim) / 16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_qkvg_q4k_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim
) {
    __shared__ float sh[8][16];
    const int n0_global = blockIdx.x * 16;
    const uint4* w;
    float* y;
    int n0;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;

    const float a02 = q4k_leaf_gemv_rp(tile_w, x, nb_pairs, wave + half_l * 16, lane16);
    const float p02 = a02 + __shfl_xor(a02, 16, 32);
    const float a13 = q4k_leaf_gemv_rp(tile_w, x, nb_pairs, wave + 8 + half_l * 16, lane16);
    const float p13 = a13 + __shfl_xor(a13, 16, 32);
    if (half_l == 0) {
        sh[wave][lane16] = p02 + p13;
    }
    __syncthreads();
    if (tid < 16) {
        y[n0 + tid] = reduce_sh8_1row(sh, tid);
    }
}

// Coalesced 16-row repacked M=1 Fused FFN Gate+Up+SwiGLU (reads x once for both wg and wu).
// Grid: (N / 16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_q4k_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N
) {
    __shared__ float sh_g[8][16];
    __shared__ float sh_u[8][16];
    const int tile = blockIdx.x;
    const int n0 = tile * 16;
    if (n0 >= N) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t tile_off = size_t(tile) * size_t(nb_super) * 144;
    const uint4* tw_g = wg + tile_off;
    const uint4* tw_u = wu + tile_off;

    float ag02 = 0.0f, au02 = 0.0f;
    for (int p_tot = wave + half_l * 16; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const int g0 = p_tot << 1;
        const Q8ActBlock a0 = x[g0];
        const Q8ActBlock a1 = x[g0 + 1];
        const uint4* tg = tw_g + sb_off;
        const uint4* tu = tw_u + sb_off;
        ag02 = q4k_pair_acc_rp(tg[lane16], tg[(1 + pair * 2) * 16 + lane16], tg[(2 + pair * 2) * 16 + lane16], pair, a0, a1, ag02);
        au02 = q4k_pair_acc_rp(tu[lane16], tu[(1 + pair * 2) * 16 + lane16], tu[(2 + pair * 2) * 16 + lane16], pair, a0, a1, au02);
    }
    const float pg02 = ag02 + __shfl_xor(ag02, 16, 32);
    const float pu02 = au02 + __shfl_xor(au02, 16, 32);

    float ag13 = 0.0f, au13 = 0.0f;
    for (int p_tot = wave + 8 + half_l * 16; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const int g0 = p_tot << 1;
        const Q8ActBlock a0 = x[g0];
        const Q8ActBlock a1 = x[g0 + 1];
        const uint4* tg = tw_g + sb_off;
        const uint4* tu = tw_u + sb_off;
        ag13 = q4k_pair_acc_rp(tg[lane16], tg[(1 + pair * 2) * 16 + lane16], tg[(2 + pair * 2) * 16 + lane16], pair, a0, a1, ag13);
        au13 = q4k_pair_acc_rp(tu[lane16], tu[(1 + pair * 2) * 16 + lane16], tu[(2 + pair * 2) * 16 + lane16], pair, a0, a1, au13);
    }
    const float pg13 = ag13 + __shfl_xor(ag13, 16, 32);
    const float pu13 = au13 + __shfl_xor(au13, 16, 32);

    if (half_l == 0) {
        sh_g[wave][lane16] = pg02 + pg13;
        sh_u[wave][lane16] = pu02 + pu13;
    }
    __syncthreads();
    if (tid < 16 && n0 + tid < N) {
        const float g = reduce_sh8_1row(sh_g, tid);
        const float u = reduce_sh8_1row(sh_u, tid);
        out_act[n0 + tid] = (g / (1.0f + expf(-g))) * u;
    }
}

// ============================================================================
// Phase 1-H2: Device-param M<=16 Verify kernels for HIP Graph replay
// ============================================================================

// Grid: (n_head + n_kv, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv_batch_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_slots,
    int apply_rope,
    float eps,
    float theta,
    int M
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int pos0 = d_params[1];
    const int pos = pos0 + m;
    const int kv_slot = (swa_slots > 0) ? (pos % swa_slots) : pos;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    const size_t q_off = size_t(m) * size_t(n_head) * 128 + size_t(h) * 128;
    const size_t kv_off = size_t(m) * size_t(n_kv) * 128 + size_t(h) * 128;
    float* ptr = is_q ? (q + q_off) : (k + kv_off);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[kv_off + size_t(tid)]);
    }
}

// Grid: (n_head, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_batch_q4_split4_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][4];
    __shared__ float sh_l[4][4];
    __shared__ float sh_o[4][4][128];

    const int h = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (h >= n_head || m_base >= M) return;
    const int pos0 = d_params[1];
    const int kv_h = h / (n_head / n_kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4 q4[4];
    int q_pos[4];
    int q_start[4];
    bool q_valid[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        q_valid[i] = (m < M);
        q_pos[i] = pos0 + m;
        q_start[i] = (swa_window > 0 && q_pos[i] >= swa_window) ? (q_pos[i] - swa_window + 1) : 0;
        if (q_valid[i]) {
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    const int last_m = min(M - 1, m_base + 3);
    const int t_min = q_start[0];
    const int t_max = pos0 + last_m;
    const int total_t = t_max - t_min + 1;
    const int chunk = (total_t + 3) >> 2;
    const int t_lo = t_min + wid * chunk;
    const int t_hi = min(t_max + 1, t_lo + chunk);

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int t = t_lo; t < t_hi; ++t) {
        const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
        const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
        const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
        const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (q_valid[i] && t >= q_start[i] && t <= q_pos[i]) {
                const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                const float score = wave_reduce_sum(dot) * kq_scale;
                const float m_new = fmaxf(m_i[i], score);
                const float alpha = (l_i[i] > 0.0f) ? expf(m_i[i] - m_new) : 0.0f;
                const float p = expf(score - m_new);
                o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                l_i[i] = fmaf(l_i[i], alpha, p);
                m_i[i] = m_new;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (lane == 0) {
            sh_m[i][wid] = m_i[i];
            sh_l[i][wid] = l_i[i];
        }
        sh_o[i][wid][lane * 4 + 0] = o0[i];
        sh_o[i][wid][lane * 4 + 1] = o1[i];
        sh_o[i][wid][lane * 4 + 2] = o2[i];
        sh_o[i][wid][lane * 4 + 3] = o3[i];
    }
    __syncthreads();

    // Wave `wid` combines and writes query `m_base + wid` (exact same combine as mg_gqa_batch_q4_split4).
    const int m_out = m_base + wid;
    if (m_out < M) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) m_max = fmaxf(m_max, sh_m[wid][s]);
        }
        float l_tot = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) {
                const float w = expf(sh_m[wid][s] - m_max);
                l_tot = fmaf(w, sh_l[wid][s], l_tot);
                r0 = fmaf(w, sh_o[wid][s][lane * 4 + 0], r0);
                r1 = fmaf(w, sh_o[wid][s][lane * 4 + 1], r1);
                r2 = fmaf(w, sh_o[wid][s][lane * 4 + 2], r2);
                r3 = fmaf(w, sh_o[wid][s][lane * 4 + 3], r3);
            }
        }
        const float inv_l = 1.0f / l_tot;
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 * inv_l) / (1.0f + expf(-g4.x));
        res.y = (r1 * inv_l) / (1.0f + expf(-g4.y));
        res.z = (r2 * inv_l) / (1.0f + expf(-g4.z));
        res.w = (r3 * inv_l) / (1.0f + expf(-g4.w));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// Device-param exact 1-split Group-4 Causal GQA with Bc=8 LDS K/V sharing (0-bit identical to mg_gqa_split_kv(n_splits=1)).
// Grid: (n_head / 4, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_prefill_gated_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int pos = d_params[1] + m;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * 4 + wid;
    const int kv_h = (blockIdx.x * 4) / (n_head / n_kv);

    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
    const float4 q4 = (h < n_head) ? reinterpret_cast<const float4*>(q + q_off)[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int total_len = pos - start + 1;
    const int n_blks = (total_len + 7) >> 3;
    int blk_slot = (swa_slots > 0) ? (start % swa_slots) : start;

    for (int b = 0; b < n_blks; ++b) {
        const int tb_cnt = min(8, total_len - (b << 3));
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k_idx = wid * 2 + u;
            if (k_idx < tb_cnt) {
                int slot = blk_slot + k_idx;
                if (swa_slots > 0 && slot >= swa_slots) slot -= swa_slots;
                const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
                sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            }
        }
        __syncthreads();

        if (h < n_head) {
            if (tb_cnt == 8) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint2 k_raw = sm_k[k][lane];
                    const uint2 v_raw = sm_v[k][lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
                    const float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
                    const float score = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale)));
                    const float m_new = fmaxf(m_i, score);
                    float alpha = 1.0f;
                    float p;
                    if (__builtin_expect(m_new > m_i, 0)) {
                        alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                        p = 1.0f;
                    } else {
                        p = expf(score - m_new);
                    }
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));
                    o0 = fmaf(o0, alpha, p * vf0.x);
                    o1 = fmaf(o1, alpha, p * vf0.y);
                    o2 = fmaf(o2, alpha, p * vf1.x);
                    o3 = fmaf(o3, alpha, p * vf1.y);
                    l_i = fmaf(l_i, alpha, p);
                    m_i = m_new;
                }
            } else {
                for (int k = 0; k < tb_cnt; ++k) {
                    const uint2 k_raw = sm_k[k][lane];
                    const uint2 v_raw = sm_v[k][lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
                    const float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
                    const float score = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale)));
                    const float m_new = fmaxf(m_i, score);
                    float alpha = 1.0f;
                    float p;
                    if (__builtin_expect(m_new > m_i, 0)) {
                        alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                        p = 1.0f;
                    } else {
                        p = expf(score - m_new);
                    }
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));
                    o0 = fmaf(o0, alpha, p * vf0.x);
                    o1 = fmaf(o1, alpha, p * vf0.y);
                    o2 = fmaf(o2, alpha, p * vf1.x);
                    o3 = fmaf(o3, alpha, p * vf1.y);
                    l_i = fmaf(l_i, alpha, p);
                    m_i = m_new;
                }
            }
        }
        __syncthreads();
        blk_slot += 8;
        if (swa_slots > 0 && blk_slot >= swa_slots) blk_slot -= swa_slots;
    }

    if (h >= n_head) return;
    const float inv_l = 1.0f / l_i;
    const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
    float4 res;
    res.x = (o0 * inv_l) / (1.0f + expf(-g4.x));
    res.y = (o1 * inv_l) / (1.0f + expf(-g4.y));
    res.z = (o2 * inv_l) / (1.0f + expf(-g4.z));
    res.w = (o3 * inv_l) / (1.0f + expf(-g4.w));
    reinterpret_cast<float4*>(out + q_off)[lane] = res;
}

// Device-param position-canonical 4-Query KV-Shared 4-Split Exact Causal GQA (0-bit identical to mg_gqa_split_kv(n_splits=4) + combine).
// Grid: (n_head, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_split4_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][4];
    __shared__ float sh_l[4][4];
    __shared__ float sh_o[4][4][128];

    const int h = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (h >= n_head || m_base >= M) return;
    const int pos0 = d_params[1];
    const int kv_h = h / (n_head / n_kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4 q4[4];
    int q_lo[4];
    int q_hi[4];
    int t_lo = 0x7fffffff;
    int t_hi = -1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        if (m < M) {
            const int pos = pos0 + m;
            const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
            const int total_len = pos - start + 1;
            const int chunk = (total_len + 3) >> 2;
            const int lo = start + wid * chunk;
            const int hi = min(start + (wid + 1) * chunk, pos + 1);
            q_lo[i] = lo;
            q_hi[i] = hi;
            if (lo < hi) {
                if (lo < t_lo) t_lo = lo;
                if (hi > t_hi) t_hi = hi;
            }
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q_lo[i] = 0;
            q_hi[i] = 0;
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (t_lo < t_hi) {
        int slot = (swa_slots > 0) ? (t_lo % swa_slots) : t_lo;
        for (int t = t_lo; t < t_hi; ++t) {
            const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
            const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (t >= q_lo[i] && t < q_hi[i]) {
                    const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                    const float score = wave_reduce_sum(dot) * kq_scale;
                    const float m_new = fmaxf(m_i[i], score);
                    const float alpha = expf(m_i[i] - m_new);
                    const float p = expf(score - m_new);
                    o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                    o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                    o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                    o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                    l_i[i] = fmaf(l_i[i], alpha, p);
                    m_i[i] = m_new;
                }
            }
            if (swa_slots > 0) {
                if (++slot == swa_slots) slot = 0;
            } else {
                ++slot;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (lane == 0) {
            sh_m[i][wid] = m_i[i];
            sh_l[i][wid] = l_i[i];
        }
        sh_o[i][wid][lane * 4 + 0] = o0[i];
        sh_o[i][wid][lane * 4 + 1] = o1[i];
        sh_o[i][wid][lane * 4 + 2] = o2[i];
        sh_o[i][wid][lane * 4 + 3] = o3[i];
    }
    __syncthreads();

    const int m_out = m_base + wid;
    if (m_out < M) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) m_max = fmaxf(m_max, sh_m[wid][s]);
        }
        float l_sum = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ls = sh_l[wid][s];
            if (ls > 0.0f) {
                const float w = expf(sh_m[wid][s] - m_max);
                l_sum = fmaf(ls, w, l_sum);
                r0 = fmaf(sh_o[wid][s][lane * 4 + 0], w, r0);
                r1 = fmaf(sh_o[wid][s][lane * 4 + 1], w, r1);
                r2 = fmaf(sh_o[wid][s][lane * 4 + 2], w, r2);
                r3 = fmaf(sh_o[wid][s][lane * 4 + 3], w, r3);
            }
        }
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 / l_sum) * (1.0f / (1.0f + expf(-g4.x)));
        res.y = (r1 / l_sum) * (1.0f / (1.0f + expf(-g4.y)));
        res.z = (r2 / l_sum) * (1.0f / (1.0f + expf(-g4.z)));
        res.w = (r3 / l_sum) * (1.0f / (1.0f + expf(-g4.w)));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// Grid: (n_splits, n_head / 4, (M + 3) / 4), Block: (128, 1, 1)
// Exact device-param counterpart of mg_gqa_m16_split_kv (Block-8 LDS exp2f, 100% bit-exact).
extern "C" __global__ __launch_bounds__(128) void mg_gqa_m16_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    const int s = blockIdx.x;
    const int group4 = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || m_base >= M) return;
    const int pos0 = d_params[1];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = group4 * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const bool full_tile = (m_cnt == 4);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    constexpr float LN2   = 0.69314718055994530942f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float mi[4];
    float li[4];
    float4 oi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        mi[i] = -INFINITY;
        li[i] = 0.0f;
        oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int t_min = start_first;
    const int t_max = pos_last;
    const int total_t = t_max - t_min + 1;
    const int chunk = (total_t + n_splits - 1) / n_splits;
    const int t_lo = t_min + s * chunk;
    const int t_hi = min(t_max + 1, t_lo + chunk);
    const int n_blks = (t_hi > t_lo) ? ((t_hi - t_lo + 7) >> 3) : 0;

    for (int b = 0; b < n_blks; ++b) {
        const int tb0 = t_lo + b * 8;
        const int tb_cnt = min(8, t_hi - tb0);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k_idx = wid * 2 + u;
            if (k_idx < tb_cnt) {
                const int t = tb0 + k_idx;
                const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
                const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
                sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            }
        }
        __syncthreads();

        const bool fast_blk = full_tile && (tb_cnt == 8) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
        if (fast_blk) {
            float sc[4][8];
            float m_blk[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint2 kr = sm_k[k][lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                    const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                    sc[i][k] = s_val;
                    m_blk[i] = fmaxf(m_blk[i], s_val);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float m_new = fmaxf(mi[i], m_blk[i]);
                if (m_new > mi[i]) {
                    const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                    oi[i].x *= alpha;
                    oi[i].y *= alpha;
                    oi[i].z *= alpha;
                    oi[i].w *= alpha;
                    li[i] *= alpha;
                    mi[i] = m_new;
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint2 vr = sm_v[k][lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = exp2f(sc[i][k] - mi[i]);
                    oi[i].x = fmaf(p, vf0.x, oi[i].x);
                    oi[i].y = fmaf(p, vf0.y, oi[i].y);
                    oi[i].z = fmaf(p, vf1.x, oi[i].z);
                    oi[i].w = fmaf(p, vf1.y, oi[i].w);
                    li[i] += p;
                }
            }
        } else {
            #pragma nounroll
            for (int k = 0; k < tb_cnt; ++k) {
                const int t = tb0 + k;
                const uint2 kr = sm_k[k][lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                const uint2 vr = sm_v[k][lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= m_cnt) continue;
                    const int pos_i = pos0 + m_base + i;
                    const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                    if (t < start_i || t > pos_i) continue;
                    const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                    const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                    const float m_new = fmaxf(mi[i], s_val);
                    const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                    const float p = exp2f(s_val - m_new);
                    oi[i].x = fmaf(oi[i].x, alpha, p * vf0.x);
                    oi[i].y = fmaf(oi[i].y, alpha, p * vf0.y);
                    oi[i].z = fmaf(oi[i].z, alpha, p * vf1.x);
                    oi[i].w = fmaf(oi[i].w, alpha, p * vf1.y);
                    li[i] = fmaf(li[i], alpha, p);
                    mi[i] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int m = m_base + i;
            const size_t idx = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane == 0) {
                part_m[idx] = (li[i] > 0.0f) ? (mi[i] * LN2) : -INFINITY;
                part_l[idx] = li[i];
            }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = oi[i];
        }
    }
}

// Phase 1-H4: Zero-sync GPU token handoff from DFlash2 draft_out_ids -> target verify_tokens_dev.
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void mg_prepare_verify_tokens(
    int anchor,
    const uint32_t* __restrict__ draft_out_ids,
    uint32_t* __restrict__ verify_tokens_dev,
    int m
) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        verify_tokens_dev[0] = uint32_t(anchor);
    } else if (tid < m) {
        verify_tokens_dev[tid] = draft_out_ids[tid - 1];
    }
}

// Device-param DFlash2 draft kernels for fused Propose+Verify HIP Graph (0-bit identical).
// d_params[0] = anchor, d_params[1] = pos0.
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void mg_draft_init_tokens_dev(
    const int* __restrict__ d_params,
    uint32_t mask,
    uint32_t* __restrict__ tokens_dev,
    int m
) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        tokens_dev[0] = uint32_t(d_params[0]);
    } else if (tid < m) {
        tokens_dev[tid] = mask;
    }
}

// Grid: (M * heads, 1, 1), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void mg_draft_rope_dev(
    float* __restrict__ x,
    int heads,
    int width,
    const int* __restrict__ d_params,
    float base
) {
    const int first = d_params[1];
    const int row = blockIdx.x;
    const int half_width = width / 2;
    x += size_t(row) * size_t(width);
    for (int i = threadIdx.x; i < half_width; i += blockDim.x) {
        const float angle = float(first + row / heads) * powf(base, -2.0f * float(i) / float(width));
        const float c = cosf(angle), s = sinf(angle), a = x[i], b = x[i + half_width];
        x[i] = a * c - b * s;
        x[i + half_width] = a * s + b * c;
    }
}

// Phase 30-B: Fused Q + K RMSNorm + RoPE compiled with Muse's exact -ffp-contract=off math.
// Grid: (M * (q_heads + kv_heads), 1, 1), Block: (64, 1, 1) [head_dim == 128]
extern "C" __global__ __launch_bounds__(64) void mg_draft_rms_rope_qk_dev(
    float* __restrict__ q,
    const float* __restrict__ q_scale,
    int q_heads,
    float* __restrict__ k,
    const float* __restrict__ k_scale,
    int kv_heads,
    int m_rows,
    const int* __restrict__ d_params,
    float base,
    float eps
) {
    __shared__ float waves[2];
    const int bx = int(blockIdx.x);
    const int q_total = m_rows * q_heads;
    const bool is_k = bx >= q_total;
    const int row = is_k ? (bx - q_total) : bx;
    const int heads = is_k ? kv_heads : q_heads;
    const float* scale = is_k ? k_scale : q_scale;
    float* r = (is_k ? k : q) + size_t(row) * 128;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int wave = i >> 5;
    float a = r[i];
    float b = r[i + 64];
    float sq = a * a + b * b;
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
    if (lane == 0) waves[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf((waves[0] + waves[1]) / 128.0f + eps);
    a = (a * inv) * scale[i];
    b = (b * inv) * scale[i + 64];
    const int first = d_params[1];
    const float angle = float(first + row / heads) * powf(base, -2.0f * float(i) / 128.0f);
    const float c = cosf(angle);
    const float s = sinf(angle);
    r[i] = a * c - b * s;
    r[i + 64] = a * s + b * c;
}

// Grid: (heads, rows, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_draft_attention_fast_dev(
    const float* __restrict__ q,
    const __half* __restrict__ hk,
    const __half* __restrict__ hv,
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    float* __restrict__ out,
    int heads,
    int kv,
    int head,
    const int* __restrict__ d_params,
    int rows,
    int window
) {
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][128];

    const int first = d_params[1];
    const int h = blockIdx.x;
    const int t_q = blockIdx.y;
    const int g = h / (heads / kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int lo = max(0, first + t_q - window + 1);
    const int length = first + rows - lo;
    const int chunk = (length + 3) >> 2;
    const int j_lo = wid * chunk;
    const int j_hi = min(length, j_lo + chunk);

    const size_t q_off = (size_t(t_q) * size_t(heads) + size_t(h)) * 128;
    const float4 q4 = reinterpret_cast<const float4*>(q + q_off)[lane];
    const float scale = rsqrtf(float(head));

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    if (j_lo < j_hi) {
        int ring_slot = (lo + j_lo) % window;
        for (int j = j_lo; j < j_hi; ++j) {
            const int p = lo + j;
            float2 kf0, kf1, vf0, vf1;
            if (p < first) {
                const size_t base = (size_t(ring_slot) * size_t(kv) + size_t(g)) * 128;
                const uint2 kr = reinterpret_cast<const uint2*>(hk + base)[lane];
                kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                const uint2 vr = reinterpret_cast<const uint2*>(hv + base)[lane];
                vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                if (++ring_slot == window) ring_slot = 0;
            } else {
                const size_t base = (size_t(p - first) * size_t(kv) + size_t(g)) * 128;
                const float4 kr = reinterpret_cast<const float4*>(bk + base)[lane];
                kf0 = make_float2(__half2float(__float2half(kr.x)), __half2float(__float2half(kr.y)));
                kf1 = make_float2(__half2float(__float2half(kr.z)), __half2float(__float2half(kr.w)));
                const float4 vr = reinterpret_cast<const float4*>(bv + base)[lane];
                vf0 = make_float2(__half2float(__float2half(vr.x)), __half2float(__float2half(vr.y)));
                vf1 = make_float2(__half2float(__float2half(vr.z)), __half2float(__float2half(vr.w)));
            }
            const float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
            const float score = wave_reduce_sum(dot) * scale;
            const float m_new = fmaxf(m_i, score);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float w = expf(score - m_new);
            o0 = fmaf(o0, alpha, w * vf0.x);
            o1 = fmaf(o1, alpha, w * vf0.y);
            o2 = fmaf(o2, alpha, w * vf1.x);
            o3 = fmaf(o3, alpha, w * vf1.y);
            l_i = fmaf(l_i, alpha, w);
            m_i = m_new;
        }
    }

    if (lane == 0) {
        sh_m[wid] = m_i;
        sh_l[wid] = l_i;
    }
    sh_o[wid][lane * 4 + 0] = o0;
    sh_o[wid][lane * 4 + 1] = o1;
    sh_o[wid][lane * 4 + 2] = o2;
    sh_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    if (wid == 0) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[s] > 0.0f) m_max = fmaxf(m_max, sh_m[s]);
        }
        float l_tot = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[s] > 0.0f) {
                const float w = expf(sh_m[s] - m_max);
                l_tot = fmaf(w, sh_l[s], l_tot);
                r0 = fmaf(w, sh_o[s][lane * 4 + 0], r0);
                r1 = fmaf(w, sh_o[s][lane * 4 + 1], r1);
                r2 = fmaf(w, sh_o[s][lane * 4 + 2], r2);
                r3 = fmaf(w, sh_o[s][lane * 4 + 3], r3);
            }
        }
        const float inv_l = 1.0f / l_tot;
        reinterpret_cast<float4*>(out + q_off)[lane] = make_float4(r0 * inv_l, r1 * inv_l, r2 * inv_l, r3 * inv_l);
    }
}

// Grid: ((k * k + 127) / 128, M - 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_dflash_lattice_bf16_dev(
    const float* __restrict__ logits,
    const int* __restrict__ ids,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ prev_bf16,
    const uint16_t* __restrict__ next_bf16,
    float* __restrict__ lattice,
    int vocab,
    int rank,
    int k,
    const int* __restrict__ d_params
) {
    const int anchor = d_params[0];
    const int t = blockIdx.y + 1;
    const int pair = blockIdx.x * 128 + threadIdx.x;
    if (pair >= k * k) return;
    const int i = pair / k;
    const int j = pair % k;
    const int prior = (t == 1) ? anchor : ids[(t - 1) * k + i];
    const int id = ids[t * k + j];
    const uint16_t* prow = prev_bf16 + size_t(prior) * size_t(rank);
    const uint16_t* nrow = next_bf16 + size_t(id) * size_t(rank);
    const float* grow = gate + size_t(t) * size_t(rank);
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) {
        sum = fmaf(bf16_to_f32(nrow[r]), grow[r] * bf16_to_f32(prow[r]), sum);
    }
    lattice[(t - 1) * k * k + pair] = sum + logits[size_t(t) * size_t(vocab) + size_t(id)];
}

// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void mg_prepare_verify_tokens_dev(
    const int* __restrict__ d_params,
    const uint32_t* __restrict__ draft_out_ids,
    uint32_t* __restrict__ verify_tokens_dev,
    int m
) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        verify_tokens_dev[0] = uint32_t(d_params[0]);
    } else if (tid < m) {
        verify_tokens_dev[tid] = draft_out_ids[tid - 1];
    }
}

// Phase 1-H5/J2: Transposed 16-token coalesced Q8ActBlock layout (640 B = 16 * 40 B, 0 extra VRAM).
// d_half / s_half split by even/odd token lane (half_l = 0/1) so WMMA kernels load all 8 scales
// directly via L1 broadcast (ZERO __shfl / ds_bpermute instructions!).
struct Q8ActTile16 {
    float d_half[2][8];
    float s_half[2][8];
    uint4 q0[16];
    uint4 q1[16];
};

// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_rms_norm_pack_batch_t16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    Q8ActTile16* __restrict__ packed,
    int M,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    __shared__ int8_t qbuf[256];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* xm = x + size_t(m) * size_t(dim);
    const int nblk = dim >> 5;
    const int mt = m >> 4;
    const int ml = m & 15;
    Q8ActTile16* pt = packed + size_t(mt) * size_t(nblk);
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = xm[j];
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    for (int blk = wid; blk < nblk; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = xm[idx] * inv * w[idx];
        const float amax = wave_reduce_max(fabsf(v));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane == 0) {
            const int base = wid << 5;
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = base + (k << 2);
                p[k] = (uint32_t(uint8_t(qbuf[b + 0]))) |
                       (uint32_t(uint8_t(qbuf[b + 1])) << 8) |
                       (uint32_t(uint8_t(qbuf[b + 2])) << 16) |
                       (uint32_t(uint8_t(qbuf[b + 3])) << 24);
            }
            const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
            const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
            pt[blk].d_half[ml & 1][ml >> 1] = d;
            pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
            pt[blk].q0[ml] = vq0;
            pt[blk].q1[ml] = vq1;
            if (m == M - 1) {
                for (int pad = ml + 1; pad < 16; ++pad) {
                    pt[blk].d_half[pad & 1][pad >> 1] = d;
                    pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                    pt[blk].q0[pad] = vq0;
                    pt[blk].q1[pad] = vq1;
                }
            }
        }
    }
}

// Fused post-norm residual add + next RMSNorm + Tile-16 Q8 pack (eliminates 104 launches & 34 MB residual round-trips/round).
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_post_norm_add_rms_pack_batch_t16(
    const float* __restrict__ branch,
    const float* __restrict__ post_w,
    float* __restrict__ residual,
    const float* __restrict__ next_w,
    Q8ActTile16* __restrict__ packed,
    int M,
    int dim,
    float eps
) {
    __shared__ float sh_b[8];
    __shared__ float sh_r[8];
    __shared__ int8_t qbuf[256];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* bm = branch + size_t(m) * size_t(dim);
    float* rm = residual + size_t(m) * size_t(dim);
    float sq_b = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = bm[j];
        sq_b = fmaf(v, v, sq_b);
    }
    const float total_sq_b = block256_reduce_sum(sq_b, sh_b);
    const float inv_b = rsqrtf(total_sq_b / float(dim) + 1e-8f);
    float sq_r = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float r = rm[j] + bm[j] * inv_b * post_w[j];
        rm[j] = r;
        sq_r = fmaf(r, r, sq_r);
    }
    const float total_sq_r = block256_reduce_sum(sq_r, sh_r);
    const float inv_r = rsqrtf(total_sq_r / float(dim) + eps);
    const int nblk = dim >> 5;
    const int mt = m >> 4;
    const int ml = m & 15;
    Q8ActTile16* pt = packed + size_t(mt) * size_t(nblk);
    for (int blk = wid; blk < nblk; blk += 8) {
        const int idx = (blk << 5) + lane;
        const float v = rm[idx] * inv_r * next_w[idx];
        const float amax = wave_reduce_max(fabsf(v));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane == 0) {
            const int base = wid << 5;
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = base + (k << 2);
                p[k] = (uint32_t(uint8_t(qbuf[b + 0]))) |
                       (uint32_t(uint8_t(qbuf[b + 1])) << 8) |
                       (uint32_t(uint8_t(qbuf[b + 2])) << 16) |
                       (uint32_t(uint8_t(qbuf[b + 3])) << 24);
            }
            const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
            const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
            pt[blk].d_half[ml & 1][ml >> 1] = d;
            pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
            pt[blk].q0[ml] = vq0;
            pt[blk].q1[ml] = vq1;
            if (m == M - 1) {
                for (int pad = ml + 1; pad < 16; ++pad) {
                    pt[blk].d_half[pad & 1][pad >> 1] = d;
                    pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                    pt[blk].q0[pad] = vq0;
                    pt[blk].q1[pad] = vq1;
                }
            }
        }
    }
}

// Grid: (dim / 256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_pack_q8_batch_t16(
    const float* __restrict__ x,
    Q8ActTile16* __restrict__ packed,
    int M,
    int dim
) {
    __shared__ int8_t qbuf[256];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x * 8 + wid;
    const int idx = (blk << 5) + lane;
    if (idx >= dim) return;
    const float* xm = x + size_t(m) * size_t(dim);
    const int nblk = dim >> 5;
    const int mt = m >> 4;
    const int ml = m & 15;
    Q8ActTile16* pt = packed + size_t(mt) * size_t(nblk);
    const float v = xm[idx];
    const float amax = wave_reduce_max(fabsf(v));
    const float sum_v = wave_reduce_sum(v);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qbuf[tid] = static_cast<int8_t>(rintf(v * id));
    __syncwarp();
    if (lane == 0) {
        const int base = wid << 5;
        uint32_t p[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int b = base + (k << 2);
            p[k] = (uint32_t(uint8_t(qbuf[b + 0]))) |
                   (uint32_t(uint8_t(qbuf[b + 1])) << 8) |
                   (uint32_t(uint8_t(qbuf[b + 2])) << 16) |
                   (uint32_t(uint8_t(qbuf[b + 3])) << 24);
        }
        const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
        const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
        pt[blk].d_half[ml & 1][ml >> 1] = d;
        pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
        pt[blk].q0[ml] = vq0;
        pt[blk].q1[ml] = vq1;
        if (m == M - 1) {
            for (int pad = ml + 1; pad < 16; ++pad) {
                pt[blk].d_half[pad & 1][pad >> 1] = d;
                pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                pt[blk].q0[pad] = vq0;
                pt[blk].q1[pad] = vq1;
            }
        }
    }
}

// Phase 30-B: Fused DFlash 2 Conv(side=0, taps=2) + Q8ActTile16 Pack (eliminates 10 launches & 6.5 MB self.conv traffic/round).
// Grid: (dim / 256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_draft_conv_pack_t16(
    const float* __restrict__ x,
    const float* __restrict__ coeff,
    const float* __restrict__ conv_base,
    Q8ActTile16* __restrict__ packed,
    int M,
    int dim,
    int group
) {
    __shared__ int8_t qbuf[256];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x * 8 + wid;
    const int c = (blk << 5) + lane;
    if (c >= dim) return;
    const int groups = dim / group;
    const int grp_idx = c / group;
    float v = 0.0f;
    for (int j = 0; j < 2 && j <= m; ++j) {
        const float w = conv_base[size_t(j) * size_t(dim) + size_t(c)]
                      + coeff[size_t((m * 4) + j) * size_t(groups) + size_t(grp_idx)];
        v = fmaf(w, x[size_t(m - j) * size_t(dim) + size_t(c)], v);
    }
    const int nblk = dim >> 5;
    const int mt = m >> 4;
    const int ml = m & 15;
    Q8ActTile16* pt = packed + size_t(mt) * size_t(nblk);
    const float amax = wave_reduce_max(fabsf(v));
    const float sum_v = wave_reduce_sum(v);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qbuf[tid] = static_cast<int8_t>(rintf(v * id));
    __syncwarp();
    if (lane == 0) {
        const int base = wid << 5;
        uint32_t p[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int b = base + (k << 2);
            p[k] = (uint32_t(uint8_t(qbuf[b + 0]))) |
                   (uint32_t(uint8_t(qbuf[b + 1])) << 8) |
                   (uint32_t(uint8_t(qbuf[b + 2])) << 16) |
                   (uint32_t(uint8_t(qbuf[b + 3])) << 24);
        }
        const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
        const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
        pt[blk].d_half[ml & 1][ml >> 1] = d;
        pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
        pt[blk].q0[ml] = vq0;
        pt[blk].q1[ml] = vq1;
        if (m == M - 1) {
            for (int pad = ml + 1; pad < 16; ++pad) {
                pt[blk].d_half[pad & 1][pad >> 1] = d;
                pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                pt[blk].q0[pad] = vq0;
                pt[blk].q1[pad] = vq1;
            }
        }
    }
}

// Phase 1-J1: Exact FP32 4:1 GQA KV-Shared 4-Query-per-Wave Loop-Flipped Block-8 LDS Online Softmax.
// - All 4 query heads sharing kv_h cooperatively load Bc=8 K/V into 4 KiB LDS (zero cross-wave
//   reduction, zero smem.red, 128 threads/WG -> high occupancy across 1,024 WGs at M=512).
// - Flipped loop (k outer, i=0..3 inner) loads & converts each K/V vector ONCE for all 4 queries
//   (4x fewer LDS reads & half2->float2 conversions), with wave-uniform scores in SGPRs via readfirstlane.
// Grid: (n_head / 4, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_batch_g4_q8(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    const int group4 = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    const int wid_h = threadIdx.x >> 5; // 0..3 (4 query heads in this group)
    const int lane = threadIdx.x & 31;
    const int h = group4 * 4 + wid_h;
    if (h >= n_head || m_base >= M) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const bool full_tile = (m_cnt == 4);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float mi[4];
    float li[4];
    float4 oi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        mi[i] = -INFINITY;
        li[i] = 0.0f;
        oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int t_min = start_first;
    const int t_max = pos_last;
    const int total_t = t_max - t_min + 1;
    const int n_blks = (total_t + 7) >> 3;

    for (int b = 0; b < n_blks; ++b) {
        const int tb0 = t_min + b * 8;
        const int tb_cnt = min(8, t_max + 1 - tb0);
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int k_idx = wid_h * 2 + u;
            if (k_idx < tb_cnt) {
                const int t = tb0 + k_idx;
                const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
                const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
                sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            }
        }
        __syncthreads();

        const bool fast_blk = full_tile && (tb_cnt == 8) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
        if (fast_blk) {
            float sc[4][8];
            float m_blk[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint2 kr = sm_k[k][lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                    const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                    sc[i][k] = s_val;
                    m_blk[i] = fmaxf(m_blk[i], s_val);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float m_new = fmaxf(mi[i], m_blk[i]);
                if (m_new > mi[i]) {
                    const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                    oi[i].x *= alpha;
                    oi[i].y *= alpha;
                    oi[i].z *= alpha;
                    oi[i].w *= alpha;
                    li[i] *= alpha;
                    mi[i] = m_new;
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint2 vr = sm_v[k][lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = exp2f(sc[i][k] - mi[i]);
                    oi[i].x = fmaf(p, vf0.x, oi[i].x);
                    oi[i].y = fmaf(p, vf0.y, oi[i].y);
                    oi[i].z = fmaf(p, vf1.x, oi[i].z);
                    oi[i].w = fmaf(p, vf1.y, oi[i].w);
                    li[i] += p;
                }
            }
        } else {
            #pragma nounroll
            for (int k = 0; k < tb_cnt; ++k) {
                const int t = tb0 + k;
                const uint2 kr = sm_k[k][lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                const uint2 vr = sm_v[k][lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= m_cnt) continue;
                    const int pos_i = pos0 + m_base + i;
                    const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                    if (t < start_i || t > pos_i) continue;
                    const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                    const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                    const float m_new = fmaxf(mi[i], s_val);
                    const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                    const float p = exp2f(s_val - m_new);
                    oi[i].x = fmaf(oi[i].x, alpha, p * vf0.x);
                    oi[i].y = fmaf(oi[i].y, alpha, p * vf0.y);
                    oi[i].z = fmaf(oi[i].z, alpha, p * vf1.x);
                    oi[i].w = fmaf(oi[i].w, alpha, p * vf1.y);
                    li[i] = fmaf(li[i], alpha, p);
                    mi[i] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const float inv_l = 1.0f / li[i];
            const size_t q_off = (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128;
            const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
            float4 res;
            res.x = (oi[i].x * inv_l) / (1.0f + expf(-g4.x));
            res.y = (oi[i].y * inv_l) / (1.0f + expf(-g4.y));
            res.z = (oi[i].z * inv_l) / (1.0f + expf(-g4.z));
            res.w = (oi[i].w * inv_l) / (1.0f + expf(-g4.w));
            reinterpret_cast<float4*>(out + q_off)[lane] = res;
        }
    }
}

// ============================================================================
// Phase 23.5-A: Position-Canonical 0-Bit Exact Long GQA (>= 513 active tokens)
//   - Absolute Global-Block-8 (`b = t >> 3`) cyclic assignment `(b & 15) == s`
//     across 16 splits: block membership depends ONLY on global block index `b`
//     (zero SWA/Global split-boundary drift across 4-query tiles, >99% all_full).
//   - Split-KV (m=1 & Verify m=2..16): 4 query heads/CTA (Block=128, 4 KB LDS,
//     Grid=(16, n_head/4, (M+3)/4) = 512 WG for m=16 / 128 WG for m=1, full 96-CU
//     utilization on RX 7900 XTX, zero modulo inside KV loop).
//   - Combine: Block=32 (1 wave/CTA, float4/lane coalesced, single-sided exp2f).
//   - Prefill (m=16..512): 4 query heads/CTA (Block=128, 12 KB LDS) loop
//     s=0..15 with identical `(b & 15) == s` + single-sided online split merge
//     (0 B global scratch, 0-bit identical to m=1 and Verify from 513 to 128K).
// ============================================================================

__device__ __forceinline__ void mg_gqa_exact_long_split_kv_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];

    const int s = blockIdx.x;
    const int group4 = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || m_base >= M) return;
    const int wid = threadIdx.x >> 5;   // 0..3 (4 query heads sharing 1 kv_head)
    const int lane = threadIdx.x & 31;
    const int h = group4 * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float mi[4];
    float li[4];
    float4 oi[4];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        mi[i] = -INFINITY;
        li[i] = 0.0f;
        oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int b_min = start_first >> 3;
    const int b_max = (pos_last >> 3) + 1;
    const int b_first = b_min + ((s - (b_min & 15)) & 15);

    if (b_first < b_max) {
        int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);

        for (int b = b_first; b < b_max; b += 16) {
            const int tb0 = b * 8;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int k_idx = wid * 2 + u;
                const int t_load = tb0 + k_idx;
                if (t_load >= start_first && t_load <= pos_last) {
                    int sl = slot + k_idx;
                    if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                    const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                    sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                    sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                }
            }
            __syncthreads();

            const bool all_full = (m_cnt == 4) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
            if (all_full) {
                float sc[4][8];
                float m_blk[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint2 kr = sm_k[k][lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                        const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                        sc[i][k] = s_val;
                        m_blk[i] = fmaxf(m_blk[i], s_val);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float m_new = fmaxf(mi[i], m_blk[i]);
                    if (m_new > mi[i]) {
                        const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                        oi[i].x *= alpha;
                        oi[i].y *= alpha;
                        oi[i].z *= alpha;
                        oi[i].w *= alpha;
                        li[i] *= alpha;
                        mi[i] = m_new;
                    }
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint2 vr = sm_v[k][lane];
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float p = exp2f(sc[i][k] - mi[i]);
                        oi[i].x = fmaf(p, vf0.x, oi[i].x);
                        oi[i].y = fmaf(p, vf0.y, oi[i].y);
                        oi[i].z = fmaf(p, vf1.x, oi[i].z);
                        oi[i].w = fmaf(p, vf1.y, oi[i].w);
                        li[i] += p;
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= m_cnt) continue;
                    const int pos_i = pos0 + m_base + i;
                    const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                    if (tb0 + 7 < start_i || tb0 > pos_i) continue;
                    float sc_k[8];
                    float m_blk = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int t = tb0 + k;
                        if (t >= start_i && t <= pos_i) {
                            const uint2 kr = sm_k[k][lane];
                            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                            const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                            const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                            sc_k[k] = s_val;
                            m_blk = fmaxf(m_blk, s_val);
                        } else {
                            sc_k[k] = -INFINITY;
                        }
                    }
                    const float m_new = fmaxf(mi[i], m_blk);
                    if (m_new > mi[i]) {
                        const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                        oi[i].x *= alpha;
                        oi[i].y *= alpha;
                        oi[i].z *= alpha;
                        oi[i].w *= alpha;
                        li[i] *= alpha;
                        mi[i] = m_new;
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int t = tb0 + k;
                        if (t >= start_i && t <= pos_i) {
                            const uint2 vr = sm_v[k][lane];
                            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                            const float p = exp2f(sc_k[k] - mi[i]);
                            oi[i].x = fmaf(p, vf0.x, oi[i].x);
                            oi[i].y = fmaf(p, vf0.y, oi[i].y);
                            oi[i].z = fmaf(p, vf1.x, oi[i].z);
                            oi[i].w = fmaf(p, vf1.y, oi[i].w);
                            li[i] += p;
                        }
                    }
                }
            }
            __syncthreads();

            if (swa_slots > 0) {
                slot += 128;
                if (slot >= swa_slots) slot -= swa_slots;
            } else {
                slot += 128;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int m = m_base + i;
            const size_t idx = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane == 0) {
                part_m[idx] = (li[i] > 0.0f) ? mi[i] : -INFINITY;
                part_l[idx] = li[i];
            }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = oi[i];
        }
    }
}

// Grid: (n_splits, n_head / 4, (M + 3) / 4), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_long_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    mg_gqa_exact_long_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, pos0, swa_window, swa_slots, n_splits, kq_scale, M
    );
}

// Device-param counterpart for HIP Graph replay (m=1 decode graph & m=4..16 verify/propose graphs).
// Grid: (n_splits, n_head / 4, (M + 3) / 4), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_long_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    mg_gqa_exact_long_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, d_params[1], swa_window, swa_slots, n_splits, kq_scale, M
    );
}

// Ascending log2-domain online split combine + sigmoid gate (Block=32 float4, single-sided exp2f,
// 0-bit identical to mg_gqa_exact_long_prefill).
// Grid: (n_head, M, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void mg_gqa_exact_long_combine(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_splits,
    int M
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    if (h >= n_head || m >= M) return;
    const size_t base = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits);

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float4 o_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float ms = part_m[base + s];
            const float4 os = reinterpret_cast<const float4*>(part_o + (base + s) * 128)[lane];
            if (l_acc == 0.0f) {
                m_acc = ms;
                l_acc = ls;
                o_acc = os;
            } else if (ms > m_acc) {
                const float a = exp2f(m_acc - ms);
                l_acc = fmaf(l_acc, a, ls);
                o_acc.x = fmaf(o_acc.x, a, os.x);
                o_acc.y = fmaf(o_acc.y, a, os.y);
                o_acc.z = fmaf(o_acc.z, a, os.z);
                o_acc.w = fmaf(o_acc.w, a, os.w);
                m_acc = ms;
            } else {
                const float b = exp2f(ms - m_acc);
                l_acc = fmaf(ls, b, l_acc);
                o_acc.x = fmaf(os.x, b, o_acc.x);
                o_acc.y = fmaf(os.y, b, o_acc.y);
                o_acc.z = fmaf(os.z, b, o_acc.z);
                o_acc.w = fmaf(os.w, b, o_acc.w);
            }
        }
    }
    const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
    const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
    float4 res;
    res.x = (o_acc.x / l_acc) * (1.0f / (1.0f + expf(-g4.x)));
    res.y = (o_acc.y / l_acc) * (1.0f / (1.0f + expf(-g4.y)));
    res.z = (o_acc.z / l_acc) * (1.0f / (1.0f + expf(-g4.z)));
    res.w = (o_acc.w / l_acc) * (1.0f / (1.0f + expf(-g4.w)));
    reinterpret_cast<float4*>(out + q_off)[lane] = res;
}

// Single-pass Prefill counterpart (0 B global scratch, 12 KB LDS, Block=128): loops splits s=0..n_splits-1
// inside CTA with identical `(b & 15) == s` + single-sided online split fold (0-bit identical to split_kv + combine).
// Grid: (n_head / 4, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_long_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint2 sm_k[8][32];
    __shared__ uint2 sm_v[8][32];
    __shared__ float4 sh_o_acc[4][4][32];

    const int group4 = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (m_base >= M) return;
    const int wid = threadIdx.x >> 5;   // 0..3 (4 query heads)
    const int lane = threadIdx.x & 31;
    const int h = group4 * 4 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float m_acc[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        sh_o_acc[wid][i][lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int b_min = start_first >> 3;
    const int b_max = (pos_last >> 3) + 1;

    for (int s = 0; s < n_splits; ++s) {
        float mi[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        float li[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float4 oi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        const int b_first = b_min + ((s - (b_min & 15)) & 15);
        if (b_first < b_max) {
            int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);
            for (int b = b_first; b < b_max; b += 16) {
                const int tb0 = b * 8;
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int k_idx = wid * 2 + u;
                    const int t_load = tb0 + k_idx;
                    if (t_load >= start_first && t_load <= pos_last) {
                        int sl = slot + k_idx;
                        if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                        const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                        sm_k[k_idx][lane] = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                        sm_v[k_idx][lane] = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                    }
                }
                __syncthreads();

                const bool all_full = (m_cnt == 4) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
                if (all_full) {
                    float sc[4][8];
                    float m_blk[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint2 kr = sm_k[k][lane];
                        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                            const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                            sc[i][k] = s_val;
                            m_blk[i] = fmaxf(m_blk[i], s_val);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float m_new = fmaxf(mi[i], m_blk[i]);
                        if (m_new > mi[i]) {
                            const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                            oi[i].x *= alpha;
                            oi[i].y *= alpha;
                            oi[i].z *= alpha;
                            oi[i].w *= alpha;
                            li[i] *= alpha;
                            mi[i] = m_new;
                        }
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint2 vr = sm_v[k][lane];
                        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float p = exp2f(sc[i][k] - mi[i]);
                            oi[i].x = fmaf(p, vf0.x, oi[i].x);
                            oi[i].y = fmaf(p, vf0.y, oi[i].y);
                            oi[i].z = fmaf(p, vf1.x, oi[i].z);
                            oi[i].w = fmaf(p, vf1.y, oi[i].w);
                            li[i] += p;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i >= m_cnt) continue;
                        const int pos_i = pos0 + m_base + i;
                        const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                        if (tb0 + 7 < start_i || tb0 > pos_i) continue;
                        float sc_k[8];
                        float m_blk = -INFINITY;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int t = tb0 + k;
                            if (t >= start_i && t <= pos_i) {
                                const uint2 kr = sm_k[k][lane];
                                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                                const float dot = fmaf(qv[i].x, kf0.x, fmaf(qv[i].y, kf0.y, fmaf(qv[i].z, kf1.x, qv[i].w * kf1.y)));
                                const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum(dot) * kq_scale_log2)));
                                sc_k[k] = s_val;
                                m_blk = fmaxf(m_blk, s_val);
                            } else {
                                sc_k[k] = -INFINITY;
                            }
                        }
                        const float m_new = fmaxf(mi[i], m_blk);
                        if (m_new > mi[i]) {
                            const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                            oi[i].x *= alpha;
                            oi[i].y *= alpha;
                            oi[i].z *= alpha;
                            oi[i].w *= alpha;
                            li[i] *= alpha;
                            mi[i] = m_new;
                        }
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int t = tb0 + k;
                            if (t >= start_i && t <= pos_i) {
                                const uint2 vr = sm_v[k][lane];
                                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                                const float p = exp2f(sc_k[k] - mi[i]);
                                oi[i].x = fmaf(p, vf0.x, oi[i].x);
                                oi[i].y = fmaf(p, vf0.y, oi[i].y);
                                oi[i].z = fmaf(p, vf1.x, oi[i].z);
                                oi[i].w = fmaf(p, vf1.y, oi[i].w);
                                li[i] += p;
                            }
                        }
                    }
                }
                __syncthreads();

                if (swa_slots > 0) {
                    slot += 128;
                    if (slot >= swa_slots) slot -= swa_slots;
                } else {
                    slot += 128;
                }
            }
        }

        // Fold split s into ascending online accumulator (identical to mg_gqa_exact_long_combine).
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m_cnt && li[i] > 0.0f) {
                const float ms = mi[i];
                const float ls = li[i];
                if (l_acc[i] == 0.0f) {
                    m_acc[i] = ms;
                    l_acc[i] = ls;
                    sh_o_acc[wid][i][lane] = oi[i];
                } else if (ms > m_acc[i]) {
                    const float a = exp2f(m_acc[i] - ms);
                    float4 prev = sh_o_acc[wid][i][lane];
                    prev.x = fmaf(prev.x, a, oi[i].x);
                    prev.y = fmaf(prev.y, a, oi[i].y);
                    prev.z = fmaf(prev.z, a, oi[i].z);
                    prev.w = fmaf(prev.w, a, oi[i].w);
                    sh_o_acc[wid][i][lane] = prev;
                    l_acc[i] = fmaf(l_acc[i], a, ls);
                    m_acc[i] = ms;
                } else {
                    const float b = exp2f(ms - m_acc[i]);
                    float4 prev = sh_o_acc[wid][i][lane];
                    prev.x = fmaf(oi[i].x, b, prev.x);
                    prev.y = fmaf(oi[i].y, b, prev.y);
                    prev.z = fmaf(oi[i].z, b, prev.z);
                    prev.w = fmaf(oi[i].w, b, prev.w);
                    sh_o_acc[wid][i][lane] = prev;
                    l_acc[i] = fmaf(ls, b, l_acc[i]);
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const float4 o_fin = sh_o_acc[wid][i][lane];
            const size_t q_off = (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128;
            const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
            float4 res;
            res.x = (o_fin.x / l_acc[i]) * (1.0f / (1.0f + expf(-g4.x)));
            res.y = (o_fin.y / l_acc[i]) * (1.0f / (1.0f + expf(-g4.y)));
            res.z = (o_fin.z / l_acc[i]) * (1.0f / (1.0f + expf(-g4.z)));
            res.w = (o_fin.w / l_acc[i]) * (1.0f / (1.0f + expf(-g4.w)));
            reinterpret_cast<float4*>(out + q_off)[lane] = res;
        }
    }
}

// ============================================================================
// Phase 26-C (Priority 3): Fast 0-Bit Exact Long GQA Prefill (v2)
// - 8 query heads sharing 1 kv_head per CTA (Block=256 -> 2x fewer global K/V loads,
//   1 K/V row per wave vs 2, requires (n_head / n_kv) % 8 == 0; Muse has 16:1 GQA)
// - Batched 4-way RDNA3 DPP + ds_swizzle + permlanex16 wave_reduce_sum (cuts 20
//   sequential ds_bpermute_b32 stalls down to 2 s_waitcnts; 0-bit identical xor 16->8->4->2->1)
// - Parallel Wave32 exp2f (all 32 (i,k) scores exponentiated in ONE v_exp_f32 per Bc=8 block ->
//   32x fewer transcendental instructions, 0-bit identical!)
// - Accumulates o_acc in registers instead of 16 KB LDS -> only 5 KB total LDS!
// Grid: (n_head / 8, (M + 3) / 4, 1), Block: (256, 1, 1)
// ============================================================================

__device__ static __forceinline__ float shfl_xor16_fast(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    const int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false));
#else
    return __shfl_xor(v, 16, 32);
#endif
}

__device__ static __forceinline__ float shfl_xor8_fast(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    const int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0xfedcba98u, 0x76543210u, false, false));
#else
    return __shfl_xor(v, 8, 32);
#endif
}

__device__ static __forceinline__ float shfl_xor4_fast(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    const int vi = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlane16(vi, vi, 0x32107654u, 0xba98fedcu, false, false));
#else
    return __shfl_xor(v, 4, 32);
#endif
}

__device__ static __forceinline__ float shfl_xor2_fast(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
#else
    return __shfl_xor(v, 2, 32);
#endif
}

__device__ static __forceinline__ float shfl_xor1_fast(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
#else
    return __shfl_xor(v, 1, 32);
#endif
}

__device__ static __forceinline__ float wave_reduce_sum_fast(float v) {
    v += shfl_xor16_fast(v);
    v += shfl_xor8_fast(v);
    v += shfl_xor4_fast(v);
    v += shfl_xor2_fast(v);
    v += shfl_xor1_fast(v);
    return v;
}

__device__ static __forceinline__ void wave_reduce_sum_fast4(
    float& v0, float& v1, float& v2, float& v3
) {
    v0 += shfl_xor16_fast(v0);
    v1 += shfl_xor16_fast(v1);
    v2 += shfl_xor16_fast(v2);
    v3 += shfl_xor16_fast(v3);

    const float t0_8 = shfl_xor8_fast(v0);
    const float t1_8 = shfl_xor8_fast(v1);
    const float t2_8 = shfl_xor8_fast(v2);
    const float t3_8 = shfl_xor8_fast(v3);
    v0 += t0_8; v1 += t1_8; v2 += t2_8; v3 += t3_8;

    const float t0_4 = shfl_xor4_fast(v0);
    const float t1_4 = shfl_xor4_fast(v1);
    const float t2_4 = shfl_xor4_fast(v2);
    const float t3_4 = shfl_xor4_fast(v3);
    v0 += t0_4; v1 += t1_4; v2 += t2_4; v3 += t3_4;

    v0 += shfl_xor2_fast(v0);
    v1 += shfl_xor2_fast(v1);
    v2 += shfl_xor2_fast(v2);
    v3 += shfl_xor2_fast(v3);

    v0 += shfl_xor1_fast(v0);
    v1 += shfl_xor1_fast(v1);
    v2 += shfl_xor1_fast(v2);
    v3 += shfl_xor1_fast(v3);
}

__device__ static __forceinline__ void lds_barrier_gqa() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ static __forceinline__ void wave_reduce_sum_fast8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7
) {
    v0 += shfl_xor16_fast(v0); v1 += shfl_xor16_fast(v1);
    v2 += shfl_xor16_fast(v2); v3 += shfl_xor16_fast(v3);
    v4 += shfl_xor16_fast(v4); v5 += shfl_xor16_fast(v5);
    v6 += shfl_xor16_fast(v6); v7 += shfl_xor16_fast(v7);

    const float t0_8 = shfl_xor8_fast(v0), t1_8 = shfl_xor8_fast(v1);
    const float t2_8 = shfl_xor8_fast(v2), t3_8 = shfl_xor8_fast(v3);
    const float t4_8 = shfl_xor8_fast(v4), t5_8 = shfl_xor8_fast(v5);
    const float t6_8 = shfl_xor8_fast(v6), t7_8 = shfl_xor8_fast(v7);
    v0 += t0_8; v1 += t1_8; v2 += t2_8; v3 += t3_8;
    v4 += t4_8; v5 += t5_8; v6 += t6_8; v7 += t7_8;

    const float t0_4 = shfl_xor4_fast(v0), t1_4 = shfl_xor4_fast(v1);
    const float t2_4 = shfl_xor4_fast(v2), t3_4 = shfl_xor4_fast(v3);
    const float t4_4 = shfl_xor4_fast(v4), t5_4 = shfl_xor4_fast(v5);
    const float t6_4 = shfl_xor4_fast(v6), t7_4 = shfl_xor4_fast(v7);
    v0 += t0_4; v1 += t1_4; v2 += t2_4; v3 += t3_4;
    v4 += t4_4; v5 += t5_4; v6 += t6_4; v7 += t7_4;

    v0 += shfl_xor2_fast(v0); v1 += shfl_xor2_fast(v1);
    v2 += shfl_xor2_fast(v2); v3 += shfl_xor2_fast(v3);
    v4 += shfl_xor2_fast(v4); v5 += shfl_xor2_fast(v5);
    v6 += shfl_xor2_fast(v6); v7 += shfl_xor2_fast(v7);

    v0 += shfl_xor1_fast(v0); v1 += shfl_xor1_fast(v1);
    v2 += shfl_xor1_fast(v2); v3 += shfl_xor1_fast(v3);
    v4 += shfl_xor1_fast(v4); v5 += shfl_xor1_fast(v5);
    v6 += shfl_xor1_fast(v6); v7 += shfl_xor1_fast(v7);
}

// Phase 26-C v4: Fast 0-Bit Exact Long GQA Prefill (8 heads/CTA x 4 queries/wave, 3 WGs/CU!)
// - Pre-converts K/V FP16->FP32 ONCE per wave into float4 LDS (8x fewer conversions,
//   ZERO v_fma_mix_f32 -> unlocks RDNA3 v_dual_fmac_f32 2x FMA throughput!)
// - LDS-only barrier on gfx11 eliminates buffer_gl0_inv L0 cache flushes inside KV loop
// - 2-key batched 8-way RDNA3 permlanex16 + ds_swizzle + v_add_f32_dpp wave reduction
//   (cuts ds_swizzle s_waitcnt stalls in HALF: 16 -> 8 per Bc=8 block!)
// - Single Wave32 exp2f computes ALL 32 (k,i) probabilities + float4 broadcast read
// - Compact m_cnt=4 + o_acc in registers + m_acc/l_acc in LDS -> <=120 VGPRs = 3 WGs/CU!
// Grid: (n_head / 8, (M + 3) / 4, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 8) void mg_gqa_exact_long_prefill_v2(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ float4 sm_k[8][32];
    __shared__ float4 sm_v[8][32];
    __shared__ float sm_sc[8][32];
    __shared__ float sm_m_acc[8][4];
    __shared__ float sm_l_acc[8][4];

    const int group8 = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (m_base >= M) return;
    const int wid = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);   // 0..7 (8 query heads sharing 1 kv_head)
    const int lane = threadIdx.x & 31;
    const int h = group8 * 8 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float4 o_acc[4];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        o_acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (lane < 4) {
        sm_m_acc[wid][lane] = -INFINITY;
        sm_l_acc[wid][lane] = 0.0f;
    }
    __syncwarp();

    const int b_min = start_first >> 3;
    const int b_max = (pos_last >> 3) + 1;

    for (int s = 0; s < n_splits; ++s) {
        float mi[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        float li[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float4 oi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        const int b_first = b_min + ((s - (b_min & 15)) & 15);
        if (b_first < b_max) {
            int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);

            for (int b = b_first; b < b_max; b += 16) {
                const int tb0 = b * 8;
                const int t_load = tb0 + wid;
                if (t_load >= start_first && t_load <= pos_last) {
                    int sl = slot + wid;
                    if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                    const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                    const uint2 kr = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                    sm_k[wid][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                    const uint2 vr = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                    sm_v[wid][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
                }
                lds_barrier_gqa();

                const bool all_full = (m_cnt == 4) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
                if (all_full) {
                    float m_blk0 = -INFINITY, m_blk1 = -INFINITY, m_blk2 = -INFINITY, m_blk3 = -INFINITY;
                    #pragma unroll
                    for (int k2 = 0; k2 < 8; k2 += 2) {
                        const float4 kf0 = sm_k[k2 + 0][lane];
                        const float4 kf1 = sm_k[k2 + 1][lane];
                        // Phased across 8 independent dots for RDNA3 v_dual_mul_f32 / v_dual_fmac_f32 (0-bit exact order!)
                        float d0 = qv[0].w * kf0.w, d1 = qv[1].w * kf0.w, d2 = qv[2].w * kf0.w, d3 = qv[3].w * kf0.w;
                        float e0 = qv[0].w * kf1.w, e1 = qv[1].w * kf1.w, e2 = qv[2].w * kf1.w, e3 = qv[3].w * kf1.w;
                        d0 = fmaf(qv[0].z, kf0.z, d0); d1 = fmaf(qv[1].z, kf0.z, d1);
                        d2 = fmaf(qv[2].z, kf0.z, d2); d3 = fmaf(qv[3].z, kf0.z, d3);
                        e0 = fmaf(qv[0].z, kf1.z, e0); e1 = fmaf(qv[1].z, kf1.z, e1);
                        e2 = fmaf(qv[2].z, kf1.z, e2); e3 = fmaf(qv[3].z, kf1.z, e3);
                        d0 = fmaf(qv[0].y, kf0.y, d0); d1 = fmaf(qv[1].y, kf0.y, d1);
                        d2 = fmaf(qv[2].y, kf0.y, d2); d3 = fmaf(qv[3].y, kf0.y, d3);
                        e0 = fmaf(qv[0].y, kf1.y, e0); e1 = fmaf(qv[1].y, kf1.y, e1);
                        e2 = fmaf(qv[2].y, kf1.y, e2); e3 = fmaf(qv[3].y, kf1.y, e3);
                        d0 = fmaf(qv[0].x, kf0.x, d0); d1 = fmaf(qv[1].x, kf0.x, d1);
                        d2 = fmaf(qv[2].x, kf0.x, d2); d3 = fmaf(qv[3].x, kf0.x, d3);
                        e0 = fmaf(qv[0].x, kf1.x, e0); e1 = fmaf(qv[1].x, kf1.x, e1);
                        e2 = fmaf(qv[2].x, kf1.x, e2); e3 = fmaf(qv[3].x, kf1.x, e3);
                        wave_reduce_sum_fast8(d0, d1, d2, d3, e0, e1, e2, e3);
                        const float s0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d0 * kq_scale_log2)));
                        const float s1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d1 * kq_scale_log2)));
                        const float s2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d2 * kq_scale_log2)));
                        const float s3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d3 * kq_scale_log2)));
                        const float r0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e0 * kq_scale_log2)));
                        const float r1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e1 * kq_scale_log2)));
                        const float r2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e2 * kq_scale_log2)));
                        const float r3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e3 * kq_scale_log2)));
                        if (lane < 8) {
                            const float sv = (lane == 0) ? s0 : (lane == 1) ? s1 : (lane == 2) ? s2 : (lane == 3) ? s3
                                           : (lane == 4) ? r0 : (lane == 5) ? r1 : (lane == 6) ? r2 : r3;
                            sm_sc[wid][k2 * 4 + lane] = sv;
                        }
                        m_blk0 = fmaxf(m_blk0, fmaxf(s0, r0));
                        m_blk1 = fmaxf(m_blk1, fmaxf(s1, r1));
                        m_blk2 = fmaxf(m_blk2, fmaxf(s2, r2));
                        m_blk3 = fmaxf(m_blk3, fmaxf(s3, r3));
                    }
                    const float m_blk[4] = { m_blk0, m_blk1, m_blk2, m_blk3 };
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float m_new = fmaxf(mi[i], m_blk[i]);
                        if (m_new > mi[i]) {
                            const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                            oi[i].x *= alpha;
                            oi[i].y *= alpha;
                            oi[i].z *= alpha;
                            oi[i].w *= alpha;
                            li[i] *= alpha;
                            mi[i] = m_new;
                        }
                    }
                    __syncwarp();
                    // Single Wave32 exp2f computes ALL 32 (k,i) probabilities!
                    {
                        const int my_i = lane & 3;
                        const float my_m = (my_i == 0) ? mi[0] : (my_i == 1) ? mi[1] : (my_i == 2) ? mi[2] : mi[3];
                        sm_sc[wid][lane] = exp2f(sm_sc[wid][lane] - my_m);
                    }
                    __syncwarp();
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float4 vf = sm_v[k][lane];
                        const float4 p = *reinterpret_cast<const float4*>(&sm_sc[wid][k * 4]);
                        oi[0].x = fmaf(p.x, vf.x, oi[0].x); oi[0].y = fmaf(p.x, vf.y, oi[0].y);
                        oi[0].z = fmaf(p.x, vf.z, oi[0].z); oi[0].w = fmaf(p.x, vf.w, oi[0].w);
                        oi[1].x = fmaf(p.y, vf.x, oi[1].x); oi[1].y = fmaf(p.y, vf.y, oi[1].y);
                        oi[1].z = fmaf(p.y, vf.z, oi[1].z); oi[1].w = fmaf(p.y, vf.w, oi[1].w);
                        oi[2].x = fmaf(p.z, vf.x, oi[2].x); oi[2].y = fmaf(p.z, vf.y, oi[2].y);
                        oi[2].z = fmaf(p.z, vf.z, oi[2].z); oi[2].w = fmaf(p.z, vf.w, oi[2].w);
                        oi[3].x = fmaf(p.w, vf.x, oi[3].x); oi[3].y = fmaf(p.w, vf.y, oi[3].y);
                        oi[3].z = fmaf(p.w, vf.z, oi[3].z); oi[3].w = fmaf(p.w, vf.w, oi[3].w);
                        li[0] += p.x; li[1] += p.y; li[2] += p.z; li[3] += p.w;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i >= m_cnt) continue;
                        const int pos_i = pos0 + m_base + i;
                        const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                        if (tb0 + 7 < start_i || tb0 > pos_i) continue;
                        float sc_k[8];
                        float m_blk = -INFINITY;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int t = tb0 + k;
                            if (t >= start_i && t <= pos_i) {
                                const float4 kf = sm_k[k][lane];
                                const float dot = fmaf(qv[i].x, kf.x, fmaf(qv[i].y, kf.y, fmaf(qv[i].z, kf.z, qv[i].w * kf.w)));
                                const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum_fast(dot) * kq_scale_log2)));
                                sc_k[k] = s_val;
                                m_blk = fmaxf(m_blk, s_val);
                            } else {
                                sc_k[k] = -INFINITY;
                            }
                        }
                        const float m_new = fmaxf(mi[i], m_blk);
                        if (m_new > mi[i]) {
                            const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                            oi[i].x *= alpha;
                            oi[i].y *= alpha;
                            oi[i].z *= alpha;
                            oi[i].w *= alpha;
                            li[i] *= alpha;
                            mi[i] = m_new;
                        }
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int t = tb0 + k;
                            if (t >= start_i && t <= pos_i) {
                                const float4 vf = sm_v[k][lane];
                                const float p = exp2f(sc_k[k] - mi[i]);
                                oi[i].x = fmaf(p, vf.x, oi[i].x);
                                oi[i].y = fmaf(p, vf.y, oi[i].y);
                                oi[i].z = fmaf(p, vf.z, oi[i].z);
                                oi[i].w = fmaf(p, vf.w, oi[i].w);
                                li[i] += p;
                            }
                        }
                    }
                }
                lds_barrier_gqa();

                if (swa_slots > 0) {
                    slot += 128;
                    if (slot >= swa_slots) slot -= swa_slots;
                } else {
                    slot += 128;
                }
            }
        }

        // Fold split s into ascending online accumulator (0-bit identical to mg_gqa_exact_long_combine).
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m_cnt && li[i] > 0.0f) {
                const float ms = mi[i];
                const float ls = li[i];
                const float ma = sm_m_acc[wid][i];
                const float la = sm_l_acc[wid][i];
                if (la == 0.0f) {
                    if (lane == 0) {
                        sm_m_acc[wid][i] = ms;
                        sm_l_acc[wid][i] = ls;
                    }
                    o_acc[i] = oi[i];
                } else if (ms > ma) {
                    const float a = exp2f(ma - ms);
                    o_acc[i].x = fmaf(o_acc[i].x, a, oi[i].x);
                    o_acc[i].y = fmaf(o_acc[i].y, a, oi[i].y);
                    o_acc[i].z = fmaf(o_acc[i].z, a, oi[i].z);
                    o_acc[i].w = fmaf(o_acc[i].w, a, oi[i].w);
                    if (lane == 0) {
                        sm_l_acc[wid][i] = fmaf(la, a, ls);
                        sm_m_acc[wid][i] = ms;
                    }
                } else {
                    const float b = exp2f(ms - ma);
                    o_acc[i].x = fmaf(oi[i].x, b, o_acc[i].x);
                    o_acc[i].y = fmaf(oi[i].y, b, o_acc[i].y);
                    o_acc[i].z = fmaf(oi[i].z, b, o_acc[i].z);
                    o_acc[i].w = fmaf(oi[i].w, b, o_acc[i].w);
                    if (lane == 0) {
                        sm_l_acc[wid][i] = fmaf(ls, b, la);
                    }
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const float la = sm_l_acc[wid][i];
            const size_t q_off = (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128;
            const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
            float4 res;
            res.x = (o_acc[i].x / la) * (1.0f / (1.0f + expf(-g4.x)));
            res.y = (o_acc[i].y / la) * (1.0f / (1.0f + expf(-g4.y)));
            res.z = (o_acc[i].z / la) * (1.0f / (1.0f + expf(-g4.z)));
            res.w = (o_acc[i].w / la) * (1.0f / (1.0f + expf(-g4.w)));
            reinterpret_cast<float4*>(out + q_off)[lane] = res;
        }
    }
}

// ============================================================================
// Phase 28-A v3: 8-Way Reduce-Scatter Butterfly + Double-Buffered LDS +
// Software-Pipelined KV Prefetch + Diagonal VOPD P*V Pure-FP32 0-Bit Exact GQA
// - Keeps v2's low LDS bandwidth (16 ds_load_b128/Bc=8, 4 queries/wave, 8 heads/CTA)
// - 8-way Reduce-Scatter Butterfly slashes Q*K wave-reduction ops 3.3x:
//     permlanex16: 32->16, permlane16: 64->12, dpp: 64->8, readfirstlane: 32->4!
// - Double-buffered LDS sm_k[2][8][32] + sm_v[2][8][32] (17.4 KB <= 128 KB/6 WGs)
//   cuts s_barrier in HALF (2 -> 1 per Bc=8 block!)
// - Software-pipelined global KV prefetch hides HBM/L3 latency behind Q*K + P*V
// - Bank-conflict-free diagonal VOPD P*V pairing unlocks 2x v_dual_fmac_f32!
// - 100% 0-bit identical IEEE-754 operation tree to M=1 on all 5 ISAs!
// Grid: (n_head / 8, (M + 3) / 4, 1), Block: (256, 1, 1)
// ============================================================================
__device__ static __forceinline__ float wave_reduce_scatter_8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    int lane
) {
    const bool b4 = (lane & 16) != 0;
    const float k0 = b4 ? v4 : v0, s0 = b4 ? v0 : v4;
    const float k1 = b4 ? v5 : v1, s1 = b4 ? v1 : v5;
    const float k2 = b4 ? v6 : v2, s2 = b4 ? v2 : v6;
    const float k3 = b4 ? v7 : v3, s3 = b4 ? v3 : v7;
    const float a0 = k0 + shfl_xor16_fast(s0);
    const float a1 = k1 + shfl_xor16_fast(s1);
    const float a2 = k2 + shfl_xor16_fast(s2);
    const float a3 = k3 + shfl_xor16_fast(s3);

    const bool b3 = (lane & 8) != 0;
    const float m0 = b3 ? a2 : a0, t0 = b3 ? a0 : a2;
    const float m1 = b3 ? a3 : a1, t1 = b3 ? a1 : a3;
    const float p0 = m0 + shfl_xor8_fast(t0);
    const float p1 = m1 + shfl_xor8_fast(t1);

    const bool b2 = (lane & 4) != 0;
    const float q0 = b2 ? p1 : p0, u0 = b2 ? p0 : p1;
    float c = q0 + shfl_xor4_fast(u0);
    c += shfl_xor2_fast(c);
    c += shfl_xor1_fast(c);
    return c;
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1200__)
extern "C" __global__ __launch_bounds__(256, 12) void mg_gqa_exact_long_prefill_v3(
#else
extern "C" __global__ __launch_bounds__(256, 8) void mg_gqa_exact_long_prefill_v3(
#endif
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ float4 sm_k[2][8][32];
    __shared__ float4 sm_v[2][8][32];
    __shared__ float sm_sc[8][32];
    __shared__ float sm_m_acc[8][4];
    __shared__ float sm_l_acc[8][4];

    const int group8 = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (m_base >= M) return;
    const int wid = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);   // 0..7 (8 query heads sharing 1 kv_head)
    const int lane = threadIdx.x & 31;
    const int h = group8 * 8 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos0 + m_base + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float4 o_acc[4];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        o_acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (lane < 4) {
        sm_m_acc[wid][lane] = -INFINITY;
        sm_l_acc[wid][lane] = 0.0f;
    }
    __syncwarp();

    const int b_min = start_first >> 3;
    const int b_max = (pos_last >> 3) + 1;

    auto load_kv_reg = [&](int b_idx, int slot_b, uint2& kr_out, uint2& vr_out) {
        const int t_load = b_idx * 8 + wid;
        if (t_load >= start_first && t_load <= pos_last) {
            int sl = slot_b + wid;
            if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
            const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
            kr_out = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            vr_out = reinterpret_cast<const uint2*>(v_cache + base)[lane];
        }
    };

    auto store_kv_lds = [&](int buf_idx, int b_idx, const uint2& kr, const uint2& vr) {
        const int t_load = b_idx * 8 + wid;
        if (t_load >= start_first && t_load <= pos_last) {
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
            sm_k[buf_idx][wid][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
            sm_v[buf_idx][wid][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        }
    };

    for (int s = 0; s < n_splits; ++s) {
        float mi[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
        float li[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float4 oi[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        const int b_first = b_min + ((s - (b_min & 15)) & 15);
        if (b_first < b_max) {
            int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);
            int cur = 0;
            {
                uint2 kr0 = make_uint2(0, 0), vr0 = make_uint2(0, 0);
                load_kv_reg(b_first, slot, kr0, vr0);
                store_kv_lds(0, b_first, kr0, vr0);
                lds_barrier_gqa();
            }

            for (int b = b_first; b < b_max; b += 16) {
                const int b_next = b + 16;
                int slot_next = slot + 128;
                if (swa_slots > 0 && slot_next >= swa_slots) slot_next -= swa_slots;
                uint2 kr_next = make_uint2(0, 0), vr_next = make_uint2(0, 0);
                if (b_next < b_max) {
                    load_kv_reg(b_next, slot_next, kr_next, vr_next);
                }

                const int tb0 = b * 8;
                const bool all_full = (m_cnt == 4) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
                if (all_full) {
                    float m_blk_q = -INFINITY;
                    #pragma unroll
                    for (int k2 = 0; k2 < 8; k2 += 2) {
                        const float4 kf0 = sm_k[cur][k2 + 0][lane];
                        const float4 kf1 = sm_k[cur][k2 + 1][lane];
                        // Phased 8-dot Q*K for RDNA3 v_dual_mul_f32 / v_dual_fmac_f32 (0-bit exact order!)
                        float d0 = qv[0].w * kf0.w, d1 = qv[1].w * kf0.w, d2 = qv[2].w * kf0.w, d3 = qv[3].w * kf0.w;
                        float e0 = qv[0].w * kf1.w, e1 = qv[1].w * kf1.w, e2 = qv[2].w * kf1.w, e3 = qv[3].w * kf1.w;
                        d0 = fmaf(qv[0].z, kf0.z, d0); d1 = fmaf(qv[1].z, kf0.z, d1);
                        d2 = fmaf(qv[2].z, kf0.z, d2); d3 = fmaf(qv[3].z, kf0.z, d3);
                        e0 = fmaf(qv[0].z, kf1.z, e0); e1 = fmaf(qv[1].z, kf1.z, e1);
                        e2 = fmaf(qv[2].z, kf1.z, e2); e3 = fmaf(qv[3].z, kf1.z, e3);
                        d0 = fmaf(qv[0].y, kf0.y, d0); d1 = fmaf(qv[1].y, kf0.y, d1);
                        d2 = fmaf(qv[2].y, kf0.y, d2); d3 = fmaf(qv[3].y, kf0.y, d3);
                        e0 = fmaf(qv[0].y, kf1.y, e0); e1 = fmaf(qv[1].y, kf1.y, e1);
                        e2 = fmaf(qv[2].y, kf1.y, e2); e3 = fmaf(qv[3].y, kf1.y, e3);
                        d0 = fmaf(qv[0].x, kf0.x, d0); d1 = fmaf(qv[1].x, kf0.x, d1);
                        d2 = fmaf(qv[2].x, kf0.x, d2); d3 = fmaf(qv[3].x, kf0.x, d3);
                        e0 = fmaf(qv[0].x, kf1.x, e0); e1 = fmaf(qv[1].x, kf1.x, e1);
                        e2 = fmaf(qv[2].x, kf1.x, e2); e3 = fmaf(qv[3].x, kf1.x, e3);

                        const float c = wave_reduce_scatter_8(d0, d1, d2, d3, e0, e1, e2, e3, lane);
                        const float sv = c * kq_scale_log2;
                        if ((lane & 3) == 0) {
                            sm_sc[wid][k2 * 4 + (lane >> 2)] = sv;
                        }
                        m_blk_q = fmaxf(m_blk_q, sv);
                    }
                    m_blk_q = fmaxf(m_blk_q, shfl_xor16_fast(m_blk_q));
                    const float m_blk[4] = {
                        __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m_blk_q), 0)),
                        __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m_blk_q), 4)),
                        __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m_blk_q), 8)),
                        __int_as_float(__builtin_amdgcn_readlane(__float_as_int(m_blk_q), 12))
                    };
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float m_new = fmaxf(mi[i], m_blk[i]);
                        if (m_new > mi[i]) {
                            const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                            oi[i].x *= alpha;
                            oi[i].y *= alpha;
                            oi[i].z *= alpha;
                            oi[i].w *= alpha;
                            li[i] *= alpha;
                            mi[i] = m_new;
                        }
                    }
                    __syncwarp();
                    // Single Wave32 exp2f computes ALL 32 (k,i) probabilities!
                    {
                        const int my_i = lane & 3;
                        const float my_m = (my_i == 0) ? mi[0] : (my_i == 1) ? mi[1] : (my_i == 2) ? mi[2] : mi[3];
                        sm_sc[wid][lane] = exp2f(sm_sc[wid][lane] - my_m);
                    }
                    __syncwarp();
                    // Bank-conflict-free diagonal VOPD P*V pairing (2x v_dual_fmac_f32!)
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float4 vf = sm_v[cur][k][lane];
                        const float4 p = *reinterpret_cast<const float4*>(&sm_sc[wid][k * 4]);
                        oi[0].x = fmaf(p.x, vf.x, oi[0].x); oi[1].y = fmaf(p.y, vf.y, oi[1].y);
                        oi[0].y = fmaf(p.x, vf.y, oi[0].y); oi[1].x = fmaf(p.y, vf.x, oi[1].x);
                        oi[0].z = fmaf(p.x, vf.z, oi[0].z); oi[1].w = fmaf(p.y, vf.w, oi[1].w);
                        oi[0].w = fmaf(p.x, vf.w, oi[0].w); oi[1].z = fmaf(p.y, vf.z, oi[1].z);
                        oi[2].x = fmaf(p.z, vf.x, oi[2].x); oi[3].y = fmaf(p.w, vf.y, oi[3].y);
                        oi[2].y = fmaf(p.z, vf.y, oi[2].y); oi[3].x = fmaf(p.w, vf.x, oi[3].x);
                        oi[2].z = fmaf(p.z, vf.z, oi[2].z); oi[3].w = fmaf(p.w, vf.w, oi[3].w);
                        oi[2].w = fmaf(p.z, vf.w, oi[2].w); oi[3].z = fmaf(p.w, vf.z, oi[3].z);
                        li[0] += p.x; li[1] += p.y; li[2] += p.z; li[3] += p.w;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if (i >= m_cnt) continue;
                        const int pos_i = pos0 + m_base + i;
                        const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                        if (tb0 + 7 < start_i || tb0 > pos_i) continue;
                        float m_blk = -INFINITY;
                        #pragma unroll 1
                        for (int k = 0; k < 8; ++k) {
                            const int t = tb0 + k;
                            if (t >= start_i && t <= pos_i) {
                                const float4 kf = sm_k[cur][k][lane];
                                const float dot = fmaf(qv[i].x, kf.x, fmaf(qv[i].y, kf.y, fmaf(qv[i].z, kf.z, qv[i].w * kf.w)));
                                const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum_fast(dot) * kq_scale_log2)));
                                if (lane == 0) sm_sc[wid][k] = s_val;
                                m_blk = fmaxf(m_blk, s_val);
                            } else {
                                if (lane == 0) sm_sc[wid][k] = -INFINITY;
                            }
                        }
                        const float m_new = fmaxf(mi[i], m_blk);
                        if (m_new > mi[i]) {
                            const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                            oi[i].x *= alpha;
                            oi[i].y *= alpha;
                            oi[i].z *= alpha;
                            oi[i].w *= alpha;
                            li[i] *= alpha;
                            mi[i] = m_new;
                        }
                        __syncwarp();
                        #pragma unroll 1
                        for (int k = 0; k < 8; ++k) {
                            const int t = tb0 + k;
                            if (t >= start_i && t <= pos_i) {
                                const float4 vf = sm_v[cur][k][lane];
                                const float p = exp2f(sm_sc[wid][k] - mi[i]);
                                oi[i].x = fmaf(p, vf.x, oi[i].x);
                                oi[i].y = fmaf(p, vf.y, oi[i].y);
                                oi[i].z = fmaf(p, vf.z, oi[i].z);
                                oi[i].w = fmaf(p, vf.w, oi[i].w);
                                li[i] += p;
                            }
                        }
                    }
                }

                // Store prefetched KV into alternate buffer (no barrier needed before write!)
                const int nxt = cur ^ 1;
                if (b_next < b_max) {
                    store_kv_lds(nxt, b_next, kr_next, vr_next);
                }
                // Single barrier per Bc=8 block finishes reads on cur AND writes on nxt!
                lds_barrier_gqa();
                cur = nxt;
                slot = slot_next;
            }
        }

        // Fold split s into ascending online accumulator (0-bit identical to mg_gqa_exact_long_combine).
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < m_cnt && li[i] > 0.0f) {
                const float ms = mi[i];
                const float ls = li[i];
                const float ma = sm_m_acc[wid][i];
                const float la = sm_l_acc[wid][i];
                if (la == 0.0f) {
                    if (lane == 0) {
                        sm_m_acc[wid][i] = ms;
                        sm_l_acc[wid][i] = ls;
                    }
                    o_acc[i] = oi[i];
                } else if (ms > ma) {
                    const float a = exp2f(ma - ms);
                    o_acc[i].x = fmaf(o_acc[i].x, a, oi[i].x);
                    o_acc[i].y = fmaf(o_acc[i].y, a, oi[i].y);
                    o_acc[i].z = fmaf(o_acc[i].z, a, oi[i].z);
                    o_acc[i].w = fmaf(o_acc[i].w, a, oi[i].w);
                    if (lane == 0) {
                        sm_l_acc[wid][i] = fmaf(la, a, ls);
                        sm_m_acc[wid][i] = ms;
                    }
                } else {
                    const float b = exp2f(ms - ma);
                    o_acc[i].x = fmaf(oi[i].x, b, o_acc[i].x);
                    o_acc[i].y = fmaf(oi[i].y, b, o_acc[i].y);
                    o_acc[i].z = fmaf(oi[i].z, b, o_acc[i].z);
                    o_acc[i].w = fmaf(oi[i].w, b, o_acc[i].w);
                    if (lane == 0) {
                        sm_l_acc[wid][i] = fmaf(ls, b, la);
                    }
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const float la = sm_l_acc[wid][i];
            const size_t q_off = (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128;
            const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
            float4 res;
            res.x = (o_acc[i].x / la) * (1.0f / (1.0f + expf(-g4.x)));
            res.y = (o_acc[i].y / la) * (1.0f / (1.0f + expf(-g4.y)));
            res.z = (o_acc[i].z / la) * (1.0f / (1.0f + expf(-g4.z)));
            res.w = (o_acc[i].w / la) * (1.0f / (1.0f + expf(-g4.w)));
            reinterpret_cast<float4*>(out + q_off)[lane] = res;
        }
    }
}

// ============================================================================
// Phase 26-E (Priority 5): 0-Bit Exact Long GQA Verify v2 + In-Graph Adaptive
// 2-Branch 0-Bit Tree (cur_split in {0, 12}, CTA-uniform, 0 B extra VRAM!)
// ============================================================================

// E1. Warp-parallel GPU-autonomous DFlash2 draft walk + adaptive 2-branch split
// selector + verify token preparation inside the SAME fused Propose+Verify Graph!
// d_params: [0]=anchor, [1]=pos0, [2]=tree_enable, [3]=cur_split (GPU-written: 0 or 12).
// out_ids[16]: when cur_split==0, [0..rows-2]=spine, [15]=0;
//              when cur_split==12, [0..10]=Branch A (11), [11..14]=Branch B (4), [15]=12.
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void mg_draft_walk_tree_dev(
    const int* __restrict__ ids,
    const float* __restrict__ lattice,
    int* __restrict__ d_params,
    uint32_t* __restrict__ out_ids,
    uint32_t* __restrict__ verify_tokens_dev,
    int k,
    int rows,
    int verify_m,
    float p1_thresh,
    float p2_min
) {
    __shared__ int sh_b1;
    __shared__ int sh_b2;
    __shared__ float sh_mx;

    const int tid = threadIdx.x;
    const float* sc1 = lattice; // t = 1, prior = 0

    if (tid == 0) {
        int b1 = 0;
        float s1 = sc1[0];
        for (int j = 1; j < k; ++j) {
            if (sc1[j] > s1) {
                s1 = sc1[j];
                b1 = j;
            }
        }
        const int id1 = ids[k + b1];
        int b2 = -1;
        float s2 = -INFINITY;
        for (int j = 0; j < k; ++j) {
            if (j != b1 && ids[k + j] != id1 && sc1[j] > s2) {
                s2 = sc1[j];
                b2 = j;
            }
        }
        sh_b1 = b1;
        sh_b2 = b2;
        sh_mx = s1;
    }
    __syncwarp();

    const float mx = sh_mx;
    float my_sum = 0.0f;
    for (int j = tid; j < k; j += 32) {
        my_sum += expf(sc1[j] - mx);
    }
    const float tot = wave_reduce_sum_fast(my_sum);

    if (tid == 0) {
        const int b1 = sh_b1;
        const int b2 = sh_b2;
        const float p1 = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
        const float p2 = (tot > 0.0f && b2 >= 0) ? (expf(sc1[b2] - mx) / tot) : 0.0f;
        const int tree_enable = d_params[2];
        const bool do_tree = (tree_enable != 0) && (verify_m == 16) && (rows >= 16)
            && (b2 >= 0) && (p1 < p1_thresh) && (p2 >= p2_min);
        const int split = do_tree ? 12 : 0;
        d_params[3] = split;

        const uint32_t anchor = uint32_t(d_params[0]);
        verify_tokens_dev[0] = anchor;

        const int a_steps = do_tree ? 11 : (rows - 1);
        int prior_a = b1;
        const uint32_t id_a0 = uint32_t(ids[k + b1]);
        out_ids[0] = id_a0;
        if (verify_m > 1) verify_tokens_dev[1] = id_a0;

        for (int t = 2; t <= a_steps; ++t) {
            const float* sc = lattice + ((t - 1) * k + prior_a) * k;
            int best = 0;
            float bs = sc[0];
            for (int j = 1; j < k; ++j) {
                if (sc[j] > bs) {
                    bs = sc[j];
                    best = j;
                }
            }
            const uint32_t tok = uint32_t(ids[t * k + best]);
            out_ids[t - 1] = tok;
            if (t < verify_m) verify_tokens_dev[t] = tok;
            prior_a = best;
        }

        if (do_tree) {
            int prior_b = b2;
            const uint32_t id_b0 = uint32_t(ids[k + b2]);
            out_ids[11] = id_b0;
            verify_tokens_dev[12] = id_b0;
            for (int t = 2; t <= 4; ++t) {
                const float* sc = lattice + ((t - 1) * k + prior_b) * k;
                int best = 0;
                float bs = sc[0];
                for (int j = 1; j < k; ++j) {
                    if (sc[j] > bs) {
                        bs = sc[j];
                        best = j;
                    }
                }
                const uint32_t tok = uint32_t(ids[t * k + best]);
                out_ids[10 + t] = tok;
                verify_tokens_dev[11 + t] = tok;
                prior_b = best;
            }
        }
        if (rows >= 16) {
            out_ids[15] = uint32_t(split);
        }
    }
}

// E2. Split-aware QK-Norm + RoPE + KV Store (d_params[3] = cur_split in {0, 12}).
// Physical KV slot is always (pos0 + m) % swa_slots (non-overlapping for A and B);
// RoPE position uses logical depth (pos0 + 1 + (m - cur_split) for Branch B).
// 0-bit identical to mg_qk_norm_rope_kv_batch_dev when cur_split == 0 and to m=1 on both branches!
// Grid: (n_head + n_kv, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv_split_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_slots,
    int apply_rope,
    float eps,
    float theta,
    int M
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int pos0 = d_params[1];
    const int cur_split = d_params[3];
    const int phys_pos = pos0 + m;
    const int rope_pos = (cur_split > 0 && m >= cur_split) ? (pos0 + 1 + (m - cur_split)) : phys_pos;
    const int kv_slot = (swa_slots > 0) ? (phys_pos % swa_slots) : phys_pos;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    const size_t q_off = size_t(m) * size_t(n_head) * 128 + size_t(h) * 128;
    const size_t kv_off = size_t(m) * size_t(n_kv) * 128 + size_t(h) * 128;
    float* ptr = is_q ? (q + q_off) : (k + kv_off);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum_fast(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(rope_pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[kv_off + size_t(tid)]);
    }
}

// E3. Split-aware Canonical Short-Context 4-Split Exact Causal GQA (pos0 + M <= 512).
// CTA-uniform Branch B mapping (cur_split == 12 % 4 == 0 -> zero warp divergence!).
// 0-bit identical to m=1 mg_gqa_split_kv(4) + combine on BOTH Branch A and Branch B!
// Grid: (n_head, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_split4_split_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][4];
    __shared__ float sh_l[4][4];
    __shared__ float sh_o[4][4][128];

    const int h = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (h >= n_head || m_base >= M) return;
    const int pos0 = d_params[1];
    const int cur_split = d_params[3];
    const bool is_b = (cur_split > 0 && m_base >= cur_split);
    const int pos_first = is_b ? (pos0 + 1 + (m_base - cur_split)) : (pos0 + m_base);
    const int kv_h = h / (n_head / n_kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4 q4[4];
    int q_lo[4];
    int q_hi[4];
    int t_lo = 0x7fffffff;
    int t_hi = -1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        if (m < M) {
            const int pos = pos_first + i;
            const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
            const int total_len = pos - start + 1;
            const int chunk = (total_len + 3) >> 2;
            const int lo = start + wid * chunk;
            const int hi = min(start + (wid + 1) * chunk, pos + 1);
            q_lo[i] = lo;
            q_hi[i] = hi;
            if (lo < hi) {
                if (lo < t_lo) t_lo = lo;
                if (hi > t_hi) t_hi = hi;
            }
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q_lo[i] = 0;
            q_hi[i] = 0;
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (t_lo < t_hi) {
        int slot = (swa_slots > 0) ? (t_lo % swa_slots) : t_lo;
        for (int t = t_lo; t < t_hi; ++t) {
            int sl = slot;
            if (is_b && t > pos0) {
                sl += (cur_split - 1);
                if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
            }
            const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
            const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (t >= q_lo[i] && t < q_hi[i]) {
                    const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                    const float score = wave_reduce_sum_fast(dot) * kq_scale;
                    const float m_new = fmaxf(m_i[i], score);
                    const float alpha = expf(m_i[i] - m_new);
                    const float p = expf(score - m_new);
                    o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                    o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                    o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                    o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                    l_i[i] = fmaf(l_i[i], alpha, p);
                    m_i[i] = m_new;
                }
            }
            if (swa_slots > 0) {
                if (++slot == swa_slots) slot = 0;
            } else {
                ++slot;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (lane == 0) {
            sh_m[i][wid] = m_i[i];
            sh_l[i][wid] = l_i[i];
        }
        sh_o[i][wid][lane * 4 + 0] = o0[i];
        sh_o[i][wid][lane * 4 + 1] = o1[i];
        sh_o[i][wid][lane * 4 + 2] = o2[i];
        sh_o[i][wid][lane * 4 + 3] = o3[i];
    }
    lds_barrier_gqa();

    const int m_out = m_base + wid;
    if (m_out < M) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) m_max = fmaxf(m_max, sh_m[wid][s]);
        }
        float l_sum = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ls = sh_l[wid][s];
            if (ls > 0.0f) {
                const float w = expf(sh_m[wid][s] - m_max);
                l_sum = fmaf(ls, w, l_sum);
                r0 = fmaf(sh_o[wid][s][lane * 4 + 0], w, r0);
                r1 = fmaf(sh_o[wid][s][lane * 4 + 1], w, r1);
                r2 = fmaf(sh_o[wid][s][lane * 4 + 2], w, r2);
                r3 = fmaf(sh_o[wid][s][lane * 4 + 3], w, r3);
            }
        }
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 / l_sum) * (1.0f / (1.0f + expf(-g4.x)));
        res.y = (r1 / l_sum) * (1.0f / (1.0f + expf(-g4.y)));
        res.z = (r2 / l_sum) * (1.0f / (1.0f + expf(-g4.z)));
        res.w = (r3 / l_sum) * (1.0f / (1.0f + expf(-g4.w)));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// E4. Fast 0-Bit Exact Long-Context Verify Split-KV GQA v2 (8 heads/CTA, float4 LDS,
// lds_barrier_gqa, 2-key wave_reduce_sum_fast8, single Wave32 exp2f, CTA-uniform split).
// 100% 0-bit identical to mg_gqa_exact_long_split_kv_dev (m=1) for BOTH cur_split==0
// and cur_split==12 from pos=512 to 128K including SWA ring wraparound!
// Requires (n_head / n_kv) % 8 == 0 and n_head % 8 == 0 (Muse: 32 heads, 2 kv -> 16:1 GQA).
// Grid: (n_splits, n_head / 8, (M + 3) / 4), Block: (256, 1, 1)
__device__ static __forceinline__ void mg_gqa_exact_long_split_kv_v2_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int cur_split,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ float4 sm_k[8][32];
    __shared__ float4 sm_v[8][32];
    __shared__ float sm_sc[8][32];

    const int s = blockIdx.x;
    const int group8 = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || m_base >= M) return;
    const int wid = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0..7
    const int lane = threadIdx.x & 31;
    const int h = group8 * 8 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int m_cnt = min(4, M - m_base);
    const bool is_b = (cur_split > 0 && m_base >= cur_split);
    const int pos_first = is_b ? (pos0 + 1 + (m_base - cur_split)) : (pos0 + m_base);
    const int pos_last = pos_first + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;
    const int start_last = (swa_window > 0 && pos_last >= swa_window) ? (pos_last - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float mi[4];
    float li[4];
    float4 oi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        mi[i] = -INFINITY;
        li[i] = 0.0f;
        oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int b_min = start_first >> 3;
    const int b_max = (pos_last >> 3) + 1;
    const int b_first = b_min + ((s - (b_min & 15)) & 15);

    if (b_first < b_max) {
        int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);

        for (int b = b_first; b < b_max; b += 16) {
            const int tb0 = b * 8;
            const int t_load = tb0 + wid;
            if (t_load >= start_first && t_load <= pos_last) {
                int sl = slot + wid;
                if (is_b && t_load > pos0) sl += (cur_split - 1);
                if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                const uint2 kr = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                sm_k[wid][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                const uint2 vr = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                sm_v[wid][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
            lds_barrier_gqa();

            const bool all_full = (m_cnt == 4) && (tb0 >= start_last) && (tb0 + 7 <= pos_first);
            if (all_full) {
                float m_blk0 = -INFINITY, m_blk1 = -INFINITY, m_blk2 = -INFINITY, m_blk3 = -INFINITY;
                #pragma unroll
                for (int k2 = 0; k2 < 8; k2 += 2) {
                    const float4 kf0 = sm_k[k2 + 0][lane];
                    const float4 kf1 = sm_k[k2 + 1][lane];
                    float d0 = qv[0].w * kf0.w, d1 = qv[1].w * kf0.w, d2 = qv[2].w * kf0.w, d3 = qv[3].w * kf0.w;
                    float e0 = qv[0].w * kf1.w, e1 = qv[1].w * kf1.w, e2 = qv[2].w * kf1.w, e3 = qv[3].w * kf1.w;
                    d0 = fmaf(qv[0].z, kf0.z, d0); d1 = fmaf(qv[1].z, kf0.z, d1);
                    d2 = fmaf(qv[2].z, kf0.z, d2); d3 = fmaf(qv[3].z, kf0.z, d3);
                    e0 = fmaf(qv[0].z, kf1.z, e0); e1 = fmaf(qv[1].z, kf1.z, e1);
                    e2 = fmaf(qv[2].z, kf1.z, e2); e3 = fmaf(qv[3].z, kf1.z, e3);
                    d0 = fmaf(qv[0].y, kf0.y, d0); d1 = fmaf(qv[1].y, kf0.y, d1);
                    d2 = fmaf(qv[2].y, kf0.y, d2); d3 = fmaf(qv[3].y, kf0.y, d3);
                    e0 = fmaf(qv[0].y, kf1.y, e0); e1 = fmaf(qv[1].y, kf1.y, e1);
                    e2 = fmaf(qv[2].y, kf1.y, e2); e3 = fmaf(qv[3].y, kf1.y, e3);
                    d0 = fmaf(qv[0].x, kf0.x, d0); d1 = fmaf(qv[1].x, kf0.x, d1);
                    d2 = fmaf(qv[2].x, kf0.x, d2); d3 = fmaf(qv[3].x, kf0.x, d3);
                    e0 = fmaf(qv[0].x, kf1.x, e0); e1 = fmaf(qv[1].x, kf1.x, e1);
                    e2 = fmaf(qv[2].x, kf1.x, e2); e3 = fmaf(qv[3].x, kf1.x, e3);
                    wave_reduce_sum_fast8(d0, d1, d2, d3, e0, e1, e2, e3);
                    const float s0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d0 * kq_scale_log2)));
                    const float s1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d1 * kq_scale_log2)));
                    const float s2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d2 * kq_scale_log2)));
                    const float s3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d3 * kq_scale_log2)));
                    const float r0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e0 * kq_scale_log2)));
                    const float r1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e1 * kq_scale_log2)));
                    const float r2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e2 * kq_scale_log2)));
                    const float r3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e3 * kq_scale_log2)));
                    if (lane < 8) {
                        const float sv = (lane == 0) ? s0 : (lane == 1) ? s1 : (lane == 2) ? s2 : (lane == 3) ? s3
                                       : (lane == 4) ? r0 : (lane == 5) ? r1 : (lane == 6) ? r2 : r3;
                        sm_sc[wid][k2 * 4 + lane] = sv;
                    }
                    m_blk0 = fmaxf(m_blk0, fmaxf(s0, r0));
                    m_blk1 = fmaxf(m_blk1, fmaxf(s1, r1));
                    m_blk2 = fmaxf(m_blk2, fmaxf(s2, r2));
                    m_blk3 = fmaxf(m_blk3, fmaxf(s3, r3));
                }
                const float m_blk[4] = { m_blk0, m_blk1, m_blk2, m_blk3 };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float m_new = fmaxf(mi[i], m_blk[i]);
                    if (m_new > mi[i]) {
                        const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                        oi[i].x *= alpha;
                        oi[i].y *= alpha;
                        oi[i].z *= alpha;
                        oi[i].w *= alpha;
                        li[i] *= alpha;
                        mi[i] = m_new;
                    }
                }
                __syncwarp();
                {
                    const int my_i = lane & 3;
                    const float my_m = (my_i == 0) ? mi[0] : (my_i == 1) ? mi[1] : (my_i == 2) ? mi[2] : mi[3];
                    sm_sc[wid][lane] = exp2f(sm_sc[wid][lane] - my_m);
                }
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 vf = sm_v[k][lane];
                    const float4 p = *reinterpret_cast<const float4*>(&sm_sc[wid][k * 4]);
                    oi[0].x = fmaf(p.x, vf.x, oi[0].x); oi[0].y = fmaf(p.x, vf.y, oi[0].y);
                    oi[0].z = fmaf(p.x, vf.z, oi[0].z); oi[0].w = fmaf(p.x, vf.w, oi[0].w);
                    oi[1].x = fmaf(p.y, vf.x, oi[1].x); oi[1].y = fmaf(p.y, vf.y, oi[1].y);
                    oi[1].z = fmaf(p.y, vf.z, oi[1].z); oi[1].w = fmaf(p.y, vf.w, oi[1].w);
                    oi[2].x = fmaf(p.z, vf.x, oi[2].x); oi[2].y = fmaf(p.z, vf.y, oi[2].y);
                    oi[2].z = fmaf(p.z, vf.z, oi[2].z); oi[2].w = fmaf(p.z, vf.w, oi[2].w);
                    oi[3].x = fmaf(p.w, vf.x, oi[3].x); oi[3].y = fmaf(p.w, vf.y, oi[3].y);
                    oi[3].z = fmaf(p.w, vf.z, oi[3].z); oi[3].w = fmaf(p.w, vf.w, oi[3].w);
                    li[0] += p.x; li[1] += p.y; li[2] += p.z; li[3] += p.w;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= m_cnt) continue;
                    const int pos_i = pos_first + i;
                    const int start_i = (swa_window > 0 && pos_i >= swa_window) ? (pos_i - swa_window + 1) : 0;
                    if (tb0 + 7 < start_i || tb0 > pos_i) continue;
                    float sc_k[8];
                    float m_blk = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int t = tb0 + k;
                        if (t >= start_i && t <= pos_i) {
                            const float4 kf = sm_k[k][lane];
                            const float dot = fmaf(qv[i].x, kf.x, fmaf(qv[i].y, kf.y, fmaf(qv[i].z, kf.z, qv[i].w * kf.w)));
                            const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum_fast(dot) * kq_scale_log2)));
                            sc_k[k] = s_val;
                            m_blk = fmaxf(m_blk, s_val);
                        } else {
                            sc_k[k] = -INFINITY;
                        }
                    }
                    const float m_new = fmaxf(mi[i], m_blk);
                    if (m_new > mi[i]) {
                        const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                        oi[i].x *= alpha;
                        oi[i].y *= alpha;
                        oi[i].z *= alpha;
                        oi[i].w *= alpha;
                        li[i] *= alpha;
                        mi[i] = m_new;
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int t = tb0 + k;
                        if (t >= start_i && t <= pos_i) {
                            const float4 vf = sm_v[k][lane];
                            const float p = exp2f(sc_k[k] - mi[i]);
                            oi[i].x = fmaf(p, vf.x, oi[i].x);
                            oi[i].y = fmaf(p, vf.y, oi[i].y);
                            oi[i].z = fmaf(p, vf.z, oi[i].z);
                            oi[i].w = fmaf(p, vf.w, oi[i].w);
                            li[i] += p;
                        }
                    }
                }
            }
            lds_barrier_gqa();

            if (swa_slots > 0) {
                slot += 128;
                if (slot >= swa_slots) slot -= swa_slots;
            } else {
                slot += 128;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int m = m_base + i;
            const size_t idx = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane == 0) {
                part_m[idx] = (li[i] > 0.0f) ? mi[i] : -INFINITY;
                part_l[idx] = li[i];
            }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = oi[i];
        }
    }
}

// Grid: (n_splits, n_head / 8, (M + 3) / 4), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_gqa_exact_long_split_kv_v2(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    mg_gqa_exact_long_split_kv_v2_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, pos0, 0, swa_window, swa_slots, n_splits, kq_scale, M
    );
}

// Device-param split-aware counterpart for fused Propose+Verify HIP Graph (cur_split = d_params[3]).
// Grid: (n_splits, n_head / 8, (M + 3) / 4), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_gqa_exact_long_split_kv_v2_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    mg_gqa_exact_long_split_kv_v2_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, d_params[1], d_params[3], swa_window, swa_slots, n_splits, kq_scale, M
    );
}

// ============================================================================
// Phase 27 (Step 1): Fast Pure-FP32 0-Bit Exact M=1 Long GQA (8 heads/CTA,
// float4 LDS, lds_barrier_gqa, 8-key batched wave_reduce_sum_fast8, Wave32
// parallel exp2f). Eliminates the m_cnt==4 fallback bug in M=1 decode while
// staying 100% 0-bit identical to mg_gqa_exact_long_split_kv (all 5 ISAs).
// Grid: (n_splits, n_head / 8, 1), Block: (256, 1, 1)
// ============================================================================
__device__ static __forceinline__ void mg_gqa_exact_long_m1_v2_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    __shared__ float4 sm_k[8][32];
    __shared__ float4 sm_v[8][32];
    __shared__ float sm_sc[8][8];

    const int s = blockIdx.x;
    const int group8 = blockIdx.y;
    if (s >= n_splits) return;
    const int wid = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0..7
    const int lane = threadIdx.x & 31;
    const int h = group8 * 8 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    const float4 qv = reinterpret_cast<const float4*>(q + size_t(h) * 128)[lane];
    float mi = -INFINITY;
    float li = 0.0f;
    float4 oi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int b_min = start >> 3;
    const int b_max = (pos >> 3) + 1;
    const int b_first = b_min + ((s - (b_min & 15)) & 15);

    if (b_first < b_max) {
        int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);

        for (int b = b_first; b < b_max; b += 16) {
            const int tb0 = b * 8;
            const int t_load = tb0 + wid;
            if (t_load >= start && t_load <= pos) {
                int sl = slot + wid;
                if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                const uint2 kr = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                sm_k[wid][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                const uint2 vr = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                sm_v[wid][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
            lds_barrier_gqa();

            const bool full_blk = (tb0 >= start) && (tb0 + 7 <= pos);
            if (full_blk) {
                const float4 k0 = sm_k[0][lane], k1 = sm_k[1][lane], k2 = sm_k[2][lane], k3 = sm_k[3][lane];
                const float4 k4 = sm_k[4][lane], k5 = sm_k[5][lane], k6 = sm_k[6][lane], k7 = sm_k[7][lane];
                float d0 = qv.w * k0.w, d1 = qv.w * k1.w, d2 = qv.w * k2.w, d3 = qv.w * k3.w;
                float d4 = qv.w * k4.w, d5 = qv.w * k5.w, d6 = qv.w * k6.w, d7 = qv.w * k7.w;
                d0 = fmaf(qv.z, k0.z, d0); d1 = fmaf(qv.z, k1.z, d1); d2 = fmaf(qv.z, k2.z, d2); d3 = fmaf(qv.z, k3.z, d3);
                d4 = fmaf(qv.z, k4.z, d4); d5 = fmaf(qv.z, k5.z, d5); d6 = fmaf(qv.z, k6.z, d6); d7 = fmaf(qv.z, k7.z, d7);
                d0 = fmaf(qv.y, k0.y, d0); d1 = fmaf(qv.y, k1.y, d1); d2 = fmaf(qv.y, k2.y, d2); d3 = fmaf(qv.y, k3.y, d3);
                d4 = fmaf(qv.y, k4.y, d4); d5 = fmaf(qv.y, k5.y, d5); d6 = fmaf(qv.y, k6.y, d6); d7 = fmaf(qv.y, k7.y, d7);
                d0 = fmaf(qv.x, k0.x, d0); d1 = fmaf(qv.x, k1.x, d1); d2 = fmaf(qv.x, k2.x, d2); d3 = fmaf(qv.x, k3.x, d3);
                d4 = fmaf(qv.x, k4.x, d4); d5 = fmaf(qv.x, k5.x, d5); d6 = fmaf(qv.x, k6.x, d6); d7 = fmaf(qv.x, k7.x, d7);
                wave_reduce_sum_fast8(d0, d1, d2, d3, d4, d5, d6, d7);
                const float s0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d0 * kq_scale_log2)));
                const float s1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d1 * kq_scale_log2)));
                const float s2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d2 * kq_scale_log2)));
                const float s3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d3 * kq_scale_log2)));
                const float s4 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d4 * kq_scale_log2)));
                const float s5 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d5 * kq_scale_log2)));
                const float s6 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d6 * kq_scale_log2)));
                const float s7 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d7 * kq_scale_log2)));
                const float m_blk = fmaxf(fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)), fmaxf(fmaxf(s4, s5), fmaxf(s6, s7)));
                const float m_new = fmaxf(mi, m_blk);
                if (__builtin_expect(m_new > mi, 0)) {
                    const float alpha = (li > 0.0f) ? exp2f(mi - m_new) : 0.0f;
                    oi.x *= alpha; oi.y *= alpha; oi.z *= alpha; oi.w *= alpha;
                    li *= alpha;
                    mi = m_new;
                }
                if (lane < 8) {
                    const float sv = (lane == 0) ? s0 : (lane == 1) ? s1 : (lane == 2) ? s2 : (lane == 3) ? s3
                                   : (lane == 4) ? s4 : (lane == 5) ? s5 : (lane == 6) ? s6 : s7;
                    sm_sc[wid][lane] = exp2f(sv - mi);
                }
                __syncwarp();
                const float4 p03 = *reinterpret_cast<const float4*>(&sm_sc[wid][0]);
                const float4 p47 = *reinterpret_cast<const float4*>(&sm_sc[wid][4]);
                const float ps[8] = { p03.x, p03.y, p03.z, p03.w, p47.x, p47.y, p47.z, p47.w };
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 vf = sm_v[k][lane];
                    const float p = ps[k];
                    oi.x = fmaf(p, vf.x, oi.x);
                    oi.y = fmaf(p, vf.y, oi.y);
                    oi.z = fmaf(p, vf.z, oi.z);
                    oi.w = fmaf(p, vf.w, oi.w);
                    li += p;
                }
            } else {
                float sc_k[8];
                float m_blk = -INFINITY;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int t = tb0 + k;
                    if (t >= start && t <= pos) {
                        const float4 kf = sm_k[k][lane];
                        const float dot = fmaf(qv.x, kf.x, fmaf(qv.y, kf.y, fmaf(qv.z, kf.z, qv.w * kf.w)));
                        const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum_fast(dot) * kq_scale_log2)));
                        sc_k[k] = s_val;
                        m_blk = fmaxf(m_blk, s_val);
                    } else {
                        sc_k[k] = -INFINITY;
                    }
                }
                const float m_new = fmaxf(mi, m_blk);
                if (m_new > mi) {
                    const float alpha = (li > 0.0f) ? exp2f(mi - m_new) : 0.0f;
                    oi.x *= alpha; oi.y *= alpha; oi.z *= alpha; oi.w *= alpha;
                    li *= alpha;
                    mi = m_new;
                }
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int t = tb0 + k;
                    if (t >= start && t <= pos) {
                        const float4 vf = sm_v[k][lane];
                        const float p = exp2f(sc_k[k] - mi);
                        oi.x = fmaf(p, vf.x, oi.x);
                        oi.y = fmaf(p, vf.y, oi.y);
                        oi.z = fmaf(p, vf.z, oi.z);
                        oi.w = fmaf(p, vf.w, oi.w);
                        li += p;
                    }
                }
            }
            lds_barrier_gqa();

            if (swa_slots > 0) {
                slot += 128;
                if (slot >= swa_slots) slot -= swa_slots;
            } else {
                slot += 128;
            }
        }
    }

    const size_t idx = size_t(h) * size_t(n_splits) + size_t(s);
    if (lane == 0) {
        part_m[idx] = (li > 0.0f) ? mi : -INFINITY;
        part_l[idx] = li;
    }
    reinterpret_cast<float4*>(part_o + idx * 128)[lane] = oi;
}

extern "C" __global__ __launch_bounds__(256, 4) void mg_gqa_exact_long_m1_v2(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    mg_gqa_exact_long_m1_v2_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, pos, swa_window, swa_slots, n_splits, kq_scale
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void mg_gqa_exact_long_m1_v2_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    mg_gqa_exact_long_m1_v2_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, d_params[1], swa_window, swa_slots, n_splits, kq_scale
    );
}

// ============================================================================
// Phase 29-A: DDTree (arXiv:2604.12989) Dynamic Optimal Draft Tree + M<=32 Verify
// 100% 0-bit exact with M=1 sequential execution across short (<=512) & long (512..128K)!
// ============================================================================

// P29A-1 + Phase 31: Wave32 Best-First Optimal Draft Tree Builder (M <= 32, depth <= 15)
// with Online Adaptive TTS Temperature (d_params[3]), Saguaro-Hybrid Short N-gram Branch
// Injection (d_params[4..11]), and Online TTS Rejection-Correction Bias (d_params[12..15]).
// Maximizes E[AL] = 1 + sum_{u=1}^{M-1} P(path to u) directly on GPU (< 3 us) inside
// the fused Propose+Verify HIP Graph with zero host-GPU sync and 0 B extra VRAM.
// Grid: (1, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void mg_draft_ddtree_dev(
    const int* __restrict__ ids,
    const float* __restrict__ lattice,
    int* __restrict__ d_params,
    uint32_t* __restrict__ verify_tokens_dev,
    int* __restrict__ tree_depth,
    int* __restrict__ tree_parent,
    uint8_t* __restrict__ tree_path_slot,
    int k,
    int rows,
    int verify_m,
    float temp_scale
) {
    constexpr int MAX_M = 32;
    constexpr int MAX_F = 64;
    __shared__ float sh_f_score[MAX_F];
    __shared__ int sh_f_parent[MAX_F];
    __shared__ int sh_f_depth[MAX_F];
    __shared__ int sh_f_j[MAX_F];
    __shared__ uint32_t sh_f_tok[MAX_F];
    __shared__ uint8_t sh_f_sag[MAX_F];
    __shared__ float sh_cum[MAX_M];
    __shared__ int sh_node_j[MAX_M];
    __shared__ int sh_node_d[MAX_M];
    __shared__ uint8_t sh_node_sag[MAX_M];
    __shared__ float sh_sc[64];
    __shared__ int sh_best_idx;
    __shared__ int sh_expand_u;
    __shared__ int sh_tree_en;
    __shared__ int sh_is_linear;
    __shared__ float sh_eff_temp;
    __shared__ int sh_sag_len;
    __shared__ float sh_sag_logp;
    __shared__ uint32_t sh_sag_tok[6];
    __shared__ uint32_t sh_tts_corr;
    __shared__ float sh_tts_bonus;
    __shared__ uint32_t sh_tts_rej;
    __shared__ float sh_tts_pen;

    const int tid = threadIdx.x;
    const int M = min(verify_m, MAX_M);
    const int K = min(k, 64);

    if (tid == 0) {
        sh_tree_en = d_params[2];
        const int raw_temp = d_params[3];
        sh_eff_temp = (raw_temp != 0) ? __int_as_float(raw_temp) : temp_scale;
        int sl = d_params[4];
        if (sl < 0) sl = 0;
        if (sl > 6) sl = 6;
        sh_sag_len = sl;
        sh_sag_logp = (sl > 0) ? __int_as_float(d_params[5]) : -INFINITY;
        for (int i = 0; i < 6; ++i) {
            sh_sag_tok[i] = uint32_t(d_params[6 + i]);
        }
        sh_tts_corr = uint32_t(d_params[12]);
        sh_tts_bonus = __int_as_float(d_params[13]);
        sh_tts_rej = uint32_t(d_params[14]);
        sh_tts_pen = __int_as_float(d_params[15]);

        const uint32_t anchor = uint32_t(d_params[0]);
        verify_tokens_dev[0] = anchor;
        tree_depth[0] = 0;
        tree_parent[0] = -1;
        tree_path_slot[0] = 0;
        sh_cum[0] = 0.0f;
        sh_node_j[0] = 0;
        sh_node_d[0] = 0;
        sh_node_sag[0] = 0;
        sh_is_linear = 1;
        if (sh_tree_en == 0) {
            int prior = 0;
            for (int t = 1; t < M; ++t) {
                const int td = min(t, rows - 1);
                const float* sc = lattice + ((td - 1) * k + prior) * k;
                int best = 0;
                float bs = sc[0];
                for (int j = 1; j < k; ++j) {
                    if (sc[j] > bs) {
                        bs = sc[j];
                        best = j;
                    }
                }
                verify_tokens_dev[t] = uint32_t(ids[td * k + best]);
                tree_depth[t] = t;
                tree_parent[t] = t - 1;
                for (int i = 0; i <= t && i < 16; ++i) {
                    tree_path_slot[t * 16 + i] = uint8_t(i);
                }
                prior = best;
            }
        }
    }
    __syncwarp();
    if (sh_tree_en == 0) return;

    // Initialize 64-entry frontier in parallel
    sh_f_score[tid] = -INFINITY;
    sh_f_score[tid + 32] = -INFINITY;
    sh_f_sag[tid] = 0;
    sh_f_sag[tid + 32] = 0;
    __syncwarp();

    auto insert_or_boost_frontier = [&](int parent_u, int depth_t, int cand_j, uint32_t tok, float cand_lp, uint8_t sag_step) {
        // Check if (parent_u, tok) already exists in frontier; boost if so.
        for (int fi = 0; fi < MAX_F; ++fi) {
            if (sh_f_score[fi] > -INFINITY && sh_f_parent[fi] == parent_u && sh_f_tok[fi] == tok) {
                if (cand_lp > sh_f_score[fi]) sh_f_score[fi] = cand_lp;
                if (sag_step > sh_f_sag[fi]) sh_f_sag[fi] = sag_step;
                return;
            }
        }
        int dst = -1;
        float min_s = cand_lp;
        for (int fi = 0; fi < MAX_F; ++fi) {
            const float fs = sh_f_score[fi];
            if (fs < min_s) {
                min_s = fs;
                dst = fi;
                if (fs == -INFINITY) break;
            }
        }
        if (dst >= 0) {
            sh_f_score[dst] = cand_lp;
            sh_f_parent[dst] = parent_u;
            sh_f_depth[dst] = depth_t;
            sh_f_j[dst] = cand_j;
            sh_f_tok[dst] = tok;
            sh_f_sag[dst] = sag_step;
        }
    };

    auto expand_node = [&](int u) {
        const int d = sh_node_d[u];
        const int t = d + 1;
        if (t >= rows) return;
        const int prior = sh_node_j[u];
        const int sag_len = sh_sag_len;
        const bool on_sag = (sag_len > 0) && (d < sag_len) && (u == 0 || int(sh_node_sag[u]) == d);

        if (prior >= 0) {
            const float* sc = lattice + ((t - 1) * k + prior) * k;
            const float eff_temp = sh_eff_temp;
            const uint32_t tts_corr = sh_tts_corr;
            const float tts_bonus = sh_tts_bonus;
            const uint32_t tts_rej = sh_tts_rej;
            const float tts_pen = sh_tts_pen;

            float my_mx = -INFINITY;
            for (int j = tid; j < K; j += 32) {
                float v = sc[j] * eff_temp;
                if (d == 0) {
                    const uint32_t cid = uint32_t(ids[t * k + j]);
                    if (tts_corr != 0xffffffffu && cid == tts_corr) v += tts_bonus;
                    if (tts_rej != 0xffffffffu && cid == tts_rej) v -= tts_pen;
                }
                sh_sc[j] = v;
                my_mx = fmaxf(my_mx, v);
            }
            my_mx = fmaxf(my_mx, __shfl_xor(my_mx, 16, 32));
            my_mx = fmaxf(my_mx, __shfl_xor(my_mx, 8, 32));
            my_mx = fmaxf(my_mx, __shfl_xor(my_mx, 4, 32));
            my_mx = fmaxf(my_mx, __shfl_xor(my_mx, 2, 32));
            my_mx = fmaxf(my_mx, __shfl_xor(my_mx, 1, 32));

            float my_sum = 0.0f;
            for (int j = tid; j < K; j += 32) {
                my_sum += expf(sh_sc[j] - my_mx);
            }
            const float tot = wave_reduce_sum_fast(my_sum);
            const float log_z = my_mx + logf(fmaxf(tot, 1e-30f));

            if (tid == 0) {
                const float base_lp = sh_cum[u];
                const int B = (d == 0) ? 6 : ((d <= 2) ? 4 : 2);
                uint32_t picked_tok[6];
                int picked_n = 0;
                bool saw_corr = false;
                for (int b = 0; b < B; ++b) {
                    int bj = -1;
                    float bs = -INFINITY;
                    for (int j = 0; j < K; ++j) {
                        const float v = sh_sc[j];
                        if (v <= bs) continue;
                        const uint32_t tok = uint32_t(ids[t * k + j]);
                        bool dup = false;
                        for (int p = 0; p < picked_n; ++p) {
                            if (picked_tok[p] == tok) { dup = true; break; }
                        }
                        if (!dup) {
                            bs = v;
                            bj = j;
                        }
                    }
                    if (bj < 0) break;
                    const uint32_t tok = uint32_t(ids[t * k + bj]);
                    picked_tok[picked_n++] = tok;
                    if (d == 0 && tok == tts_corr) saw_corr = true;
                    const float cand_lp = base_lp + (bs - log_z);
                    const uint8_t sag_tag = (on_sag && tok == sh_sag_tok[d]) ? uint8_t(d + 1) : uint8_t(0);
                    insert_or_boost_frontier(u, t, bj, tok, cand_lp, sag_tag);
                }
                // Online TTS fallback: if a high-confidence rejection correction wasn't in top-K, inject it at root.
                if (d == 0 && tts_corr != 0xffffffffu && !saw_corr && tts_bonus >= 1.5f) {
                    insert_or_boost_frontier(0, 1, -1, tts_corr, -0.85f, 0);
                }
            }
            __syncwarp();
        }

        // Phase 31 Saguaro-Hybrid Short-Context Branch Injection (runs for both lattice & Saguaro-only nodes).
        if (on_sag && tid == 0) {
            const uint32_t st = sh_sag_tok[d];
            const float s_lp = (d == 0) ? sh_sag_logp : (sh_cum[u] + (-0.35667494f)); // log(0.70)
            int match_j = -1;
            for (int j = 0; j < K; ++j) {
                if (uint32_t(ids[t * k + j]) == st) {
                    match_j = j;
                    break;
                }
            }
            insert_or_boost_frontier(u, t, match_j, st, s_lp, uint8_t(d + 1));
        }
        __syncwarp();
    };

    expand_node(0);

    for (int slot = 1; slot < M; ++slot) {
        // Wave32 parallel argmax over 64 frontier slots
        const float s0 = sh_f_score[tid];
        const float s1 = sh_f_score[tid + 32];
        float bv = (s1 > s0) ? s1 : s0;
        int bi = (s1 > s0) ? (tid + 32) : tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (tid == 0) {
            sh_best_idx = bi;
            const int p = sh_f_parent[bi];
            const int d = sh_f_depth[bi];
            const int j = sh_f_j[bi];
            const uint32_t tok = sh_f_tok[bi];
            const uint8_t sag = sh_f_sag[bi];
            sh_f_score[bi] = -INFINITY;

            verify_tokens_dev[slot] = tok;
            tree_depth[slot] = d;
            tree_parent[slot] = p;
            for (int i = 0; i < d; ++i) {
                tree_path_slot[slot * 16 + i] = tree_path_slot[p * 16 + i];
            }
            tree_path_slot[slot * 16 + d] = uint8_t(slot);
            sh_cum[slot] = bv;
            sh_node_j[slot] = j;
            sh_node_d[slot] = d;
            sh_node_sag[slot] = sag;
            if (p != slot - 1) sh_is_linear = 0;
            sh_expand_u = slot;
        }
        __syncwarp();
        expand_node(sh_expand_u);
    }
}

// P29A-2. Arbitrary DDTree-aware QK-Norm + RoPE + KV Store (M <= 32).
// Physical KV slot is always (pos0 + m) % swa_slots; RoPE uses pos0 + tree_depth[m].
// 100% 0-bit identical to M=1 on every branch of every tree!
// Grid: (n_head + n_kv, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_qk_norm_rope_kv_ddtree_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    const int* __restrict__ tree_depth,
    int swa_slots,
    int apply_rope,
    float eps,
    float theta,
    int M
) {
    __shared__ float sh_sum[4];
    __shared__ float sh_vec[128];
    const int m = blockIdx.y;
    if (m >= M) return;
    const int pos0 = d_params[1];
    const int phys_pos = pos0 + m;
    const int rope_pos = pos0 + tree_depth[m];
    const int kv_slot = (swa_slots > 0) ? (phys_pos % swa_slots) : phys_pos;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const bool is_q = (bid < n_head);
    const int h = is_q ? bid : (bid - n_head);
    const size_t q_off = size_t(m) * size_t(n_head) * 128 + size_t(h) * 128;
    const size_t kv_off = size_t(m) * size_t(n_kv) * 128 + size_t(h) * 128;
    float* ptr = is_q ? (q + q_off) : (k + kv_off);
    const float* nw = is_q ? qw : kw;

    const float val = ptr[tid];
    float sq = wave_reduce_sum_fast(val * val);
    if ((tid & 31) == 0) sh_sum[tid >> 5] = sq;
    __syncthreads();
    const float total_sq = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    const float inv = rsqrtf(total_sq / 128.0f + eps);
    sh_vec[tid] = val * inv * nw[tid];
    __syncthreads();

    if (apply_rope && tid < 64) {
        const float x0 = sh_vec[2 * tid];
        const float x1 = sh_vec[2 * tid + 1];
        const float freq = exp2f((-float(2 * tid) / 128.0f) * log2f(theta));
        const float ang = float(rope_pos) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        sh_vec[2 * tid] = x0 * c - x1 * s;
        sh_vec[2 * tid + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    const float out_v = sh_vec[tid];
    if (is_q) {
        ptr[tid] = out_v;
    } else {
        const size_t cache_off = (size_t(kv_slot) * size_t(n_kv) + size_t(h)) * 128 + size_t(tid);
        k_cache[cache_off] = __float2half(out_v);
        v_cache[cache_off] = __float2half(v[kv_off + size_t(tid)]);
    }
}

// P29A-3. Arbitrary DDTree-aware Canonical Short-Context 4-Split Exact Causal GQA (pos0 + max_depth < 512).
// Shares past prefix K/V (t < pos0) across all 4 query rows; uses tree_path_slot[m][t - pos0] for t >= pos0.
// 100% 0-bit identical to M=1 mg_gqa_split_kv(4) + combine on EVERY node of ANY tree up to M=32!
// Grid: (n_head, (M + 3) / 4, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_exact_split4_ddtree_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    const int* __restrict__ tree_depth,
    const uint8_t* __restrict__ tree_path_slot,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ float sh_m[4][4];
    __shared__ float sh_l[4][4];
    __shared__ float sh_o[4][4][128];

    const int h = blockIdx.x;
    const int m_base = blockIdx.y * 4;
    if (h >= n_head || m_base >= M) return;
    const int pos0 = d_params[1];
    const int kv_h = h / (n_head / n_kv);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float4 q4[4];
    int q_lo[4];
    int q_hi[4];
    int t_lo = 0x7fffffff;
    int t_hi = -1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m_base + i;
        if (m < M) {
            const int pos = pos0 + tree_depth[m];
            const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
            const int total_len = pos - start + 1;
            const int chunk = (total_len + 3) >> 2;
            const int lo = start + wid * chunk;
            const int hi = min(start + (wid + 1) * chunk, pos + 1);
            q_lo[i] = lo;
            q_hi[i] = hi;
            if (lo < hi) {
                if (lo < t_lo) t_lo = lo;
                if (hi > t_hi) t_hi = hi;
            }
            const size_t q_off = (size_t(m) * size_t(n_head) + size_t(h)) * 128;
            q4[i] = reinterpret_cast<const float4*>(q + q_off)[lane];
        } else {
            q_lo[i] = 0;
            q_hi[i] = 0;
            q4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    float m_i[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_i[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o2[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float o3[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    if (t_lo < t_hi) {
        const int t_past_end = min(t_hi, pos0);
        int slot = (swa_slots > 0) ? (t_lo % swa_slots) : t_lo;
        for (int t = t_lo; t < t_past_end; ++t) {
            const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
            const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
            const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
            const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
            const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (t >= q_lo[i] && t < q_hi[i]) {
                    const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                    const float score = wave_reduce_sum_fast(dot) * kq_scale;
                    const float m_new = fmaxf(m_i[i], score);
                    const float alpha = expf(m_i[i] - m_new);
                    const float p = expf(score - m_new);
                    o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                    o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                    o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                    o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                    l_i[i] = fmaf(l_i[i], alpha, p);
                    m_i[i] = m_new;
                }
            }
            if (swa_slots > 0) {
                if (++slot == swa_slots) slot = 0;
            } else {
                ++slot;
            }
        }
        for (int t = max(t_lo, pos0); t < t_hi; ++t) {
            const int d_off = t - pos0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (t >= q_lo[i] && t < q_hi[i]) {
                    const int anc = int(tree_path_slot[(m_base + i) * 16 + d_off]);
                    int sl = pos0 + anc;
                    if (swa_slots > 0) sl %= swa_slots;
                    const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                    const uint2 k_raw = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                    const uint2 v_raw = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                    const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.x));
                    const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k_raw.y));
                    const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.x));
                    const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v_raw.y));
                    const float dot = fmaf(q4[i].x, kf0.x, fmaf(q4[i].y, kf0.y, fmaf(q4[i].z, kf1.x, q4[i].w * kf1.y)));
                    const float score = wave_reduce_sum_fast(dot) * kq_scale;
                    const float m_new = fmaxf(m_i[i], score);
                    const float alpha = expf(m_i[i] - m_new);
                    const float p = expf(score - m_new);
                    o0[i] = fmaf(o0[i], alpha, p * vf0.x);
                    o1[i] = fmaf(o1[i], alpha, p * vf0.y);
                    o2[i] = fmaf(o2[i], alpha, p * vf1.x);
                    o3[i] = fmaf(o3[i], alpha, p * vf1.y);
                    l_i[i] = fmaf(l_i[i], alpha, p);
                    m_i[i] = m_new;
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (lane == 0) {
            sh_m[i][wid] = m_i[i];
            sh_l[i][wid] = l_i[i];
        }
        sh_o[i][wid][lane * 4 + 0] = o0[i];
        sh_o[i][wid][lane * 4 + 1] = o1[i];
        sh_o[i][wid][lane * 4 + 2] = o2[i];
        sh_o[i][wid][lane * 4 + 3] = o3[i];
    }
    lds_barrier_gqa();

    const int m_out = m_base + wid;
    if (m_out < M) {
        float m_max = -INFINITY;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (sh_l[wid][s] > 0.0f) m_max = fmaxf(m_max, sh_m[wid][s]);
        }
        float l_sum = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ls = sh_l[wid][s];
            if (ls > 0.0f) {
                const float w = expf(sh_m[wid][s] - m_max);
                l_sum = fmaf(ls, w, l_sum);
                r0 = fmaf(sh_o[wid][s][lane * 4 + 0], w, r0);
                r1 = fmaf(sh_o[wid][s][lane * 4 + 1], w, r1);
                r2 = fmaf(sh_o[wid][s][lane * 4 + 2], w, r2);
                r3 = fmaf(sh_o[wid][s][lane * 4 + 3], w, r3);
            }
        }
        const size_t q_off = (size_t(m_out) * size_t(n_head) + size_t(h)) * 128;
        const float4 g4 = reinterpret_cast<const float4*>(gate + q_off)[lane];
        float4 res;
        res.x = (r0 / l_sum) * (1.0f / (1.0f + expf(-g4.x)));
        res.y = (r1 / l_sum) * (1.0f / (1.0f + expf(-g4.y)));
        res.z = (r2 / l_sum) * (1.0f / (1.0f + expf(-g4.z)));
        res.w = (r3 / l_sum) * (1.0f / (1.0f + expf(-g4.w)));
        reinterpret_cast<float4*>(out + q_off)[lane] = res;
    }
}

// P29A-4. Arbitrary DDTree-aware Fast 0-Bit Exact Long-Context Split-KV GQA v2 (pos0 >= 512..128K, M <= 32).
// Full-speed shared sm_k/sm_v on all past blocks (tb0 + 7 < pos0); per-row tree_path_slot only on t >= pos0.
// 100% 0-bit identical to M=1 mg_gqa_exact_long_m1_v2 across all positions & SWA ring wraparound!
// Grid: (n_splits, n_head / 8, (M + 3) / 4), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_gqa_exact_long_split_kv_v2_ddtree_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    const int* __restrict__ tree_depth,
    const uint8_t* __restrict__ tree_path_slot,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ float4 sm_k[8][32];
    __shared__ float4 sm_v[8][32];
    __shared__ float sm_sc[8][32];

    const int s = blockIdx.x;
    const int group8 = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || m_base >= M) return;
    const int wid = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int h = group8 * 8 + wid;
    if (h >= n_head) return;
    const int kv_h = h / (n_head / n_kv);

    const int pos0 = d_params[1];
    const int m_cnt = min(4, M - m_base);
    int pos_arr[4];
    int start_arr[4];
    int pos_min = 0x7fffffff, pos_max = -1;
    int start_min = 0x7fffffff, start_max = -1;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float4 qv[4];
    float mi[4];
    float li[4];
    float4 oi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int p = pos0 + tree_depth[m_base + i];
            const int st = (swa_window > 0 && p >= swa_window) ? (p - swa_window + 1) : 0;
            pos_arr[i] = p;
            start_arr[i] = st;
            if (p < pos_min) pos_min = p;
            if (p > pos_max) pos_max = p;
            if (st < start_min) start_min = st;
            if (st > start_max) start_max = st;
            qv[i] = reinterpret_cast<const float4*>(q + (size_t(m_base + i) * size_t(n_head) + size_t(h)) * 128)[lane];
        } else {
            pos_arr[i] = -1;
            start_arr[i] = 0;
            qv[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        mi[i] = -INFINITY;
        li[i] = 0.0f;
        oi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int b_min = start_min >> 3;
    const int b_max = (pos_max >> 3) + 1;
    const int b_first = b_min + ((s - (b_min & 15)) & 15);

    if (b_first < b_max) {
        int slot = (swa_slots > 0) ? ((b_first * 8) % swa_slots) : (b_first * 8);

        for (int b = b_first; b < b_max; b += 16) {
            const int tb0 = b * 8;
            const int t_load = tb0 + wid;
            if (t_load >= start_min && t_load < pos0) {
                int sl = slot + wid;
                if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                const uint2 kr = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                sm_k[wid][lane] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                const uint2 vr = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                sm_v[wid][lane] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
            }
            lds_barrier_gqa();

            const bool all_full = (m_cnt == 4) && (tb0 >= start_max) && (tb0 + 7 <= pos_min) && (tb0 + 7 < pos0);
            if (all_full) {
                float m_blk0 = -INFINITY, m_blk1 = -INFINITY, m_blk2 = -INFINITY, m_blk3 = -INFINITY;
                #pragma unroll
                for (int k2 = 0; k2 < 8; k2 += 2) {
                    const float4 kf0 = sm_k[k2 + 0][lane];
                    const float4 kf1 = sm_k[k2 + 1][lane];
                    float d0 = qv[0].w * kf0.w, d1 = qv[1].w * kf0.w, d2 = qv[2].w * kf0.w, d3 = qv[3].w * kf0.w;
                    float e0 = qv[0].w * kf1.w, e1 = qv[1].w * kf1.w, e2 = qv[2].w * kf1.w, e3 = qv[3].w * kf1.w;
                    d0 = fmaf(qv[0].z, kf0.z, d0); d1 = fmaf(qv[1].z, kf0.z, d1);
                    d2 = fmaf(qv[2].z, kf0.z, d2); d3 = fmaf(qv[3].z, kf0.z, d3);
                    e0 = fmaf(qv[0].z, kf1.z, e0); e1 = fmaf(qv[1].z, kf1.z, e1);
                    e2 = fmaf(qv[2].z, kf1.z, e2); e3 = fmaf(qv[3].z, kf1.z, e3);
                    d0 = fmaf(qv[0].y, kf0.y, d0); d1 = fmaf(qv[1].y, kf0.y, d1);
                    d2 = fmaf(qv[2].y, kf0.y, d2); d3 = fmaf(qv[3].y, kf0.y, d3);
                    e0 = fmaf(qv[0].y, kf1.y, e0); e1 = fmaf(qv[1].y, kf1.y, e1);
                    e2 = fmaf(qv[2].y, kf1.y, e2); e3 = fmaf(qv[3].y, kf1.y, e3);
                    d0 = fmaf(qv[0].x, kf0.x, d0); d1 = fmaf(qv[1].x, kf0.x, d1);
                    d2 = fmaf(qv[2].x, kf0.x, d2); d3 = fmaf(qv[3].x, kf0.x, d3);
                    e0 = fmaf(qv[0].x, kf1.x, e0); e1 = fmaf(qv[1].x, kf1.x, e1);
                    e2 = fmaf(qv[2].x, kf1.x, e2); e3 = fmaf(qv[3].x, kf1.x, e3);
                    wave_reduce_sum_fast8(d0, d1, d2, d3, e0, e1, e2, e3);
                    const float s0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d0 * kq_scale_log2)));
                    const float s1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d1 * kq_scale_log2)));
                    const float s2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d2 * kq_scale_log2)));
                    const float s3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(d3 * kq_scale_log2)));
                    const float r0 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e0 * kq_scale_log2)));
                    const float r1 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e1 * kq_scale_log2)));
                    const float r2 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e2 * kq_scale_log2)));
                    const float r3 = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(e3 * kq_scale_log2)));
                    if (lane < 8) {
                        const float sv = (lane == 0) ? s0 : (lane == 1) ? s1 : (lane == 2) ? s2 : (lane == 3) ? s3
                                       : (lane == 4) ? r0 : (lane == 5) ? r1 : (lane == 6) ? r2 : r3;
                        sm_sc[wid][k2 * 4 + lane] = sv;
                    }
                    m_blk0 = fmaxf(m_blk0, fmaxf(s0, r0));
                    m_blk1 = fmaxf(m_blk1, fmaxf(s1, r1));
                    m_blk2 = fmaxf(m_blk2, fmaxf(s2, r2));
                    m_blk3 = fmaxf(m_blk3, fmaxf(s3, r3));
                }
                const float m_blk[4] = { m_blk0, m_blk1, m_blk2, m_blk3 };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float m_new = fmaxf(mi[i], m_blk[i]);
                    if (m_new > mi[i]) {
                        const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                        oi[i].x *= alpha; oi[i].y *= alpha; oi[i].z *= alpha; oi[i].w *= alpha;
                        li[i] *= alpha;
                        mi[i] = m_new;
                    }
                }
                __syncwarp();
                {
                    const int my_i = lane & 3;
                    const float my_m = (my_i == 0) ? mi[0] : (my_i == 1) ? mi[1] : (my_i == 2) ? mi[2] : mi[3];
                    sm_sc[wid][lane] = exp2f(sm_sc[wid][lane] - my_m);
                }
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4 vf = sm_v[k][lane];
                    const float4 p = *reinterpret_cast<const float4*>(&sm_sc[wid][k * 4]);
                    oi[0].x = fmaf(p.x, vf.x, oi[0].x); oi[0].y = fmaf(p.x, vf.y, oi[0].y);
                    oi[0].z = fmaf(p.x, vf.z, oi[0].z); oi[0].w = fmaf(p.x, vf.w, oi[0].w);
                    oi[1].x = fmaf(p.y, vf.x, oi[1].x); oi[1].y = fmaf(p.y, vf.y, oi[1].y);
                    oi[1].z = fmaf(p.y, vf.z, oi[1].z); oi[1].w = fmaf(p.y, vf.w, oi[1].w);
                    oi[2].x = fmaf(p.z, vf.x, oi[2].x); oi[2].y = fmaf(p.z, vf.y, oi[2].y);
                    oi[2].z = fmaf(p.z, vf.z, oi[2].z); oi[2].w = fmaf(p.z, vf.w, oi[2].w);
                    oi[3].x = fmaf(p.w, vf.x, oi[3].x); oi[3].y = fmaf(p.w, vf.y, oi[3].y);
                    oi[3].z = fmaf(p.w, vf.z, oi[3].z); oi[3].w = fmaf(p.w, vf.w, oi[3].w);
                    li[0] += p.x; li[1] += p.y; li[2] += p.z; li[3] += p.w;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i >= m_cnt) continue;
                    const int pos_i = pos_arr[i];
                    const int start_i = start_arr[i];
                    if (tb0 + 7 < start_i || tb0 > pos_i) continue;
                    float sc_k[8];
                    float m_blk = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int t = tb0 + k;
                        if (t >= start_i && t <= pos_i) {
                            float4 kf;
                            if (t < pos0) {
                                kf = sm_k[k][lane];
                            } else {
                                int sl = pos0 + int(tree_path_slot[(m_base + i) * 16 + (t - pos0)]);
                                if (swa_slots > 0) sl %= swa_slots;
                                const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                                const uint2 kr = reinterpret_cast<const uint2*>(k_cache + base)[lane];
                                const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                                const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                                kf = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
                            }
                            const float dot = fmaf(qv[i].x, kf.x, fmaf(qv[i].y, kf.y, fmaf(qv[i].z, kf.z, qv[i].w * kf.w)));
                            const float s_val = __int_as_float(__builtin_amdgcn_readfirstlane(__float_as_int(wave_reduce_sum_fast(dot) * kq_scale_log2)));
                            sc_k[k] = s_val;
                            m_blk = fmaxf(m_blk, s_val);
                        } else {
                            sc_k[k] = -INFINITY;
                        }
                    }
                    const float m_new = fmaxf(mi[i], m_blk);
                    if (m_new > mi[i]) {
                        const float alpha = (li[i] > 0.0f) ? exp2f(mi[i] - m_new) : 0.0f;
                        oi[i].x *= alpha; oi[i].y *= alpha; oi[i].z *= alpha; oi[i].w *= alpha;
                        li[i] *= alpha;
                        mi[i] = m_new;
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int t = tb0 + k;
                        if (t >= start_i && t <= pos_i) {
                            float4 vf;
                            if (t < pos0) {
                                vf = sm_v[k][lane];
                            } else {
                                int sl = pos0 + int(tree_path_slot[(m_base + i) * 16 + (t - pos0)]);
                                if (swa_slots > 0) sl %= swa_slots;
                                const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                                const uint2 vr = reinterpret_cast<const uint2*>(v_cache + base)[lane];
                                const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                                const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                                vf = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
                            }
                            const float p = exp2f(sc_k[k] - mi[i]);
                            oi[i].x = fmaf(p, vf.x, oi[i].x);
                            oi[i].y = fmaf(p, vf.y, oi[i].y);
                            oi[i].z = fmaf(p, vf.z, oi[i].z);
                            oi[i].w = fmaf(p, vf.w, oi[i].w);
                            li[i] += p;
                        }
                    }
                }
            }
            lds_barrier_gqa();

            if (swa_slots > 0) {
                slot += 128;
                if (slot >= swa_slots) slot -= swa_slots;
            } else {
                slot += 128;
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int m = m_base + i;
            const size_t idx = (size_t(m) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane == 0) {
                part_m[idx] = (li[i] > 0.0f) ? mi[i] : -INFINITY;
                part_l[idx] = li[i];
            }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = oi[i];
        }
    }
}
