// Standalone standard Transformer HIP kernels (`std-transformer`) for all 5 RDNA3/RDNA4 ISAs.
// Supports `llama`, `qwen2`, `qwen3`, `qwen3moe` (and Mixtral).
// Phase 6-B: RDNA3/RDNA4 sudot4 (dp4a) Fast GEMV/Tile4/Fusion + 0-barrier Wave32 GQA + 2-stage MoE Router + HIP Graph `_dev` variants.
// Zero WMMA, zero local-memory scratch arrays, zero VGPR spills across all 5 ISAs.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

struct alignas(8) StdQ8Act {
    float d;
    int sum_qs;
    int32_t qs[8];
};
static_assert(sizeof(StdQ8Act) == 40, "StdQ8Act must match CompatQ8Act (40 B)");

struct StdChoice {
    float value;
    int id;
};

struct StdMoeTask {
    int exp_id;
    int start;
    int count;
    int pad;
};

__device__ static __forceinline__ uint32_t s_load_u32(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(uint32_t));
    return v;
}

__device__ static __forceinline__ float s_load_f16(const uint8_t* p) {
    __half h;
    __builtin_memcpy(&h, p, sizeof(__half));
    return __half2float(h);
}

__device__ static __forceinline__ uint32_t s_u6x4_to_s8x4(uint32_t q) {
    const uint32_t neg_mask = (~(q >> 5) & 0x01010101u) * 0xE0u;
    return (q & 0x1F1F1F1Fu) | neg_mask;
}

// Nonlinear IQ4 codebook packed little-endian, identical to kvalues_iq4nl (zero external table deps).
__device__ static __forceinline__ uint32_t s_iq4_lookup(uint32_t idx) {
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    const uint32_t mask = ((idx >> 3) & 0x01010101u) * 255u;
    return (hi & mask) | (lo & ~mask);
}

__device__ static __forceinline__ float s_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Gemma 2/3 GEGLU tanh approximation matching ggml_gelu.
__device__ static __forceinline__ float s_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

// Unified GLU activation: 0=SwiGLU, 1=GEGLU (Gemma 2/3), 2=SwiGLU-OAI (gpt-oss, alpha=1.702, limit=7.0).
__device__ static __forceinline__ float s_glu_act(float g, float u, int act_mode) {
    if (act_mode == 1) return s_gelu(g) * u;
    if (act_mode == 2) {
        const float gx = fminf(g, 7.0f);
        const float ux = fmaxf(-7.0f, fminf(u, 7.0f));
        return (gx / (1.0f + expf(-1.702f * gx))) * (ux + 1.0f);
    }
    return s_silu(g) * u;
}

__device__ static __forceinline__ float s_e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ static constexpr int8_t STD_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ static __forceinline__ uint32_t s_mxfp4_lookup(uint32_t q) {
    return (uint32_t(uint8_t(STD_KVALUES_MXFP4[q & 15u])))
         | (uint32_t(uint8_t(STD_KVALUES_MXFP4[(q >> 8) & 15u])) << 8)
         | (uint32_t(uint8_t(STD_KVALUES_MXFP4[(q >> 16) & 15u])) << 16)
         | (uint32_t(uint8_t(STD_KVALUES_MXFP4[(q >> 24) & 15u])) << 24);
}

__device__ static __forceinline__ float s_wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ static __forceinline__ float s_block256_sum(float v, float* sh8) {
    const int tid = threadIdx.x;
    v = s_wave_sum(v);
    if ((tid & 31) == 0) sh8[tid >> 5] = v;
    __syncthreads();
    float tot = (tid < 8) ? sh8[tid] : 0.0f;
    tot = s_wave_sum(tot);
    if (tid == 0) sh8[0] = tot;
    __syncthreads();
    return sh8[0];
}

// 0a. In-place scalar multiply: x[tok, j] *= scale (used for Gemma 2/3 sqrt(n_embd) embedding scale).
// Grid: ((n + 255)/256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_scale_inplace(
    float* __restrict__ x,
    float scale,
    int n
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= n) return;
    x[size_t(blockIdx.y) * n + j] *= scale;
}

// 0b. Fused Post-Norm + Residual Add: hidden[tok, j] += rms_norm(branch[tok], w)[j] (Gemma 2/3).
// Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_rms_norm_residual_add(
    float* __restrict__ hidden,
    const float* __restrict__ branch,
    const float* __restrict__ w,
    int d,
    float eps
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const float* b_tok = branch + size_t(tok) * d;
    float* h_tok = hidden + size_t(tok) * d;
    float sq = 0.0f;
    for (int j = tid; j < d; j += 256) {
        const float v = b_tok[j];
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(d) + eps);
    for (int j = tid; j < d; j += 256) {
        h_tok[j] += (b_tok[j] * inv) * w[j];
    }
}

// 0c. Final logit soft-capping: logits[i] = cap * tanh(logits[i] / cap) (Gemma 2 / optional Gemma 3).
// Grid: ((vocab + 255)/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_logit_softcap(
    float* __restrict__ logits,
    int vocab,
    float cap
) {
    const int i = int(blockIdx.x) * 256 + threadIdx.x;
    if (i >= vocab) return;
    logits[i] = cap * tanhf(logits[i] / cap);
}

// 8-lane LDS-free Q8_1 packer: each sub_lane (0..7) holds 4 consecutive floats -> 1 StdQ8Act (32 elems).
__device__ static __forceinline__ void s_pack_q81_sub8(
    float v0,
    float v1,
    float v2,
    float v3,
    int sub_lane,
    StdQ8Act* dst
) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = __float2int_rn(v0 * inv_d);
    int q1 = __float2int_rn(v1 * inv_d);
    int q2 = __float2int_rn(v2 * inv_d);
    int q3 = __float2int_rn(v3 * inv_d);
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    q2 = max(-127, min(127, q2));
    q3 = max(-127, min(127, q3));
    int s4 = q0 + q1 + q2 + q3;
    s4 += __shfl_xor(s4, 4, 32);
    s4 += __shfl_xor(s4, 2, 32);
    s4 += __shfl_xor(s4, 1, 32);
    const uint32_t packed = (uint32_t(q0) & 0xFFu)
                          | ((uint32_t(q1) & 0xFFu) << 8)
                          | ((uint32_t(q2) & 0xFFu) << 16)
                          | ((uint32_t(q3) & 0xFFu) << 24);
    dst->qs[sub_lane] = int32_t(packed);
    if (sub_lane == 0) {
        dst->d = d;
        dst->sum_qs = s4;
    }
}

// 1. RMSNorm + optional FP32 normalized output + 8-lane LDS-free StdQ8Act (40 B) pack.
// Grid: (1, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_rms_norm_pack(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ x_norm,
    StdQ8Act* __restrict__ q8,
    int d,
    float eps
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const float* x_tok = x + size_t(tok) * d;
    float* xn_tok = x_norm ? (x_norm + size_t(tok) * d) : nullptr;
    const int nb = d >> 5;
    StdQ8Act* q8_tok = q8 + size_t(tok) * nb;

    float sq = 0.0f;
    for (int j = tid; j < d; j += 256) {
        const float v = x_tok[j];
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(d) + eps);

    const int sub_blk = tid >> 3;
    const int sub_lane = tid & 7;
    for (int blk = sub_blk; blk < nb; blk += 32) {
        const int base = blk * 32 + sub_lane * 4;
        const float v0 = (x_tok[base + 0] * inv) * w[base + 0];
        const float v1 = (x_tok[base + 1] * inv) * w[base + 1];
        const float v2 = (x_tok[base + 2] * inv) * w[base + 2];
        const float v3 = (x_tok[base + 3] * inv) * w[base + 3];
        if (xn_tok) {
            xn_tok[base + 0] = v0;
            xn_tok[base + 1] = v1;
            xn_tok[base + 2] = v2;
            xn_tok[base + 3] = v3;
        }
        s_pack_q81_sub8(v0, v1, v2, v3, sub_lane, &q8_tok[blk]);
    }
}

// 1b. Fast 8-lane LDS-free FP32 -> StdQ8Act pack for [M, cols].
// Grid: (((cols / 32) + 31)/32, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_pack_q8_fast(
    const float* __restrict__ x,
    StdQ8Act* __restrict__ q8,
    int cols
) {
    const int nb = cols >> 5;
    const int blk = int(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (blk >= nb) return;
    const int sub_lane = threadIdx.x & 7;
    const int tok = blockIdx.y;
    const float* x_tok = x + size_t(tok) * cols;
    const int base = blk * 32 + sub_lane * 4;
    s_pack_q81_sub8(
        x_tok[base + 0],
        x_tok[base + 1],
        x_tok[base + 2],
        x_tok[base + 3],
        sub_lane,
        &q8[size_t(tok) * nb + blk]
    );
}

// 2. Add 1D F32 bias to [M, n] projection output in-place.
// Grid: ((n + 255)/256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_add_bias(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int n
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= n) return;
    const int tok = blockIdx.y;
    y[size_t(tok) * n + j] += bias[j];
}

// 3. Optional per-head QK-Norm + RoPE (NORM or NEOX, precomputed inv_freq) + FP16 KV cache store.
__device__ static __forceinline__ void std_qk_norm_rope_kv_impl(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    int head_dim,
    int rope_dim,
    int rope_style,
    int pos0,
    int max_pos,
    float eps,
    float rope_mscale,
    float attn_temp_scale,
    float attn_temp_floor
) {
    __shared__ float sh8[8];
    __shared__ float sh_vec[256];
    const int tid = threadIdx.x;
    const int h_idx = blockIdx.x;
    const int tok = blockIdx.y;
    const int pos = pos0 + tok;
    const bool is_q = (h_idx < n_head);
    const int h = is_q ? h_idx : (h_idx - n_head);
    const int stride = is_q ? (n_head * head_dim) : (n_kv * head_dim);
    float* vec = (is_q ? q : k) + size_t(tok) * stride + size_t(h) * head_dim;
    const float* norm_w = is_q ? q_norm : k_norm;

    float val = (tid < head_dim) ? vec[tid] : 0.0f;
    if (norm_w) {
        const float sq = (tid < head_dim) ? (val * val) : 0.0f;
        const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(head_dim) + eps);
        if (tid < head_dim) val = val * inv * norm_w[tid];
    }
    if (tid < head_dim) sh_vec[tid] = val;
    __syncthreads();

    float out_val = val;
    if (tid < rope_dim) {
        const int half_r = rope_dim >> 1;
        if (rope_style == 0) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = sh_vec[pair * 2];
            const float x1 = sh_vec[pair * 2 + 1];
            out_val = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        } else {
            const int pair = (tid < half_r) ? tid : (tid - half_r);
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = sh_vec[pair];
            const float x1 = sh_vec[pair + half_r];
            out_val = (tid < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    }

    if (tid < head_dim) {
        if (is_q) {
            if (attn_temp_scale != 0.0f && attn_temp_floor > 0.0f) {
                const float q_mult = logf(floorf(float(pos) / attn_temp_floor) + 1.0f) * attn_temp_scale + 1.0f;
                out_val *= q_mult;
            }
            vec[tid] = out_val;
        } else {
            const size_t kv_off = (size_t(h) * max_pos + pos) * head_dim + tid;
            k_cache[kv_off] = __float2half(out_val);
            v_cache[kv_off] = __float2half(v[size_t(tok) * (n_kv * head_dim) + size_t(h) * head_dim + tid]);
        }
    }
}

// Grid: (n_head + n_kv, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_qk_norm_rope_kv(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    int head_dim,
    int rope_dim,
    int rope_style,
    int pos0,
    int max_pos,
    float eps,
    float rope_mscale,
    float attn_temp_scale,
    float attn_temp_floor
) {
    std_qk_norm_rope_kv_impl(
        q, k, v, q_norm, k_norm, inv_freq, k_cache, v_cache,
        n_head, n_kv, head_dim, rope_dim, rope_style, pos0, max_pos, eps,
        rope_mscale, attn_temp_scale, attn_temp_floor
    );
}

// Graph-capture compatible variant: reads pos0 from params[1].
extern "C" __global__ __launch_bounds__(256) void std_qk_norm_rope_kv_dev(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int n_kv,
    int head_dim,
    int rope_dim,
    int rope_style,
    const int* __restrict__ params,
    int max_pos,
    float eps,
    float rope_mscale,
    float attn_temp_scale,
    float attn_temp_floor
) {
    std_qk_norm_rope_kv_impl(
        q, k, v, q_norm, k_norm, inv_freq, k_cache, v_cache,
        n_head, n_kv, head_dim, rope_dim, rope_style, params[1], max_pos, eps,
        rope_mscale, attn_temp_scale, attn_temp_floor
    );
}

// 4. Split-KV GQA Decode Attention (generic head_dim <= 256, optional SWA & logit softcap).
__device__ static __forceinline__ void std_gqa_decode_split_kv_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int head_dim,
    int pos,
    int max_pos,
    int n_splits,
    float scale,
    int swa_window,
    float softcap
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int split = blockIdx.x;
    const int h = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int t_start = (swa_window > 0 && (pos + 1) > swa_window) ? (pos + 1 - swa_window) : 0;
    const int total = (pos + 1) - t_start;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int t0 = t_start + split * chunk;
    const int t1 = min(t0 + chunk, pos + 1);

    const float qv = (tid < head_dim) ? q[size_t(h) * head_dim + tid] : 0.0f;
    const __half* kh_base = k_cache + size_t(kv_h) * max_pos * head_dim;
    const __half* vh_base = v_cache + size_t(kv_h) * max_pos * head_dim;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const float kv = (tid < head_dim) ? __half2float(kh_base[size_t(t) * head_dim + tid]) : 0.0f;
        float score = s_block256_sum(qv * kv, sh8) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float vv = (tid < head_dim) ? __half2float(vh_base[size_t(t) * head_dim + tid]) : 0.0f;
        acc = acc * alpha + p * vv;
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    const int slot = h * n_splits + split;
    if (tid == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    if (tid < head_dim) {
        part_o[size_t(slot) * head_dim + tid] = acc;
    }
}

// Grid: (n_splits, n_head, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_gqa_decode_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int head_dim,
    int pos,
    int max_pos,
    int n_splits,
    float scale,
    int swa_window,
    float softcap
) {
    std_gqa_decode_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, head_dim, pos, max_pos, n_splits, scale, swa_window, softcap
    );
}

// Graph-capture compatible generic Split-KV variant (reads pos from params[1]).
extern "C" __global__ __launch_bounds__(256) void std_gqa_decode_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int head_dim,
    const int* __restrict__ params,
    int max_pos,
    int n_splits,
    float scale,
    int swa_window,
    float softcap
) {
    std_gqa_decode_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, head_dim, params[1], max_pos, n_splits, scale, swa_window, softcap
    );
}

// 4b. 0-Barrier Wave32 Split-KV GQA Decode specialized for head_dim == 128 (4 elems/lane).
// Grid: (n_splits, n_head, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void std_gqa_decode_split_kv_hd128_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ params,
    int max_pos,
    int n_splits,
    float scale,
    int swa_window,
    float softcap
) {
    const int lane = threadIdx.x;
    const int split = blockIdx.x;
    const int h = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int pos = params[1];
    const int t_start = (swa_window > 0 && (pos + 1) > swa_window) ? (pos + 1 - swa_window) : 0;
    const int total = (pos + 1) - t_start;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int t0 = t_start + split * chunk;
    const int t1 = min(t0 + chunk, pos + 1);

    const float4 qv = reinterpret_cast<const float4*>(q + size_t(h) * 128)[lane];
    const __half2* kh_base = reinterpret_cast<const __half2*>(k_cache + size_t(kv_h) * max_pos * 128);
    const __half2* vh_base = reinterpret_cast<const __half2*>(v_cache + size_t(kv_h) * max_pos * 128);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const size_t base2 = size_t(t) * 64 + size_t(lane) * 2;
        const float2 k01 = __half22float2(kh_base[base2]);
        const float2 k23 = __half22float2(kh_base[base2 + 1]);
        float dot = fmaf(qv.x, k01.x, 0.0f);
        dot = fmaf(qv.y, k01.y, dot);
        dot = fmaf(qv.z, k23.x, dot);
        dot = fmaf(qv.w, k23.y, dot);
        float score = s_wave_sum(dot) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float2 v01 = __half22float2(vh_base[base2]);
        const float2 v23 = __half22float2(vh_base[base2 + 1]);
        o0 = fmaf(p, v01.x, o0 * alpha);
        o1 = fmaf(p, v01.y, o1 * alpha);
        o2 = fmaf(p, v23.x, o2 * alpha);
        o3 = fmaf(p, v23.y, o3 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    const int slot = h * n_splits + split;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float4* dst = reinterpret_cast<float4*>(part_o + size_t(slot) * 128);
    dst[lane] = make_float4(o0, o1, o2, o3);
}

// 4c. 0-Barrier Wave32 Split-KV GQA Decode specialized for head_dim == 256 (8 elems/lane, Gemma 2/3).
// Grid: (n_splits, n_head, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void std_gqa_decode_split_kv_hd256_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ params,
    int max_pos,
    int n_splits,
    float scale,
    int swa_window,
    float softcap
) {
    const int lane = threadIdx.x;
    const int split = blockIdx.x;
    const int h = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int pos = params[1];
    const int t_start = (swa_window > 0 && (pos + 1) > swa_window) ? (pos + 1 - swa_window) : 0;
    const int total = (pos + 1) - t_start;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int t0 = t_start + split * chunk;
    const int t1 = min(t0 + chunk, pos + 1);

    const float4* q4 = reinterpret_cast<const float4*>(q + size_t(h) * 256);
    const float4 qv0 = q4[lane];
    const float4 qv1 = q4[32 + lane];
    const __half2* kh_base = reinterpret_cast<const __half2*>(k_cache + size_t(kv_h) * max_pos * 256);
    const __half2* vh_base = reinterpret_cast<const __half2*>(v_cache + size_t(kv_h) * max_pos * 256);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const size_t b0 = size_t(t) * 128 + size_t(lane) * 2;
        const size_t b1 = b0 + 64;
        const float2 k01 = __half22float2(kh_base[b0]);
        const float2 k23 = __half22float2(kh_base[b0 + 1]);
        const float2 k45 = __half22float2(kh_base[b1]);
        const float2 k67 = __half22float2(kh_base[b1 + 1]);
        float dot = fmaf(qv0.x, k01.x, 0.0f);
        dot = fmaf(qv0.y, k01.y, dot);
        dot = fmaf(qv0.z, k23.x, dot);
        dot = fmaf(qv0.w, k23.y, dot);
        dot = fmaf(qv1.x, k45.x, dot);
        dot = fmaf(qv1.y, k45.y, dot);
        dot = fmaf(qv1.z, k67.x, dot);
        dot = fmaf(qv1.w, k67.y, dot);
        float score = s_wave_sum(dot) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float2 v01 = __half22float2(vh_base[b0]);
        const float2 v23 = __half22float2(vh_base[b0 + 1]);
        const float2 v45 = __half22float2(vh_base[b1]);
        const float2 v67 = __half22float2(vh_base[b1 + 1]);
        o0 = fmaf(p, v01.x, o0 * alpha);
        o1 = fmaf(p, v01.y, o1 * alpha);
        o2 = fmaf(p, v23.x, o2 * alpha);
        o3 = fmaf(p, v23.y, o3 * alpha);
        o4 = fmaf(p, v45.x, o4 * alpha);
        o5 = fmaf(p, v45.y, o5 * alpha);
        o6 = fmaf(p, v67.x, o6 * alpha);
        o7 = fmaf(p, v67.y, o7 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    const int slot = h * n_splits + split;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float4* dst = reinterpret_cast<float4*>(part_o + size_t(slot) * 256);
    dst[lane] = make_float4(o0, o1, o2, o3);
    dst[32 + lane] = make_float4(o4, o5, o6, o7);
}

// 4d. Ultra-fast 0-barrier Wave32 Split-KV GQA Decode for head_dim == 64 (gpt-oss, Llama-1B, etc.).
// Grid: (n_splits, n_head, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void std_gqa_decode_split_kv_hd64_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ params,
    int max_pos,
    int n_splits,
    float scale,
    int swa_window,
    float softcap
) {
    const int lane = threadIdx.x;
    const int split = blockIdx.x;
    const int h = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int pos = params[1];
    const int t_start = (swa_window > 0 && (pos + 1) > swa_window) ? (pos + 1 - swa_window) : 0;
    const int total = (pos + 1) - t_start;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int t0 = t_start + split * chunk;
    const int t1 = min(t0 + chunk, pos + 1);

    const float2* q2 = reinterpret_cast<const float2*>(q + size_t(h) * 64);
    const float2 qv = q2[lane];
    const __half2* kh_base = reinterpret_cast<const __half2*>(k_cache + size_t(kv_h) * max_pos * 64);
    const __half2* vh_base = reinterpret_cast<const __half2*>(v_cache + size_t(kv_h) * max_pos * 64);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const size_t idx = size_t(t) * 32 + size_t(lane);
        const float2 kv = __half22float2(kh_base[idx]);
        float dot = fmaf(qv.y, kv.y, qv.x * kv.x);
        float score = s_wave_sum(dot) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float2 vv = __half22float2(vh_base[idx]);
        o0 = fmaf(p, vv.x, o0 * alpha);
        o1 = fmaf(p, vv.y, o1 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    const int slot = h * n_splits + split;
    if (lane == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float2* dst = reinterpret_cast<float2*>(part_o + size_t(slot) * 64);
    dst[lane] = make_float2(o0, o1);
}

// 5. Split-KV GQA Decode Combine (FP32 output, optional attention sinks).
// Grid: (n_head, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_gqa_decode_combine(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out,
    int n_head,
    int head_dim,
    int n_splits,
    const float* __restrict__ sinks
) {
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    if (tid >= head_dim) return;

    float g_m = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        g_m = fmaxf(g_m, part_m[h * n_splits + s]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int slot = h * n_splits + s;
        const float ls = part_l[slot];
        if (ls > 0.0f) {
            const float w = expf(part_m[slot] - g_m);
            g_l += ls * w;
            g_o += part_o[size_t(slot) * head_dim + tid] * w;
        }
    }
    if (sinks) {
        const float sv = sinks[h];
        if (sv > g_m) {
            const float ms = expf(g_m - sv);
            g_o *= ms;
            g_l = g_l * ms + 1.0f;
        } else {
            g_l += expf(sv - g_m);
        }
    }
    out[size_t(h) * head_dim + tid] = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
}

// 5b. Fused Split-KV GQA Decode Combine + 8-lane Q8_1 pack directly into out_q8 (0 barriers, 0 LDS).
// Supports head_dim in {64, 96, 128, 256}: each thread handles 4 elements, 8 lanes = 1 StdQ8Act block.
// Grid: (n_head, 1, 1), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void std_gqa_decode_combine_pack(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    StdQ8Act* __restrict__ out_q8,
    int n_head,
    int head_dim,
    int n_splits,
    const float* __restrict__ sinks
) {
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int n_blk_head = head_dim >> 5;
    const int local_blk = tid >> 3;
    if (local_blk >= n_blk_head) return;
    const int sub_lane = tid & 7;
    const int base = local_blk * 32 + sub_lane * 4;

    float g_m = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        g_m = fmaxf(g_m, part_m[h * n_splits + s]);
    }
    float g_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int slot = h * n_splits + s;
        const float ls = part_l[slot];
        if (ls > 0.0f) {
            const float w = expf(part_m[slot] - g_m);
            g_l += ls * w;
            const float* po = part_o + size_t(slot) * head_dim + base;
            o0 = fmaf(po[0], w, o0);
            o1 = fmaf(po[1], w, o1);
            o2 = fmaf(po[2], w, o2);
            o3 = fmaf(po[3], w, o3);
        }
    }
    if (sinks) {
        const float sv = sinks[h];
        if (sv > g_m) {
            const float ms = expf(g_m - sv);
            o0 *= ms; o1 *= ms; o2 *= ms; o3 *= ms;
            g_l = g_l * ms + 1.0f;
        } else {
            g_l += expf(sv - g_m);
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    s_pack_q81_sub8(
        o0 * inv_l,
        o1 * inv_l,
        o2 * inv_l,
        o3 * inv_l,
        sub_lane,
        &out_q8[size_t(h) * n_blk_head + local_blk]
    );
}

// 6. Causal GQA Prefill Attention (M >= 1, online softmax in FP32, head_dim <= 256, optional SWA, softcap & sinks).
// Grid: (n_head, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_gqa_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int head_dim,
    int pos0,
    int max_pos,
    float scale,
    int swa_window,
    float softcap,
    const float* __restrict__ sinks
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int end_pos = pos0 + tok;
    const int t_start = (swa_window > 0 && (end_pos + 1) > swa_window) ? (end_pos + 1 - swa_window) : 0;

    const float qv = (tid < head_dim)
        ? q[(size_t(tok) * n_head + h) * head_dim + tid]
        : 0.0f;
    const __half* kh_base = k_cache + size_t(kv_h) * max_pos * head_dim;
    const __half* vh_base = v_cache + size_t(kv_h) * max_pos * head_dim;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int t = t_start; t <= end_pos; ++t) {
        const float kv = (tid < head_dim) ? __half2float(kh_base[size_t(t) * head_dim + tid]) : 0.0f;
        float score = s_block256_sum(qv * kv, sh8) * scale;
        if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float p = expf(score - new_m);
        const float vv = (tid < head_dim) ? __half2float(vh_base[size_t(t) * head_dim + tid]) : 0.0f;
        acc = acc * alpha + p * vv;
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    if (sinks) {
        const float sv = sinks[h];
        if (sv > m_max) {
            const float ms = expf(m_max - sv);
            acc *= ms;
            l_sum = l_sum * ms + 1.0f;
        } else {
            l_sum += expf(sv - m_max);
        }
    }

    if (tid < head_dim) {
        out[(size_t(tok) * n_head + h) * head_dim + tid] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    }
}

// 6b. 4-Query Tiled Causal GQA Prefill Attention (shares KV loads across 4 query tokens -> 4x fewer KV reads).
// Grid: (n_head, (M + 3)/4, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_gqa_prefill_tile4(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int head_dim,
    int pos0,
    int m_tokens,
    int max_pos,
    float scale,
    int swa_window,
    float softcap,
    const float* __restrict__ sinks
) {
    __shared__ float sh8[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int t0 = int(blockIdx.y) * 4;
    const int valid_q = min(4, m_tokens - t0);
    if (valid_q <= 0) return;
    const int kv_h = h / (n_head / n_kv);

    const float q0 = (valid_q > 0 && tid < head_dim) ? q[(size_t(t0 + 0) * n_head + h) * head_dim + tid] : 0.0f;
    const float q1 = (valid_q > 1 && tid < head_dim) ? q[(size_t(t0 + 1) * n_head + h) * head_dim + tid] : 0.0f;
    const float q2 = (valid_q > 2 && tid < head_dim) ? q[(size_t(t0 + 2) * n_head + h) * head_dim + tid] : 0.0f;
    const float q3 = (valid_q > 3 && tid < head_dim) ? q[(size_t(t0 + 3) * n_head + h) * head_dim + tid] : 0.0f;

    const __half* kh_base = k_cache + size_t(kv_h) * max_pos * head_dim;
    const __half* vh_base = v_cache + size_t(kv_h) * max_pos * head_dim;

    const int first_end = pos0 + t0;
    const int last_end = pos0 + t0 + valid_q - 1;
    const int t_min = (swa_window > 0 && (first_end + 1) > swa_window) ? (first_end + 1 - swa_window) : 0;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_min; t <= last_end; ++t) {
        const float kv = (tid < head_dim) ? __half2float(kh_base[size_t(t) * head_dim + tid]) : 0.0f;
        const float w0 = s_wave_sum(q0 * kv);
        const float w1 = s_wave_sum(q1 * kv);
        const float w2 = s_wave_sum(q2 * kv);
        const float w3 = s_wave_sum(q3 * kv);
        if (lane == 0) {
            sh8[warp] = w0;
            sh8[8 + warp] = w1;
            sh8[16 + warp] = w2;
            sh8[24 + warp] = w3;
        }
        __syncthreads();

        const float vv = (tid < head_dim) ? __half2float(vh_base[size_t(t) * head_dim + tid]) : 0.0f;

        #define STEP_Q_TILE4(QI, M_V, L_V, O_V)                                                     \
            if (valid_q > (QI)) {                                                                   \
                const int end_i = pos0 + t0 + (QI);                                                 \
                const int start_i = (swa_window > 0 && (end_i + 1) > swa_window) ? (end_i + 1 - swa_window) : 0; \
                if (t >= start_i && t <= end_i) {                                                   \
                    const float* sb = sh8 + 8 * (QI);                                               \
                    float sc = ((sb[0] + sb[1]) + (sb[2] + sb[3]) + (sb[4] + sb[5]) + (sb[6] + sb[7])) * scale; \
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);                         \
                    const float nm = fmaxf(M_V, sc);                                                \
                    const float alpha = (M_V == -INFINITY) ? 0.0f : expf(M_V - nm);                 \
                    const float p = expf(sc - nm);                                                  \
                    O_V = fmaf(p, vv, O_V * alpha);                                                 \
                    L_V = L_V * alpha + p;                                                          \
                    M_V = nm;                                                                       \
                }                                                                                   \
            }

        STEP_Q_TILE4(0, m0, l0, o0)
        STEP_Q_TILE4(1, m1, l1, o1)
        STEP_Q_TILE4(2, m2, l2, o2)
        STEP_Q_TILE4(3, m3, l3, o3)
        #undef STEP_Q_TILE4
        __syncthreads();
    }

    if (sinks) {
        const float sv = sinks[h];
        #define APPLY_SINK_Q(QI, M_V, L_V, O_V)                                                     \
            if (valid_q > (QI)) {                                                                   \
                if (sv > M_V) { const float ms = expf(M_V - sv); O_V *= ms; L_V = L_V * ms + 1.0f; }\
                else { L_V += expf(sv - M_V); }                                                     \
            }
        APPLY_SINK_Q(0, m0, l0, o0)
        APPLY_SINK_Q(1, m1, l1, o1)
        APPLY_SINK_Q(2, m2, l2, o2)
        APPLY_SINK_Q(3, m3, l3, o3)
        #undef APPLY_SINK_Q
    }

    if (tid < head_dim) {
        if (valid_q > 0) out[(size_t(t0 + 0) * n_head + h) * head_dim + tid] = (l0 > 0.0f) ? (o0 / l0) : 0.0f;
        if (valid_q > 1) out[(size_t(t0 + 1) * n_head + h) * head_dim + tid] = (l1 > 0.0f) ? (o1 / l1) : 0.0f;
        if (valid_q > 2) out[(size_t(t0 + 2) * n_head + h) * head_dim + tid] = (l2 > 0.0f) ? (o2 / l2) : 0.0f;
        if (valid_q > 3) out[(size_t(t0 + 3) * n_head + h) * head_dim + tid] = (l3 > 0.0f) ? (o3 / l3) : 0.0f;
    }
}

// 6c. 0-Barrier, 0-LDS Wave32 Vectorized 4-Query Tiled GQA Prefill Attention for head_dim in {64, 128, 256}.
// 4 warps/block * 4 queries/warp = 16 queries/block; eliminates all workgroup barriers & shared memory.
// Grid: (n_head, (M + 15)/16, 1), Block: (128, 1, 1)
template <int HD>
__device__ static __forceinline__ void std_gqa_prefill_w32_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int m_tokens,
    int max_pos,
    float scale,
    int swa_window,
    float softcap,
    const float* __restrict__ sinks
) {
    constexpr int ELEMS = HD >> 5;
    constexpr int PAIRS = ELEMS >> 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    const int t0 = int(blockIdx.y) * 16 + warp * 4;
    const int valid_q = min(4, m_tokens - t0);
    if (valid_q <= 0) return;
    const int kv_h = h / (n_head / n_kv);
    const int d_base = lane * ELEMS;

    float q0[ELEMS], q1[ELEMS], q2[ELEMS], q3[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        q0[e] = q[(size_t(t0 + 0) * n_head + h) * HD + d_base + e];
        q1[e] = (valid_q > 1) ? q[(size_t(t0 + 1) * n_head + h) * HD + d_base + e] : 0.0f;
        q2[e] = (valid_q > 2) ? q[(size_t(t0 + 2) * n_head + h) * HD + d_base + e] : 0.0f;
        q3[e] = (valid_q > 3) ? q[(size_t(t0 + 3) * n_head + h) * HD + d_base + e] : 0.0f;
    }

    const __half* kh_base = k_cache + size_t(kv_h) * max_pos * HD;
    const __half* vh_base = v_cache + size_t(kv_h) * max_pos * HD;

    const int first_end = pos0 + t0;
    const int last_end = pos0 + t0 + valid_q - 1;
    const int t_min = (swa_window > 0 && (first_end + 1) > swa_window) ? (first_end + 1 - swa_window) : 0;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float o0[ELEMS], o1[ELEMS], o2[ELEMS], o3[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f;
    }

    for (int t = t_min; t <= last_end; ++t) {
        float kv[ELEMS], vv[ELEMS];
        const __half2* kh2 = reinterpret_cast<const __half2*>(kh_base + size_t(t) * HD + d_base);
        const __half2* vh2 = reinterpret_cast<const __half2*>(vh_base + size_t(t) * HD + d_base);
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const float2 fk = __half22float2(kh2[p]);
            const float2 fv = __half22float2(vh2[p]);
            kv[2 * p] = fk.x; kv[2 * p + 1] = fk.y;
            vv[2 * p] = fv.x; vv[2 * p + 1] = fv.y;
        }

        #define STEP_W32_Q(QI, Q_V, M_V, L_V, O_V)                                                  \
            if (valid_q > (QI)) {                                                                   \
                const int end_i = pos0 + t0 + (QI);                                                 \
                const int start_i = (swa_window > 0 && (end_i + 1) > swa_window) ? (end_i + 1 - swa_window) : 0; \
                if (t >= start_i && t <= end_i) {                                                   \
                    float dot = 0.0f;                                                               \
                    _Pragma("unroll")                                                               \
                    for (int e = 0; e < ELEMS; ++e) dot = fmaf(Q_V[e], kv[e], dot);                 \
                    float sc = s_wave_sum(dot) * scale;                                             \
                    if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);                         \
                    const float nm = fmaxf(M_V, sc);                                                \
                    const float alpha = (M_V == -INFINITY) ? 0.0f : expf(M_V - nm);                 \
                    const float p = expf(sc - nm);                                                  \
                    _Pragma("unroll")                                                               \
                    for (int e = 0; e < ELEMS; ++e) O_V[e] = fmaf(p, vv[e], O_V[e] * alpha);        \
                    L_V = L_V * alpha + p;                                                          \
                    M_V = nm;                                                                       \
                }                                                                                   \
            }

        STEP_W32_Q(0, q0, m0, l0, o0)
        STEP_W32_Q(1, q1, m1, l1, o1)
        STEP_W32_Q(2, q2, m2, l2, o2)
        STEP_W32_Q(3, q3, m3, l3, o3)
        #undef STEP_W32_Q
    }

    if (sinks) {
        const float sv = sinks[h];
        #define APPLY_W32_SINK(QI, M_V, L_V, O_V)                                                   \
            if (valid_q > (QI)) {                                                                   \
                if (sv > M_V) {                                                                     \
                    const float ms = expf(M_V - sv);                                                \
                    _Pragma("unroll")                                                               \
                    for (int e = 0; e < ELEMS; ++e) O_V[e] *= ms;                                   \
                    L_V = L_V * ms + 1.0f;                                                          \
                } else {                                                                            \
                    L_V += expf(sv - M_V);                                                          \
                }                                                                                   \
            }
        APPLY_W32_SINK(0, m0, l0, o0)
        APPLY_W32_SINK(1, m1, l1, o1)
        APPLY_W32_SINK(2, m2, l2, o2)
        APPLY_W32_SINK(3, m3, l3, o3)
        #undef APPLY_W32_SINK
    }

    #define STORE_W32_Q(QI, L_V, O_V)                                                               \
        if (valid_q > (QI)) {                                                                       \
            const float inv = (L_V > 0.0f) ? (1.0f / L_V) : 0.0f;                                   \
            float* dst = out + (size_t(t0 + (QI)) * n_head + h) * HD + d_base;                      \
            _Pragma("unroll")                                                                       \
            for (int e = 0; e < ELEMS; ++e) dst[e] = O_V[e] * inv;                                  \
        }
    STORE_W32_Q(0, l0, o0)
    STORE_W32_Q(1, l1, o1)
    STORE_W32_Q(2, l2, o2)
    STORE_W32_Q(3, l3, o3)
    #undef STORE_W32_Q
}

extern "C" __global__ __launch_bounds__(128) void std_gqa_prefill_w32_hd64(
    const float* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out, int n_head, int n_kv, int pos0, int m_tokens, int max_pos,
    float scale, int swa_window, float softcap, const float* __restrict__ sinks
) {
    std_gqa_prefill_w32_impl<64>(q, k_cache, v_cache, out, n_head, n_kv, pos0, m_tokens, max_pos, scale, swa_window, softcap, sinks);
}

extern "C" __global__ __launch_bounds__(128) void std_gqa_prefill_w32_hd128(
    const float* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out, int n_head, int n_kv, int pos0, int m_tokens, int max_pos,
    float scale, int swa_window, float softcap, const float* __restrict__ sinks
) {
    std_gqa_prefill_w32_impl<128>(q, k_cache, v_cache, out, n_head, n_kv, pos0, m_tokens, max_pos, scale, swa_window, softcap, sinks);
}

extern "C" __global__ __launch_bounds__(128) void std_gqa_prefill_w32_hd256(
    const float* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    float* __restrict__ out, int n_head, int n_kv, int pos0, int m_tokens, int max_pos,
    float scale, int swa_window, float softcap, const float* __restrict__ sinks
) {
    std_gqa_prefill_w32_impl<256>(q, k_cache, v_cache, out, n_head, n_kv, pos0, m_tokens, max_pos, scale, swa_window, softcap, sinks);
}

// 7. Fused SwiGLU/GEGLU/SwiGLU-OAI + 8-lane LDS-free StdQ8Act pack for Dense/MoE FFN.
// Grid: (((ff / 32) + 31)/32, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_swiglu_pack(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    StdQ8Act* __restrict__ out,
    int ff,
    int act_mode
) {
    const int nb = ff >> 5;
    const int blk = int(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (blk >= nb) return;
    const int sub_lane = threadIdx.x & 7;
    const int tok = blockIdx.y;
    const size_t base = size_t(tok) * ff + blk * 32 + sub_lane * 4;
    const float v0 = s_glu_act(gate[base + 0], up[base + 0], act_mode);
    const float v1 = s_glu_act(gate[base + 1], up[base + 1], act_mode);
    const float v2 = s_glu_act(gate[base + 2], up[base + 2], act_mode);
    const float v3 = s_glu_act(gate[base + 3], up[base + 3], act_mode);
    s_pack_q81_sub8(v0, v1, v2, v3, sub_lane, &out[size_t(tok) * nb + blk]);
}

// 7b. Add per-expert bias: buf[slot, j] += bias[ids[slot] * cols + j] (for Compat/Prefill MoE).
// Grid: ((cols + 255)/256, slots, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_add_expert_bias(
    float* __restrict__ buf,
    const float* __restrict__ bias,
    const int* __restrict__ ids,
    int cols
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= cols) return;
    const int slot = blockIdx.y;
    const int exp_id = ids[slot];
    buf[size_t(slot) * cols + j] += bias[size_t(exp_id) * cols + j];
}

// 8. Residual add: residual[tok, j] += branch[tok, j].
// Grid: ((d + 255)/256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_residual_add(
    float* __restrict__ residual,
    const float* __restrict__ branch,
    int d
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= d) return;
    const int tok = blockIdx.y;
    const size_t idx = size_t(tok) * d + j;
    residual[idx] += branch[idx];
}

// 8b. In-place weighted MoE merge into residual: residual[j] += sum_{s=0..slots-1} w[s] * (down[s, j] + b_down[ids[s], j]).
// Grid: ((d + 255)/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_moe_merge_inplace(
    float* __restrict__ residual,
    const float* __restrict__ down,
    const float* __restrict__ weights,
    int d,
    int slots,
    const float* __restrict__ b_down,
    const int* __restrict__ ids
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= d) return;
    float acc = residual[j];
    for (int s = 0; s < slots; ++s) {
        float v = down[size_t(s) * d + j];
        if (b_down && ids) v += b_down[size_t(ids[s]) * d + j];
        acc = fmaf(weights[s], v, acc);
    }
    residual[j] = acc;
}

// 9a. Parallel Stage-1 MoE Router GEMV: 4 experts/WG (32 WGs for 128 experts), float4 loads + optional bias.
// Grid: ((n_expert + 3)/4, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void std_router_gemv(
    const float* __restrict__ w_router,
    const float* __restrict__ b_router,
    const float* __restrict__ x_norm,
    float* __restrict__ scores_out,
    int d,
    int n_expert
) {
    const int e = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (e >= n_expert) return;
    const int lane = threadIdx.x & 31;
    const float4* row4 = reinterpret_cast<const float4*>(w_router + size_t(e) * d);
    const float4* x4 = reinterpret_cast<const float4*>(x_norm);
    const int d4 = d >> 2;
    float acc = 0.0f;
    for (int j = lane; j < d4; j += 32) {
        const float4 wv = row4[j];
        const float4 xv = x4[j];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = s_wave_sum(acc);
    if (lane == 0) {
        if (b_router) acc += b_router[e];
        scores_out[e] = acc;
    }
}

// 9b. Stage-2 MoE Router Select:
//     gating_func: 0=Softmax->TopK, 1=TopK->Softmax(TopK) (gpt-oss), 2=Sigmoid->TopK (DeepSeek-V3/GLM-4.7).
//     Optional exp_probs_b (selection bias only; unbiased prob used for weights) and group Top-K (n_groups > 1).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_router_select_topk(
    const float* __restrict__ scores_in,
    const float* __restrict__ w_shared_gate,
    const float* __restrict__ x_norm,
    int* __restrict__ top_ids,
    float* __restrict__ top_w,
    int d,
    int n_expert,
    int top_k,
    int norm_topk,
    float weight_scale,
    int has_shared,
    int gating_func,
    const float* __restrict__ exp_probs_b,
    int n_groups,
    int n_group_used
) {
    __shared__ float probs[256];
    __shared__ float sel[256];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < n_expert) probs[tid] = scores_in[tid];
    if (has_shared && warp == 0) {
        if (w_shared_gate) {
            float acc = 0.0f;
            for (int j = lane; j < d; j += 32) {
                acc = fmaf(w_shared_gate[j], x_norm[j], acc);
            }
            acc = s_wave_sum(acc);
            if (lane == 0) top_w[top_k] = 1.0f / (1.0f + expf(-acc));
        } else if (lane == 0) {
            top_w[top_k] = 1.0f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (gating_func == 0) {
            float m = -INFINITY;
            for (int e = 0; e < n_expert; ++e) m = fmaxf(m, probs[e]);
            float sum = 0.0f;
            for (int e = 0; e < n_expert; ++e) {
                probs[e] = expf(probs[e] - m);
                sum += probs[e];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int e = 0; e < n_expert; ++e) probs[e] *= inv_sum;
        } else if (gating_func == 2) {
            for (int e = 0; e < n_expert; ++e) {
                probs[e] = 1.0f / (1.0f + expf(-probs[e]));
            }
        }
        for (int e = 0; e < n_expert; ++e) {
            sel[e] = exp_probs_b ? (probs[e] + exp_probs_b[e]) : probs[e];
        }

        // Optional DeepSeek-V3 group Top-K masking
        if (n_groups > 1 && n_group_used > 0 && n_group_used < n_groups && (n_expert % n_groups) == 0) {
            const int per_g = n_expert / n_groups;
            float g_score[32];
            for (int g = 0; g < n_groups && g < 32; ++g) {
                float b0 = -INFINITY, b1 = -INFINITY;
                for (int i = 0; i < per_g; ++i) {
                    const float v = sel[g * per_g + i];
                    if (v > b0) { b1 = b0; b0 = v; }
                    else if (v > b1) { b1 = v; }
                }
                g_score[g] = b0 + (per_g > 1 ? b1 : 0.0f);
            }
            bool keep_g[32];
            for (int g = 0; g < n_groups && g < 32; ++g) keep_g[g] = false;
            for (int k = 0; k < n_group_used; ++k) {
                int best_g = -1;
                float best_v = -INFINITY;
                for (int g = 0; g < n_groups && g < 32; ++g) {
                    if (!keep_g[g] && (g_score[g] > best_v || (g_score[g] == best_v && (best_g < 0 || g < best_g)))) {
                        best_v = g_score[g];
                        best_g = g;
                    }
                }
                if (best_g >= 0) keep_g[best_g] = true;
            }
            for (int g = 0; g < n_groups && g < 32; ++g) {
                if (!keep_g[g]) {
                    for (int i = 0; i < per_g; ++i) sel[g * per_g + i] = -INFINITY;
                }
            }
        }

        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_v = -INFINITY;
            for (int e = 0; e < n_expert; ++e) {
                const float v = sel[e];
                if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
                    best_v = v;
                    best_e = e;
                }
            }
            top_ids[k] = best_e;
            const float wv = (best_e >= 0) ? probs[best_e] : 0.0f;
            top_w[k] = wv;
            top_sum += wv;
            if (best_e >= 0) sel[best_e] = -INFINITY;
        }
        if (gating_func == 1) {
            float m = -INFINITY;
            for (int k = 0; k < top_k; ++k) m = fmaxf(m, top_w[k]);
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                top_w[k] = expf(top_w[k] - m);
                sum += top_w[k];
            }
            const float mult = (sum > 0.0f) ? (weight_scale / sum) : weight_scale;
            for (int k = 0; k < top_k; ++k) top_w[k] *= mult;
        } else {
            const float mult = (norm_topk && top_sum > 0.0f) ? (weight_scale / top_sum) : weight_scale;
            for (int k = 0; k < top_k; ++k) top_w[k] *= mult;
        }
    }
}

// ============================================================================
// 9d. Phase 8-A DeepSeek2 MLA (Multi-head Latent Attention) Kernels
//     Supports both Absorbed MLA (1-head compressed KV) and Legacy Unabsorbed MLA.
// ============================================================================

// Absorbed MLA prep (M=1, Graph-capturable):
//   blockIdx.x == 0: RMSNorm(kv_cmpr_pe[0..kv_lora]) -> FP16 k_cache[pos, 0..kv_lora],
//                    NORM RoPE(kv_cmpr_pe[kv_lora..k_dim]) -> FP16 k_cache[pos, kv_lora..k_dim].
//   blockIdx.x == 1..n_head: pack q_nope[h] -> q_nope_q8[h],
//                    NORM RoPE(q_pe[h]) -> FP32 q_mla[h, kv_lora..k_dim].
// Grid: (n_head + 1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_mla_prep_kv_absorbed_dev(
    const float* __restrict__ q_raw,
    const float* __restrict__ kv_cmpr_pe,
    const float* __restrict__ w_kv_a_norm,
    const float* __restrict__ inv_freq,
    __half* __restrict__ k_cache,
    StdQ8Act* __restrict__ q_nope_q8,
    float* __restrict__ q_mla,
    int kv_lora_rank,
    int qk_nope,
    int rope_dim,
    const int* __restrict__ params,
    float eps,
    float rope_mscale
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int pos = params[1];
    const int k_dim = kv_lora_rank + rope_dim;

    if (blockIdx.x == 0) {
        float sq = 0.0f;
        for (int j = tid; j < kv_lora_rank; j += 256) {
            const float v = kv_cmpr_pe[j];
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(kv_lora_rank) + eps);
        __half* dst = k_cache + size_t(pos) * k_dim;
        for (int j = tid; j < kv_lora_rank; j += 256) {
            dst[j] = __float2half((kv_cmpr_pe[j] * inv) * w_kv_a_norm[j]);
        }
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = kv_cmpr_pe[kv_lora_rank + pair * 2];
            const float x1 = kv_cmpr_pe[kv_lora_rank + pair * 2 + 1];
            const float out_v = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            dst[kv_lora_rank + tid] = __float2half(out_v);
        }
    } else {
        const int h = int(blockIdx.x) - 1;
        const int q_hd = qk_nope + rope_dim;
        const float* qh = q_raw + size_t(h) * q_hd;
        const int nb_nope = qk_nope >> 5;
        const int sub_blk = tid >> 3;
        const int sub_lane = tid & 7;
        for (int blk = sub_blk; blk < nb_nope; blk += 32) {
            const int base = blk * 32 + sub_lane * 4;
            s_pack_q81_sub8(
                qh[base + 0], qh[base + 1], qh[base + 2], qh[base + 3],
                sub_lane,
                &q_nope_q8[size_t(h) * nb_nope + blk]
            );
        }
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = qh[qk_nope + pair * 2];
            const float x1 = qh[qk_nope + pair * 2 + 1];
            q_mla[size_t(h) * k_dim + kv_lora_rank + tid] =
                ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    }
}

// Legacy Unabsorbed MLA prep step 1 (M=1, Graph-capturable):
//   blockIdx.x == 0: RMSNorm(kv_cmpr_pe[0..kv_lora]) -> kv_cmpr_q8,
//                    NORM RoPE in-place on kv_cmpr_pe[kv_lora..kv_lora+rope_dim].
//   blockIdx.x == 1..n_head: NORM RoPE in-place on q[h, qk_nope..qk_nope+rope_dim].
// Grid: (n_head + 1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_mla_legacy_norm_rope_dev(
    float* __restrict__ q,
    float* __restrict__ kv_cmpr_pe,
    const float* __restrict__ w_kv_a_norm,
    const float* __restrict__ inv_freq,
    StdQ8Act* __restrict__ kv_cmpr_q8,
    int kv_lora_rank,
    int qk_nope,
    int rope_dim,
    const int* __restrict__ params,
    float eps,
    float rope_mscale
) {
    __shared__ float sh8[8];
    __shared__ float sh_pe[256];
    const int tid = threadIdx.x;
    const int pos = params[1];

    if (blockIdx.x == 0) {
        float sq = 0.0f;
        for (int j = tid; j < kv_lora_rank; j += 256) {
            const float v = kv_cmpr_pe[j];
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(kv_lora_rank) + eps);
        const int nb = kv_lora_rank >> 5;
        const int sub_blk = tid >> 3;
        const int sub_lane = tid & 7;
        for (int blk = sub_blk; blk < nb; blk += 32) {
            const int base = blk * 32 + sub_lane * 4;
            s_pack_q81_sub8(
                (kv_cmpr_pe[base + 0] * inv) * w_kv_a_norm[base + 0],
                (kv_cmpr_pe[base + 1] * inv) * w_kv_a_norm[base + 1],
                (kv_cmpr_pe[base + 2] * inv) * w_kv_a_norm[base + 2],
                (kv_cmpr_pe[base + 3] * inv) * w_kv_a_norm[base + 3],
                sub_lane,
                &kv_cmpr_q8[blk]
            );
        }
        if (tid < rope_dim) sh_pe[tid] = kv_cmpr_pe[kv_lora_rank + tid];
        __syncthreads();
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = sh_pe[pair * 2];
            const float x1 = sh_pe[pair * 2 + 1];
            kv_cmpr_pe[kv_lora_rank + tid] = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    } else {
        const int h = int(blockIdx.x) - 1;
        const int k_dim = qk_nope + rope_dim;
        float* q_pe = q + size_t(h) * k_dim + qk_nope;
        if (tid < rope_dim) sh_pe[tid] = q_pe[tid];
        __syncthreads();
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = sh_pe[pair * 2];
            const float x1 = sh_pe[pair * 2 + 1];
            q_pe[tid] = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    }
}

// Legacy Unabsorbed MLA prep step 2: scatter kv_b_out + k_pe into (k_cache, v_cache).
// Grid: (n_head, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_mla_legacy_scatter_kv_dev(
    const float* __restrict__ kv_b_out,
    const float* __restrict__ k_pe,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int qk_nope,
    int rope_dim,
    int v_dim,
    const int* __restrict__ params,
    int max_pos
) {
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int pos = params[1];
    const int k_dim = qk_nope + rope_dim;
    const float* src = kv_b_out + size_t(h) * (qk_nope + v_dim);
    __half* k_dst = k_cache + (size_t(h) * max_pos + pos) * k_dim;
    __half* v_dst = v_cache + (size_t(h) * max_pos + pos) * v_dim;
    for (int j = tid; j < qk_nope; j += 256) k_dst[j] = __float2half(src[j]);
    for (int j = tid; j < rope_dim; j += 256) k_dst[qk_nope + j] = __float2half(k_pe[j]);
    for (int j = tid; j < v_dim; j += 256) v_dst[j] = __float2half(src[qk_nope + j]);
}

// Asymmetric Split-KV GQA/MQA Decode for MLA (k_dim <= 1024, v_dim <= 512, arbitrary v_stride).
// Grid: (n_splits, n_head, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_asym_gqa_decode_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int k_dim,
    int v_dim,
    int v_stride,
    const int* __restrict__ params,
    int max_pos,
    int n_splits,
    float scale
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int split = blockIdx.x;
    const int h = blockIdx.y;
    const int kv_h = h / (n_head / n_kv);
    const int pos = params[1];
    const int total = pos + 1;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int t0 = split * chunk;
    const int t1 = min(t0 + chunk, total);

    const float* qh = q + size_t(h) * k_dim;
    const float q0 = (tid < k_dim) ? qh[tid] : 0.0f;
    const float q1 = (tid + 256 < k_dim) ? qh[tid + 256] : 0.0f;
    const float q2 = (tid + 512 < k_dim) ? qh[tid + 512] : 0.0f;
    const float q3 = (tid + 768 < k_dim) ? qh[tid + 768] : 0.0f;

    const __half* kh_base = k_cache + size_t(kv_h) * max_pos * k_dim;
    const __half* vh_base = v_cache + size_t(kv_h) * max_pos * v_stride;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const __half* kt = kh_base + size_t(t) * k_dim;
        float dot = (tid < k_dim) ? (q0 * __half2float(kt[tid])) : 0.0f;
        if (tid + 256 < k_dim) dot = fmaf(q1, __half2float(kt[tid + 256]), dot);
        if (tid + 512 < k_dim) dot = fmaf(q2, __half2float(kt[tid + 512]), dot);
        if (tid + 768 < k_dim) dot = fmaf(q3, __half2float(kt[tid + 768]), dot);
        const float score = s_block256_sum(dot, sh8) * scale;
        const float new_m = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_m);
        const float p = expf(score - new_m);
        const __half* vt = vh_base + size_t(t) * v_stride;
        if (tid < v_dim) o0 = fmaf(p, __half2float(vt[tid]), o0 * alpha);
        if (tid + 256 < v_dim) o1 = fmaf(p, __half2float(vt[tid + 256]), o1 * alpha);
        l_sum = l_sum * alpha + p;
        m_max = new_m;
    }

    const int slot = h * n_splits + split;
    if (tid == 0) {
        part_m[slot] = m_max;
        part_l[slot] = l_sum;
    }
    float* dst = part_o + size_t(slot) * v_dim;
    if (tid < v_dim) dst[tid] = o0;
    if (tid + 256 < v_dim) dst[tid + 256] = o1;
}

// Asymmetric Split-KV Combine + 8-lane Q8_1 pack directly into out_q8 (supports v_dim <= 512, 0 barriers, 0 LDS).
// Grid: (n_head, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void std_asym_gqa_decode_combine_pack(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    StdQ8Act* __restrict__ out_q8,
    int n_head,
    int v_dim,
    int n_splits
) {
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int n_blk_head = v_dim >> 5;
    const int local_blk = tid >> 3;
    if (local_blk >= n_blk_head) return;
    const int sub_lane = tid & 7;
    const int base = local_blk * 32 + sub_lane * 4;

    float g_m = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        g_m = fmaxf(g_m, part_m[h * n_splits + s]);
    }
    float g_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int slot = h * n_splits + s;
        const float ls = part_l[slot];
        if (ls > 0.0f) {
            const float w = expf(part_m[slot] - g_m);
            g_l += ls * w;
            const float* po = part_o + size_t(slot) * v_dim + base;
            o0 = fmaf(po[0], w, o0);
            o1 = fmaf(po[1], w, o1);
            o2 = fmaf(po[2], w, o2);
            o3 = fmaf(po[3], w, o3);
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    s_pack_q81_sub8(
        o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l,
        sub_lane,
        &out_q8[size_t(h) * n_blk_head + local_blk]
    );
}

// ============================================================================
// 9e. Phase 8-B Batched MoE & MLA Prefill Kernels (0 sync, 0 atomics, 0 WMMA)
// ============================================================================

// Batched Stage-1 MoE Router GEMV over M tokens.
// Grid: ((n_expert + 3)/4, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void std_router_gemv_batch(
    const float* __restrict__ w_router,
    const float* __restrict__ b_router,
    const float* __restrict__ x_norm,
    float* __restrict__ scores_out,
    int d,
    int n_expert
) {
    const int e = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (e >= n_expert) return;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const float4* row4 = reinterpret_cast<const float4*>(w_router + size_t(e) * d);
    const float4* x4 = reinterpret_cast<const float4*>(x_norm + size_t(tok) * d);
    const int d4 = d >> 2;
    float acc = 0.0f;
    for (int j = lane; j < d4; j += 32) {
        const float4 wv = row4[j];
        const float4 xv = x4[j];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = s_wave_sum(acc);
    if (lane == 0) {
        if (b_router) acc += b_router[e];
        scores_out[size_t(tok) * n_expert + e] = acc;
    }
}

// Batched Stage-2 MoE Router Select over M tokens (all shared memory, 0 local arrays).
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_router_select_topk_batch(
    const float* __restrict__ scores_in,
    const float* __restrict__ w_shared_gate,
    const float* __restrict__ x_norm,
    int* __restrict__ top_ids,
    float* __restrict__ top_w,
    int d,
    int n_expert,
    int top_k,
    int norm_topk,
    float weight_scale,
    int has_shared,
    int gating_func,
    const float* __restrict__ exp_probs_b,
    int n_groups,
    int n_group_used
) {
    __shared__ float probs[256];
    __shared__ float sel[256];
    __shared__ float g_score[32];
    __shared__ int keep_g[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tok = blockIdx.x;
    const int moe_slots = top_k + (has_shared ? 1 : 0);

    const float* sc_tok = scores_in + size_t(tok) * n_expert;
    const float* xn_tok = x_norm + size_t(tok) * d;
    int* ids_tok = top_ids + size_t(tok) * top_k;
    float* w_tok = top_w + size_t(tok) * moe_slots;

    if (tid < n_expert) probs[tid] = sc_tok[tid];
    if (has_shared && warp == 0) {
        if (w_shared_gate) {
            float acc = 0.0f;
            for (int j = lane; j < d; j += 32) {
                acc = fmaf(w_shared_gate[j], xn_tok[j], acc);
            }
            acc = s_wave_sum(acc);
            if (lane == 0) w_tok[top_k] = 1.0f / (1.0f + expf(-acc));
        } else if (lane == 0) {
            w_tok[top_k] = 1.0f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        if (gating_func == 0) {
            float m = -INFINITY;
            for (int e = 0; e < n_expert; ++e) m = fmaxf(m, probs[e]);
            float sum = 0.0f;
            for (int e = 0; e < n_expert; ++e) {
                probs[e] = expf(probs[e] - m);
                sum += probs[e];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int e = 0; e < n_expert; ++e) probs[e] *= inv_sum;
        } else if (gating_func == 2) {
            for (int e = 0; e < n_expert; ++e) {
                probs[e] = 1.0f / (1.0f + expf(-probs[e]));
            }
        }
        for (int e = 0; e < n_expert; ++e) {
            sel[e] = exp_probs_b ? (probs[e] + exp_probs_b[e]) : probs[e];
        }

        if (n_groups > 1 && n_group_used > 0 && n_group_used < n_groups && (n_expert % n_groups) == 0) {
            const int per_g = n_expert / n_groups;
            for (int g = 0; g < n_groups && g < 32; ++g) {
                float b0 = -INFINITY, b1 = -INFINITY;
                for (int i = 0; i < per_g; ++i) {
                    const float v = sel[g * per_g + i];
                    if (v > b0) { b1 = b0; b0 = v; }
                    else if (v > b1) { b1 = v; }
                }
                g_score[g] = b0 + (per_g > 1 ? b1 : 0.0f);
                keep_g[g] = 0;
            }
            for (int k = 0; k < n_group_used; ++k) {
                int best_g = -1;
                float best_v = -INFINITY;
                for (int g = 0; g < n_groups && g < 32; ++g) {
                    if (!keep_g[g] && (g_score[g] > best_v || (g_score[g] == best_v && (best_g < 0 || g < best_g)))) {
                        best_v = g_score[g];
                        best_g = g;
                    }
                }
                if (best_g >= 0) keep_g[best_g] = 1;
            }
            for (int g = 0; g < n_groups && g < 32; ++g) {
                if (!keep_g[g]) {
                    for (int i = 0; i < per_g; ++i) sel[g * per_g + i] = -INFINITY;
                }
            }
        }

        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_v = -INFINITY;
            for (int e = 0; e < n_expert; ++e) {
                const float v = sel[e];
                if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
                    best_v = v;
                    best_e = e;
                }
            }
            ids_tok[k] = best_e;
            const float wv = (best_e >= 0) ? probs[best_e] : 0.0f;
            w_tok[k] = wv;
            top_sum += wv;
            if (best_e >= 0) sel[best_e] = -INFINITY;
        }
        if (gating_func == 1) {
            float m = -INFINITY;
            for (int k = 0; k < top_k; ++k) m = fmaxf(m, w_tok[k]);
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                w_tok[k] = expf(w_tok[k] - m);
                sum += w_tok[k];
            }
            const float mult = (sum > 0.0f) ? (weight_scale / sum) : weight_scale;
            for (int k = 0; k < top_k; ++k) w_tok[k] *= mult;
        } else {
            const float mult = (norm_topk && top_sum > 0.0f) ? (weight_scale / top_sum) : weight_scale;
            for (int k = 0; k < top_k; ++k) w_tok[k] *= mult;
        }
    }
}

// Deterministic GPU expert bucketing & Tile-4 task builder (0 host syncs, 0 atomics).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_moe_group_tasks(
    const int* __restrict__ top_ids,
    int* __restrict__ bucket_tok,
    int* __restrict__ bucket_exp,
    int* __restrict__ inv_slot,
    StdMoeTask* __restrict__ tasks_out,
    int* __restrict__ n_tasks_out,
    int m_tokens,
    int top_k,
    int n_expert
) {
    __shared__ int sh_cnt[256];
    __shared__ int sh_off[256];
    __shared__ int sh_cur[256];
    const int tid = threadIdx.x;
    sh_cnt[tid] = 0;
    sh_off[tid] = 0;
    sh_cur[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        const int total = m_tokens * top_k;
        for (int idx = 0; idx < total; ++idx) {
            const int e = top_ids[idx];
            if (e >= 0 && e < n_expert) sh_cnt[e] += 1;
        }
        int running = 0;
        int n_tasks = 0;
        for (int e = 0; e < n_expert; ++e) {
            const int c = sh_cnt[e];
            sh_off[e] = running;
            sh_cur[e] = running;
            for (int s = 0; s < c; s += 4) {
                StdMoeTask t;
                t.exp_id = e;
                t.start = running + s;
                t.count = min(4, c - s);
                t.pad = 0;
                tasks_out[n_tasks++] = t;
            }
            running += c;
        }
        *n_tasks_out = n_tasks;
        for (int tok = 0; tok < m_tokens; ++tok) {
            for (int k = 0; k < top_k; ++k) {
                const int idx = tok * top_k + k;
                const int e = top_ids[idx];
                if (e >= 0 && e < n_expert) {
                    const int pos = sh_cur[e]++;
                    bucket_tok[pos] = tok;
                    bucket_exp[pos] = e;
                    inv_slot[idx] = pos;
                } else {
                    inv_slot[idx] = 0;
                }
            }
        }
    }
}

// Gather x_q8 rows into expert-grouped order: grouped_q8[b] = x_q8[bucket_tok[b]].
// Grid: (((cols / 32) + 255)/256, M * top_k, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_moe_gather_q8(
    const StdQ8Act* __restrict__ x_q8,
    const int* __restrict__ bucket_tok,
    StdQ8Act* __restrict__ grouped_q8,
    int nb
) {
    const int blk = int(blockIdx.x) * 256 + threadIdx.x;
    if (blk >= nb) return;
    const int b = blockIdx.y;
    const int tok = bucket_tok[b];
    grouped_q8[size_t(b) * nb + blk] = x_q8[size_t(tok) * nb + blk];
}

// Deterministic non-atomic MoE scatter-add back into hidden[tok, d] in exact k=0..top_k-1 order.
// Grid: ((d + 255)/256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_moe_scatter_add_batch(
    float* __restrict__ hidden,
    const float* __restrict__ down_grouped,
    const float* __restrict__ top_w,
    const int* __restrict__ inv_slot,
    const float* __restrict__ b_down,
    const int* __restrict__ top_ids,
    int d,
    int top_k,
    int moe_slots
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= d) return;
    const int tok = blockIdx.y;
    float acc = hidden[size_t(tok) * d + j];
    const float* w_tok = top_w + size_t(tok) * moe_slots;
    const int* inv_tok = inv_slot + size_t(tok) * top_k;
    const int* ids_tok = top_ids + size_t(tok) * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int b = inv_tok[k];
        float v = down_grouped[size_t(b) * d + j];
        if (b_down) v += b_down[size_t(ids_tok[k]) * d + j];
        acc = fmaf(w_tok[k], v, acc);
    }
    hidden[size_t(tok) * d + j] = acc;
}

// Batched Shared-Expert weighted residual add: hidden[tok, j] += top_w[tok * moe_slots + top_k] * shared_down[tok, j].
// Grid: ((d + 255)/256, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_moe_shared_add_batch(
    float* __restrict__ hidden,
    const float* __restrict__ shared_down,
    const float* __restrict__ top_w,
    int d,
    int top_k,
    int moe_slots
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= d) return;
    const int tok = blockIdx.y;
    const float w = top_w[size_t(tok) * moe_slots + top_k];
    hidden[size_t(tok) * d + j] = fmaf(w, shared_down[size_t(tok) * d + j], hidden[size_t(tok) * d + j]);
}

// Batched Absorbed MLA prep (M >= 1):
//   blockIdx.x == 0: RMSNorm(kv_cmpr[tok]) + NORM RoPE(k_pe[tok]) -> k_cache[pos0 + tok].
//   blockIdx.x == 1..n_head: pack q_nope[tok, h] -> q_nope_q8[h, tok] (head-major!),
//                            NORM RoPE(q_pe[tok, h]) -> q_mla[h, tok, kv_lora..k_dim] (head-major!).
// Grid: (n_head + 1, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_mla_prep_kv_absorbed_batch(
    const float* __restrict__ q_raw,
    const float* __restrict__ kv_cmpr_pe,
    const float* __restrict__ w_kv_a_norm,
    const float* __restrict__ inv_freq,
    __half* __restrict__ k_cache,
    StdQ8Act* __restrict__ q_nope_q8,
    float* __restrict__ q_mla,
    int n_head,
    int m_tokens,
    int kv_lora_rank,
    int qk_nope,
    int rope_dim,
    int pos0,
    float eps,
    float rope_mscale
) {
    __shared__ float sh8[8];
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int k_dim = kv_lora_rank + rope_dim;

    if (blockIdx.x == 0) {
        const float* kvc = kv_cmpr_pe + size_t(tok) * k_dim;
        float sq = 0.0f;
        for (int j = tid; j < kv_lora_rank; j += 256) {
            const float v = kvc[j];
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(kv_lora_rank) + eps);
        __half* dst = k_cache + size_t(pos) * k_dim;
        for (int j = tid; j < kv_lora_rank; j += 256) {
            dst[j] = __float2half((kvc[j] * inv) * w_kv_a_norm[j]);
        }
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = kvc[kv_lora_rank + pair * 2];
            const float x1 = kvc[kv_lora_rank + pair * 2 + 1];
            const float out_v = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
            dst[kv_lora_rank + tid] = __float2half(out_v);
        }
    } else {
        const int h = int(blockIdx.x) - 1;
        const int q_hd = qk_nope + rope_dim;
        const float* qh = q_raw + (size_t(tok) * n_head + h) * q_hd;
        const int nb_nope = qk_nope >> 5;
        const int sub_blk = tid >> 3;
        const int sub_lane = tid & 7;
        StdQ8Act* dst_q8 = q_nope_q8 + (size_t(h) * m_tokens + tok) * nb_nope;
        for (int blk = sub_blk; blk < nb_nope; blk += 32) {
            const int base = blk * 32 + sub_lane * 4;
            s_pack_q81_sub8(qh[base + 0], qh[base + 1], qh[base + 2], qh[base + 3], sub_lane, &dst_q8[blk]);
        }
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = qh[qk_nope + pair * 2];
            const float x1 = qh[qk_nope + pair * 2 + 1];
            q_mla[(size_t(h) * m_tokens + tok) * k_dim + kv_lora_rank + tid] =
                ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    }
}

// Batched Legacy MLA prep step 1 (M >= 1).
// Grid: (n_head + 1, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_mla_legacy_norm_rope_batch(
    float* __restrict__ q,
    float* __restrict__ kv_cmpr_pe,
    const float* __restrict__ w_kv_a_norm,
    const float* __restrict__ inv_freq,
    StdQ8Act* __restrict__ kv_cmpr_q8,
    int n_head,
    int kv_lora_rank,
    int qk_nope,
    int rope_dim,
    int pos0,
    float eps,
    float rope_mscale
) {
    __shared__ float sh8[8];
    __shared__ float sh_pe[256];
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int kv_stride = kv_lora_rank + rope_dim;

    if (blockIdx.x == 0) {
        float* kvc = kv_cmpr_pe + size_t(tok) * kv_stride;
        float sq = 0.0f;
        for (int j = tid; j < kv_lora_rank; j += 256) {
            const float v = kvc[j];
            sq = fmaf(v, v, sq);
        }
        const float inv = rsqrtf(s_block256_sum(sq, sh8) / float(kv_lora_rank) + eps);
        const int nb = kv_lora_rank >> 5;
        const int sub_blk = tid >> 3;
        const int sub_lane = tid & 7;
        StdQ8Act* dst_q8 = kv_cmpr_q8 + size_t(tok) * nb;
        for (int blk = sub_blk; blk < nb; blk += 32) {
            const int base = blk * 32 + sub_lane * 4;
            s_pack_q81_sub8(
                (kvc[base + 0] * inv) * w_kv_a_norm[base + 0],
                (kvc[base + 1] * inv) * w_kv_a_norm[base + 1],
                (kvc[base + 2] * inv) * w_kv_a_norm[base + 2],
                (kvc[base + 3] * inv) * w_kv_a_norm[base + 3],
                sub_lane,
                &dst_q8[blk]
            );
        }
        if (tid < rope_dim) sh_pe[tid] = kvc[kv_lora_rank + tid];
        __syncthreads();
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = sh_pe[pair * 2];
            const float x1 = sh_pe[pair * 2 + 1];
            kvc[kv_lora_rank + tid] = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    } else {
        const int h = int(blockIdx.x) - 1;
        const int k_dim = qk_nope + rope_dim;
        float* q_pe = q + (size_t(tok) * n_head + h) * k_dim + qk_nope;
        if (tid < rope_dim) sh_pe[tid] = q_pe[tid];
        __syncthreads();
        if (tid < rope_dim) {
            const int pair = tid >> 1;
            const float theta = float(pos) * inv_freq[pair];
            float s, c;
            sincosf(theta, &s, &c);
            s *= rope_mscale;
            c *= rope_mscale;
            const float x0 = sh_pe[pair * 2];
            const float x1 = sh_pe[pair * 2 + 1];
            q_pe[tid] = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
    }
}

// Batched Legacy MLA prep step 2: scatter kv_b_out + k_pe into (k_cache, v_cache) for M tokens.
// Grid: (n_head, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_mla_legacy_scatter_kv_batch(
    const float* __restrict__ kv_b_out,
    const float* __restrict__ kv_cmpr_pe,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head,
    int kv_lora_rank,
    int qk_nope,
    int rope_dim,
    int v_dim,
    int pos0,
    int max_pos
) {
    const int tid = threadIdx.x;
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int pos = pos0 + tok;
    const int k_dim = qk_nope + rope_dim;
    const float* src = kv_b_out + (size_t(tok) * n_head + h) * (qk_nope + v_dim);
    const float* k_pe = kv_cmpr_pe + size_t(tok) * (kv_lora_rank + rope_dim) + kv_lora_rank;
    __half* k_dst = k_cache + (size_t(h) * max_pos + pos) * k_dim;
    __half* v_dst = v_cache + (size_t(h) * max_pos + pos) * v_dim;
    for (int j = tid; j < qk_nope; j += 256) k_dst[j] = __float2half(src[j]);
    for (int j = tid; j < rope_dim; j += 256) k_dst[qk_nope + j] = __float2half(k_pe[j]);
    for (int j = tid; j < v_dim; j += 256) v_dst[j] = __float2half(src[qk_nope + j]);
}

// 4-Query Tiled Asymmetric Causal Prefill Attention for Absorbed & Legacy MLA (k_dim <= 1024, v_dim <= 512).
// When head_major == 1 (Absorbed MLA), q is [n_head, M, k_dim] and out is [n_head, M, v_dim].
// When head_major == 0 (Legacy MLA),   q is [M, n_head, k_dim] and out is [M, n_head, v_dim].
// Grid: (n_head, (M + 3)/4, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void std_asym_gqa_prefill_tile4(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int k_dim,
    int v_dim,
    int v_stride,
    int pos0,
    int m_tokens,
    int max_pos,
    float scale,
    int head_major
) {
    __shared__ float sh8[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.x;
    const int t0 = int(blockIdx.y) * 4;
    const int valid_q = min(4, m_tokens - t0);
    if (valid_q <= 0) return;
    const int kv_h = h / (n_head / n_kv);

    auto q_ptr = [&](int qi) -> const float* {
        const int tok = t0 + qi;
        return head_major
            ? (q + (size_t(h) * m_tokens + tok) * k_dim)
            : (q + (size_t(tok) * n_head + h) * k_dim);
    };
    const float* qp0 = (valid_q > 0) ? q_ptr(0) : nullptr;
    const float* qp1 = (valid_q > 1) ? q_ptr(1) : nullptr;
    const float* qp2 = (valid_q > 2) ? q_ptr(2) : nullptr;
    const float* qp3 = (valid_q > 3) ? q_ptr(3) : nullptr;

    const float q0_0 = (qp0 && tid < k_dim) ? qp0[tid] : 0.0f;
    const float q0_1 = (qp0 && tid + 256 < k_dim) ? qp0[tid + 256] : 0.0f;
    const float q0_2 = (qp0 && tid + 512 < k_dim) ? qp0[tid + 512] : 0.0f;
    const float q0_3 = (qp0 && tid + 768 < k_dim) ? qp0[tid + 768] : 0.0f;

    const float q1_0 = (qp1 && tid < k_dim) ? qp1[tid] : 0.0f;
    const float q1_1 = (qp1 && tid + 256 < k_dim) ? qp1[tid + 256] : 0.0f;
    const float q1_2 = (qp1 && tid + 512 < k_dim) ? qp1[tid + 512] : 0.0f;
    const float q1_3 = (qp1 && tid + 768 < k_dim) ? qp1[tid + 768] : 0.0f;

    const float q2_0 = (qp2 && tid < k_dim) ? qp2[tid] : 0.0f;
    const float q2_1 = (qp2 && tid + 256 < k_dim) ? qp2[tid + 256] : 0.0f;
    const float q2_2 = (qp2 && tid + 512 < k_dim) ? qp2[tid + 512] : 0.0f;
    const float q2_3 = (qp2 && tid + 768 < k_dim) ? qp2[tid + 768] : 0.0f;

    const float q3_0 = (qp3 && tid < k_dim) ? qp3[tid] : 0.0f;
    const float q3_1 = (qp3 && tid + 256 < k_dim) ? qp3[tid + 256] : 0.0f;
    const float q3_2 = (qp3 && tid + 512 < k_dim) ? qp3[tid + 512] : 0.0f;
    const float q3_3 = (qp3 && tid + 768 < k_dim) ? qp3[tid + 768] : 0.0f;

    const __half* kh_base = k_cache + size_t(kv_h) * max_pos * k_dim;
    const __half* vh_base = v_cache + size_t(kv_h) * max_pos * v_stride;
    const int last_end = pos0 + t0 + valid_q - 1;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float o0_0 = 0.0f, o0_1 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f;
    float o2_0 = 0.0f, o2_1 = 0.0f;
    float o3_0 = 0.0f, o3_1 = 0.0f;

    for (int t = 0; t <= last_end; ++t) {
        const __half* kt = kh_base + size_t(t) * k_dim;
        const float k0 = (tid < k_dim) ? __half2float(kt[tid]) : 0.0f;
        const float k1 = (tid + 256 < k_dim) ? __half2float(kt[tid + 256]) : 0.0f;
        const float k2 = (tid + 512 < k_dim) ? __half2float(kt[tid + 512]) : 0.0f;
        const float k3 = (tid + 768 < k_dim) ? __half2float(kt[tid + 768]) : 0.0f;

        const float d0 = s_wave_sum(fmaf(q0_3, k3, fmaf(q0_2, k2, fmaf(q0_1, k1, q0_0 * k0))));
        const float d1 = s_wave_sum(fmaf(q1_3, k3, fmaf(q1_2, k2, fmaf(q1_1, k1, q1_0 * k0))));
        const float d2 = s_wave_sum(fmaf(q2_3, k3, fmaf(q2_2, k2, fmaf(q2_1, k1, q2_0 * k0))));
        const float d3 = s_wave_sum(fmaf(q3_3, k3, fmaf(q3_2, k2, fmaf(q3_1, k1, q3_0 * k0))));
        if (lane == 0) {
            sh8[warp] = d0;
            sh8[8 + warp] = d1;
            sh8[16 + warp] = d2;
            sh8[24 + warp] = d3;
        }
        __syncthreads();

        const __half* vt = vh_base + size_t(t) * v_stride;
        const float v0 = (tid < v_dim) ? __half2float(vt[tid]) : 0.0f;
        const float v1 = (tid + 256 < v_dim) ? __half2float(vt[tid + 256]) : 0.0f;

        #define STEP_ASYM_Q(QI, M_V, L_V, O0_V, O1_V)                                               \
            if (valid_q > (QI) && t <= (pos0 + t0 + (QI))) {                                        \
                const float* sb = sh8 + 8 * (QI);                                                   \
                const float sc = ((sb[0] + sb[1]) + (sb[2] + sb[3]) + (sb[4] + sb[5]) + (sb[6] + sb[7])) * scale; \
                const float nm = fmaxf(M_V, sc);                                                    \
                const float alpha = (M_V == -INFINITY) ? 0.0f : expf(M_V - nm);                     \
                const float p = expf(sc - nm);                                                      \
                if (tid < v_dim) O0_V = fmaf(p, v0, O0_V * alpha);                                  \
                if (tid + 256 < v_dim) O1_V = fmaf(p, v1, O1_V * alpha);                            \
                L_V = L_V * alpha + p;                                                              \
                M_V = nm;                                                                           \
            }

        STEP_ASYM_Q(0, m0, l0, o0_0, o0_1)
        STEP_ASYM_Q(1, m1, l1, o1_0, o1_1)
        STEP_ASYM_Q(2, m2, l2, o2_0, o2_1)
        STEP_ASYM_Q(3, m3, l3, o3_0, o3_1)
        #undef STEP_ASYM_Q
        __syncthreads();
    }

    auto write_q = [&](int qi, float l_v, float o0_v, float o1_v) {
        if (valid_q <= qi) return;
        const int tok = t0 + qi;
        float* dst = head_major
            ? (out + (size_t(h) * m_tokens + tok) * v_dim)
            : (out + (size_t(tok) * n_head + h) * v_dim);
        const float inv = (l_v > 0.0f) ? (1.0f / l_v) : 0.0f;
        if (tid < v_dim) dst[tid] = o0_v * inv;
        if (tid + 256 < v_dim) dst[tid + 256] = o1_v * inv;
    };
    write_q(0, l0, o0_0, o0_1);
    write_q(1, l1, o1_0, o1_1);
    write_q(2, l2, o2_0, o2_1);
    write_q(3, l3, o3_0, o3_1);
}

// 0-Barrier, 0-LDS Wave32 Absorbed MLA 2-Query Tiled Prefill specialized for k_dim==576, v_dim==512
// (GLM-4.7-Flash, DeepSeek-V2/V2.5/V3/R1: kv_lora_rank=512, rope_dim=64, n_kv=1, head-major Q & Latent).
// Reuses the 512-dim compressed latent load simultaneously as K_nope and V (cuts KV DRAM traffic by ~50%).
// Grid: (n_head, (M + 7)/8, 1), Block: (128, 1, 1) [4 warps * 2 queries = 8 queries/block]
extern "C" __global__ __launch_bounds__(128) void std_mla_absorbed_prefill_w32_576(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    float* __restrict__ out,
    int m_tokens,
    int pos0,
    float scale
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    const int t0 = int(blockIdx.y) * 8 + warp * 2;
    const int valid_q = min(2, m_tokens - t0);
    if (valid_q <= 0) return;

    const int d_lat = lane * 16;
    const int d_pe = 512 + lane * 2;
    const float* qp0 = q + (size_t(h) * m_tokens + (t0 + 0)) * 576;
    const float* qp1 = (valid_q > 1) ? (q + (size_t(h) * m_tokens + (t0 + 1)) * 576) : qp0;

    float ql0[16], ql1[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        ql0[e] = qp0[d_lat + e];
        ql1[e] = (valid_q > 1) ? qp1[d_lat + e] : 0.0f;
    }
    const float qpe0_0 = qp0[d_pe + 0], qpe0_1 = qp0[d_pe + 1];
    const float qpe1_0 = (valid_q > 1) ? qp1[d_pe + 0] : 0.0f;
    const float qpe1_1 = (valid_q > 1) ? qp1[d_pe + 1] : 0.0f;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float o0[16], o1[16];
    #pragma unroll
    for (int e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
    }

    const int end0 = pos0 + t0;
    const int last_end = pos0 + t0 + valid_q - 1;

    for (int t = 0; t <= last_end; ++t) {
        const __half* kt = k_cache + size_t(t) * 576;
        const __half2* klat2 = reinterpret_cast<const __half2*>(kt + d_lat);
        float kv16[16];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float2 f = __half22float2(klat2[p]);
            kv16[2 * p] = f.x;
            kv16[2 * p + 1] = f.y;
        }
        const float2 kpe = __half22float2(*reinterpret_cast<const __half2*>(kt + d_pe));

        if (t <= end0) {
            float dot = fmaf(qpe0_1, kpe.y, qpe0_0 * kpe.x);
            #pragma unroll
            for (int e = 0; e < 16; ++e) dot = fmaf(ql0[e], kv16[e], dot);
            const float sc = s_wave_sum(dot) * scale;
            const float nm = fmaxf(m0, sc);
            const float alpha = (m0 == -INFINITY) ? 0.0f : expf(m0 - nm);
            const float p = expf(sc - nm);
            #pragma unroll
            for (int e = 0; e < 16; ++e) o0[e] = fmaf(p, kv16[e], o0[e] * alpha);
            l0 = l0 * alpha + p;
            m0 = nm;
        }
        if (valid_q > 1 && t <= end0 + 1) {
            float dot = fmaf(qpe1_1, kpe.y, qpe1_0 * kpe.x);
            #pragma unroll
            for (int e = 0; e < 16; ++e) dot = fmaf(ql1[e], kv16[e], dot);
            const float sc = s_wave_sum(dot) * scale;
            const float nm = fmaxf(m1, sc);
            const float alpha = (m1 == -INFINITY) ? 0.0f : expf(m1 - nm);
            const float p = expf(sc - nm);
            #pragma unroll
            for (int e = 0; e < 16; ++e) o1[e] = fmaf(p, kv16[e], o1[e] * alpha);
            l1 = l1 * alpha + p;
            m1 = nm;
        }
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float* dst0 = out + (size_t(h) * m_tokens + (t0 + 0)) * 512 + d_lat;
    #pragma unroll
    for (int e = 0; e < 16; ++e) dst0[e] = o0[e] * inv0;

    if (valid_q > 1) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* dst1 = out + (size_t(h) * m_tokens + (t0 + 1)) * 512 + d_lat;
        #pragma unroll
        for (int e = 0; e < 16; ++e) dst1[e] = o1[e] * inv1;
    }
}

// 9c. Legacy single-launch MoE Router (retained for compatibility fallback).
extern "C" __global__ __launch_bounds__(256) void std_router_topk(
    const float* __restrict__ w_router,
    const float* __restrict__ b_router,
    const float* __restrict__ w_shared_gate,
    const float* __restrict__ x_norm,
    int* __restrict__ top_ids,
    float* __restrict__ top_w,
    int d,
    int n_expert,
    int top_k,
    int norm_topk,
    float weight_scale,
    int softmax_after_topk
) {
    __shared__ float scores[256];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = warp; e < n_expert; e += 8) {
        const float* row = w_router + size_t(e) * d;
        float acc = 0.0f;
        for (int j = lane; j < d; j += 32) {
            acc = fmaf(row[j], x_norm[j], acc);
        }
        acc = s_wave_sum(acc);
        if (lane == 0) {
            if (b_router) acc += b_router[e];
            scores[e] = acc;
        }
    }
    if (w_shared_gate && warp == 0) {
        float acc = 0.0f;
        for (int j = lane; j < d; j += 32) {
            acc = fmaf(w_shared_gate[j], x_norm[j], acc);
        }
        acc = s_wave_sum(acc);
        if (lane == 0) top_w[top_k] = 1.0f / (1.0f + expf(-acc));
    }
    __syncthreads();

    if (tid == 0) {
        if (!softmax_after_topk) {
            float m = -INFINITY;
            for (int e = 0; e < n_expert; ++e) m = fmaxf(m, scores[e]);
            float sum = 0.0f;
            for (int e = 0; e < n_expert; ++e) {
                scores[e] = expf(scores[e] - m);
                sum += scores[e];
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int e = 0; e < n_expert; ++e) scores[e] *= inv_sum;
        }

        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_v = -INFINITY;
            for (int e = 0; e < n_expert; ++e) {
                const float v = scores[e];
                if (v > best_v || (v == best_v && (best_e < 0 || e < best_e))) {
                    best_v = v;
                    best_e = e;
                }
            }
            top_ids[k] = best_e;
            top_w[k] = best_v;
            top_sum += best_v;
            if (best_e >= 0) scores[best_e] = -INFINITY;
        }
        if (softmax_after_topk) {
            float m = -INFINITY;
            for (int k = 0; k < top_k; ++k) m = fmaxf(m, top_w[k]);
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                top_w[k] = expf(top_w[k] - m);
                sum += top_w[k];
            }
            const float mult = (sum > 0.0f) ? (weight_scale / sum) : weight_scale;
            for (int k = 0; k < top_k; ++k) top_w[k] *= mult;
        } else {
            const float mult = (norm_topk && top_sum > 0.0f) ? (weight_scale / top_sum) : weight_scale;
            for (int k = 0; k < top_k; ++k) top_w[k] *= mult;
        }
    }
}

// 10a. Greedy argmax pass 1: reduce vocab logits into 256 partial choices.
extern "C" __global__ __launch_bounds__(256) void std_argmax_pass1(
    const float* __restrict__ logits,
    StdChoice* __restrict__ groups,
    int vocab
) {
    __shared__ float sh_v[8];
    __shared__ int sh_i[8];
    const int tid = threadIdx.x;
    const int stride = 256 * 256;
    float best_v = -INFINITY;
    int best_i = -1;
    for (int i = int(blockIdx.x) * 256 + tid; i < vocab; i += stride) {
        const float v = logits[i];
        if (best_i < 0 || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int oi = __shfl_xor(best_i, off, 32);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        sh_v[tid >> 5] = best_v;
        sh_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid < 8) {
        float bv = sh_v[tid];
        int bi = sh_i[tid];
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (tid == 0) groups[blockIdx.x] = StdChoice{bv, bi};
    }
}

// 10b. Greedy argmax pass 2: reduce 256 partial choices into out_id[0].
extern "C" __global__ __launch_bounds__(256) void std_argmax_pass2(
    const StdChoice* __restrict__ groups,
    int* __restrict__ out_id
) {
    __shared__ float sh_v[8];
    __shared__ int sh_i[8];
    const int tid = threadIdx.x;
    float best_v = groups[tid].value;
    int best_i = groups[tid].id;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int oi = __shfl_xor(best_i, off, 32);
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        sh_v[tid >> 5] = best_v;
        sh_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid < 8) {
        float bv = sh_v[tid];
        int bi = sh_i[tid];
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int oi = __shfl_xor(bi, off, 32);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (tid == 0) out_id[0] = bi;
    }
}

// ============================================================================
// 11. Phase 6-B Fast RDNA3/RDNA4 sudot4 (dp4a) Kernels (7 Quant Formats)
//     Formats: Q8_0(8), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14), IQ4_NL(20), IQ4_XS(23)
//     Each format is instantiated as its own lightweight __launch_bounds__(128) kernel
//     to guarantee 0 VGPR spills and 0 scratch across all 5 ISAs (including gfx1102).
// ============================================================================

template<int Fmt>
__device__ static __forceinline__ size_t fast_row_bytes(int cols);

template<> __device__ __forceinline__ size_t fast_row_bytes<8>(int cols)  { return size_t(cols >> 5) * 34; }
template<> __device__ __forceinline__ size_t fast_row_bytes<11>(int cols) { return size_t(cols >> 8) * 110; }
template<> __device__ __forceinline__ size_t fast_row_bytes<12>(int cols) { return size_t(cols >> 8) * 144; }
template<> __device__ __forceinline__ size_t fast_row_bytes<13>(int cols) { return size_t(cols >> 8) * 176; }
template<> __device__ __forceinline__ size_t fast_row_bytes<14>(int cols) { return size_t(cols >> 8) * 210; }
template<> __device__ __forceinline__ size_t fast_row_bytes<20>(int cols) { return size_t(cols >> 5) * 18; }
template<> __device__ __forceinline__ size_t fast_row_bytes<23>(int cols) { return size_t(cols >> 8) * 136; }
template<> __device__ __forceinline__ size_t fast_row_bytes<39>(int cols) { return size_t(cols >> 5) * 17; }

template<int Fmt, int Tile>
__device__ static __forceinline__ void fast_dot_row_tile(
    const uint8_t* __restrict__ row_w,
    const StdQ8Act* __restrict__ x,
    int cols,
    int nb,
    int lane,
    int valid_t,
    float* acc
) {
    #pragma unroll
    for (int t = 0; t < Tile; ++t) acc[t] = 0.0f;

    if constexpr (Fmt == 8) {
        // Q8_0 (34 B / 32)
        const int j = (lane & 3) * 2;
        for (int b = lane >> 2; b < nb; b += 8) {
            const uint8_t* blk = row_w + size_t(b) * 34;
            const float wd = s_load_f16(blk);
            const uint32_t w0 = s_load_u32(blk + 2 + 4 * j);
            const uint32_t w1 = s_load_u32(blk + 6 + 4 * j);
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < valid_t) {
                    const StdQ8Act& a = x[size_t(t) * nb + b];
                    int dot = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                    dot = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], dot, false);
                    acc[t] = fmaf(wd * a.d, float(dot), acc[t]);
                }
            }
        }
    } else if constexpr (Fmt == 12) {
        // Q4_K (144 B / 256): 1 lane = 1 nibble-pair (64 elems)
        const int nb_pairs = cols >> 6;
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const uint8_t* b = row_w + size_t(p_tot >> 2) * 144;
            const int pair = p_tot & 3;
            const float d = s_load_f16(b);
            const float dmin = s_load_f16(b + 2);
            const uint8_t* sc = b + 4;
            const int g0 = pair * 2;
            const int g1 = g0 + 1;
            const int s0 = (g0 < 4) ? int(sc[g0] & 63) : int((sc[g0 + 4] & 15) | ((sc[g0 - 4] >> 6) << 4));
            const int m0 = (g0 < 4) ? int(sc[g0 + 4] & 63) : int((sc[g0 + 4] >> 4) | ((sc[g0] >> 6) << 4));
            const int s1 = (g1 < 4) ? int(sc[g1] & 63) : int((sc[g1 + 4] & 15) | ((sc[g1 - 4] >> 6) << 4));
            const int m1 = (g1 < 4) ? int(sc[g1 + 4] & 63) : int((sc[g1 + 4] >> 4) | ((sc[g1] >> 6) << 4));
            const uint8_t* qp = b + 16 + 32 * pair;
            uint32_t q[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = s_load_u32(qp + 4 * i);
            const int blk0 = p_tot << 1;
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < valid_t) {
                    const StdQ8Act& a0 = x[size_t(t) * nb + blk0];
                    const StdQ8Act& a1 = x[size_t(t) * nb + blk0 + 1];
                    int dot0 = 0, dot1 = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot0 = __builtin_amdgcn_sudot4(true, q[i] & 0x0f0f0f0fu, true, a0.qs[i], dot0, false);
                        dot1 = __builtin_amdgcn_sudot4(true, (q[i] >> 4) & 0x0f0f0f0fu, true, a1.qs[i], dot1, false);
                    }
                    acc[t] = fmaf(d * a0.d, float(s0 * dot0), fmaf(-dmin * a0.d, float(m0 * a0.sum_qs), acc[t]));
                    acc[t] = fmaf(d * a1.d, float(s1 * dot1), fmaf(-dmin * a1.d, float(m1 * a1.sum_qs), acc[t]));
                }
            }
        }
    } else if constexpr (Fmt == 13) {
        // Q5_K (176 B / 256): 1 lane = 1 nibble-pair (64 elems)
        const int nb_pairs = cols >> 6;
        for (int p_tot = lane; p_tot < nb_pairs; p_tot += 32) {
            const uint8_t* b = row_w + size_t(p_tot >> 2) * 176;
            const int pair = p_tot & 3;
            const float d = s_load_f16(b);
            const float dmin = s_load_f16(b + 2);
            const uint8_t* sc = b + 4;
            const int g0 = pair * 2;
            const int g1 = g0 + 1;
            const int s0 = (g0 < 4) ? int(sc[g0] & 63) : int((sc[g0 + 4] & 15) | ((sc[g0 - 4] >> 6) << 4));
            const int m0 = (g0 < 4) ? int(sc[g0 + 4] & 63) : int((sc[g0 + 4] >> 4) | ((sc[g0] >> 6) << 4));
            const int s1 = (g1 < 4) ? int(sc[g1] & 63) : int((sc[g1 + 4] & 15) | ((sc[g1 - 4] >> 6) << 4));
            const int m1 = (g1 < 4) ? int(sc[g1 + 4] & 63) : int((sc[g1 + 4] >> 4) | ((sc[g1] >> 6) << 4));
            const uint8_t* qhp = b + 16;
            const uint8_t* qsp = b + 48 + 32 * pair;
            uint32_t w0[8], w1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t qh = s_load_u32(qhp + 4 * i);
                const uint32_t qs = s_load_u32(qsp + 4 * i);
                w0[i] = (qs & 0x0f0f0f0fu) | (((qh >> g0) & 0x01010101u) << 4);
                w1[i] = ((qs >> 4) & 0x0f0f0f0fu) | (((qh >> g1) & 0x01010101u) << 4);
            }
            const int blk0 = p_tot << 1;
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < valid_t) {
                    const StdQ8Act& a0 = x[size_t(t) * nb + blk0];
                    const StdQ8Act& a1 = x[size_t(t) * nb + blk0 + 1];
                    int dot0 = 0, dot1 = 0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot0 = __builtin_amdgcn_sudot4(true, w0[i], true, a0.qs[i], dot0, false);
                        dot1 = __builtin_amdgcn_sudot4(true, w1[i], true, a1.qs[i], dot1, false);
                    }
                    acc[t] = fmaf(d * a0.d, float(s0 * dot0), fmaf(-dmin * a0.d, float(m0 * a0.sum_qs), acc[t]));
                    acc[t] = fmaf(d * a1.d, float(s1 * dot1), fmaf(-dmin * a1.d, float(m1 * a1.sum_qs), acc[t]));
                }
            }
        }
    } else if constexpr (Fmt == 14) {
        // Q6_K (210 B / 256)
        const int blocks = cols >> 8;
        const int off = (lane & 3) * 2;
        const int group = (lane >> 2) & 1;
        const int half_idx = (lane >> 3) & 1;
        for (int b = lane >> 4; b < blocks; b += 2) {
            const uint8_t* blk = row_w + size_t(b) * 210;
            const float d = s_load_f16(blk + 208);
            const uint32_t lo0 = s_load_u32(blk + 64 * half_idx + 32 * group + 4 * off);
            const uint32_t lo1 = s_load_u32(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
            const uint32_t hi0 = s_load_u32(blk + 128 + 32 * half_idx + 4 * off);
            const uint32_t hi1 = s_load_u32(blk + 128 + 32 * half_idx + 4 * (off + 1));
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int g = 4 * half_idx + group + 2 * i;
                const uint32_t q0 = s_u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const uint32_t q1 = s_u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                const int sc = int(int8_t(blk[192 + 2 * g + (off >> 2)]));
                #pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (t < valid_t) {
                        const StdQ8Act& a = x[size_t(t) * nb + 8 * b + g];
                        int dot = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                        dot = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], dot, false);
                        acc[t] = fmaf(d * a.d, float(dot * sc), acc[t]);
                    }
                }
            }
        }
    } else if constexpr (Fmt == 20) {
        // IQ4_NL (18 B / 32)
        const int j = (lane & 1) * 2;
        for (int g = lane >> 1; g < nb; g += 16) {
            const uint8_t* blk = row_w + size_t(g) * 18;
            const float d = s_load_f16(blk);
            const uint32_t q0 = s_load_u32(blk + 2 + 4 * j);
            const uint32_t q1 = s_load_u32(blk + 2 + 4 * (j + 1));
            const uint32_t v0 = s_iq4_lookup(q0);
            const uint32_t v1 = s_iq4_lookup(q1);
            const uint32_t v2 = s_iq4_lookup(q0 >> 4);
            const uint32_t v3 = s_iq4_lookup(q1 >> 4);
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < valid_t) {
                    const StdQ8Act& a = x[size_t(t) * nb + g];
                    int dot = __builtin_amdgcn_sudot4(true, v0, true, a.qs[j], 0, false);
                    dot = __builtin_amdgcn_sudot4(true, v1, true, a.qs[j + 1], dot, false);
                    dot = __builtin_amdgcn_sudot4(true, v2, true, a.qs[j + 4], dot, false);
                    dot = __builtin_amdgcn_sudot4(true, v3, true, a.qs[j + 5], dot, false);
                    acc[t] = fmaf(d * a.d, float(dot), acc[t]);
                }
            }
        }
    } else if constexpr (Fmt == 23) {
        // IQ4_XS (136 B / 256)
        const int blocks = cols >> 8;
        const int g = lane & 7;
        for (int b = lane >> 3; b < blocks; b += 4) {
            const uint8_t* blk = row_w + size_t(b) * 136;
            const float d = s_load_f16(blk);
            const int sc = int((blk[4 + (g >> 1)] >> (4 * (g & 1))) & 15)
                         + 16 * int((blk[2 + (g >> 2)] >> (2 * (g & 3))) & 3) - 32;
            uint32_t v[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q = s_load_u32(blk + 8 + 16 * g + 4 * j);
                v[j] = s_iq4_lookup(q);
                v[j + 4] = s_iq4_lookup(q >> 4);
            }
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < valid_t) {
                    const StdQ8Act& a = x[size_t(t) * nb + 8 * b + g];
                    int dot = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        dot = __builtin_amdgcn_sudot4(true, v[j], true, a.qs[j], dot, false);
                    }
                    acc[t] = fmaf(d * a.d, float(dot * sc), acc[t]);
                }
            }
        }
    } else if constexpr (Fmt == 39) {
        // MXFP4 (17 B / 32): E8M0 exponent + 32 4-bit E2M1 nibbles (exact int8 kvalues_mxfp4)
        const int j = (lane & 1) * 2;
        for (int g = lane >> 1; g < nb; g += 16) {
            const uint8_t* blk = row_w + size_t(g) * 17;
            const float d = s_e8m0_to_fp32_half(blk[0]);
            const uint32_t q0 = s_load_u32(blk + 1 + 4 * j);
            const uint32_t q1 = s_load_u32(blk + 1 + 4 * (j + 1));
            const uint32_t v0 = s_mxfp4_lookup(q0);
            const uint32_t v1 = s_mxfp4_lookup(q1);
            const uint32_t v2 = s_mxfp4_lookup(q0 >> 4);
            const uint32_t v3 = s_mxfp4_lookup(q1 >> 4);
            #pragma unroll
            for (int t = 0; t < Tile; ++t) {
                if (t < valid_t) {
                    const StdQ8Act& a = x[size_t(t) * nb + g];
                    int dot = __builtin_amdgcn_sudot4(true, v0, true, a.qs[j], 0, false);
                    dot = __builtin_amdgcn_sudot4(true, v1, true, a.qs[j + 1], dot, false);
                    dot = __builtin_amdgcn_sudot4(true, v2, true, a.qs[j + 4], dot, false);
                    dot = __builtin_amdgcn_sudot4(true, v3, true, a.qs[j + 5], dot, false);
                    acc[t] = fmaf(d * a.d, float(dot), acc[t]);
                }
            }
        }
    } else if constexpr (Fmt == 11) {
        // Q3_K (110 B / 256)
        const int blocks = cols >> 8;
        const int j = (lane & 3) * 2;
        const int half_idx = (lane >> 2) & 1;
        for (int b = lane >> 3; b < blocks; b += 4) {
            const uint8_t* blk = row_w + size_t(b) * 110;
            const float d = s_load_f16(blk + 108);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int g = half_idx * 4 + i;
                const int k = 2 * g + (j >> 2);
                const int sc = int((blk[96 + (k & 7)] >> (4 * (k >> 3))) & 15)
                             + 16 * int((blk[104 + (k & 3)] >> (2 * (k >> 2))) & 3) - 32;
                const uint32_t v0 = ((s_load_u32(blk + 32 + 32 * half_idx + 4 * j) >> (2 * i)) & 0x03030303u)
                                  | (((s_load_u32(blk + 4 * j) >> g) & 0x01010101u) << 2);
                const uint32_t v1 = ((s_load_u32(blk + 32 + 32 * half_idx + 4 * (j + 1)) >> (2 * i)) & 0x03030303u)
                                  | (((s_load_u32(blk + 4 * (j + 1)) >> g) & 0x01010101u) << 2);
                #pragma unroll
                for (int t = 0; t < Tile; ++t) {
                    if (t < valid_t) {
                        const StdQ8Act& a = x[size_t(t) * nb + 8 * b + g];
                        int dot = __builtin_amdgcn_sudot4(true, v0, true, a.qs[j], 0, false);
                        dot = __builtin_amdgcn_sudot4(true, 0xfcfcfcfcu, true, a.qs[j], dot, false);
                        dot = __builtin_amdgcn_sudot4(true, v1, true, a.qs[j + 1], dot, false);
                        dot = __builtin_amdgcn_sudot4(true, 0xfcfcfcfcu, true, a.qs[j + 1], dot, false);
                        acc[t] = fmaf(d * a.d, float(dot * sc), acc[t]);
                    }
                }
            }
        }
    }
}

#define DEFINE_STD_FAST_KERNELS(NAME, FMT)                                                          \
extern "C" __global__ __launch_bounds__(128) void std_fast_proj_m1_##NAME(                          \
    const uint8_t* __restrict__ w,                                                                  \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ out,                                                                        \
    const float* __restrict__ bias,                                                                 \
    float* __restrict__ residual,                                                                   \
    int cols,                                                                                       \
    int rows                                                                                        \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int lane = threadIdx.x & 31;                                                              \
    const uint8_t* row_w = w + size_t(row) * fast_row_bytes<FMT>(cols);                             \
    float acc[1];                                                                                   \
    fast_dot_row_tile<FMT, 1>(row_w, x, cols, cols >> 5, lane, 1, acc);                             \
    float val = s_wave_sum(acc[0]);                                                                 \
    if (lane == 0) {                                                                                \
        if (bias) val += bias[row];                                                                 \
        if (residual) residual[row] += val;                                                         \
        else out[row] = val;                                                                        \
    }                                                                                               \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_proj_tile4_##NAME(                       \
    const uint8_t* __restrict__ w,                                                                  \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ out,                                                                        \
    const float* __restrict__ bias,                                                                 \
    float* __restrict__ residual,                                                                   \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int m                                                                                           \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int t0 = int(blockIdx.y) * 4;                                                             \
    const int valid_t = min(4, m - t0);                                                             \
    if (valid_t <= 0) return;                                                                       \
    const int lane = threadIdx.x & 31;                                                              \
    const int nb = cols >> 5;                                                                       \
    const uint8_t* row_w = w + size_t(row) * fast_row_bytes<FMT>(cols);                             \
    float acc[4];                                                                                   \
    fast_dot_row_tile<FMT, 4>(row_w, x + size_t(t0) * nb, cols, nb, lane, valid_t, acc);            \
    _Pragma("unroll")                                                                               \
    for (int t = 0; t < 4; ++t) {                                                                   \
        if (t < valid_t) {                                                                          \
            float val = s_wave_sum(acc[t]);                                                         \
            if (lane == 0) {                                                                        \
                if (bias) val += bias[row];                                                         \
                const size_t idx = size_t(t0 + t) * rows + row;                                     \
                if (residual) residual[idx] += val;                                                 \
                else out[idx] = val;                                                                \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_qkv_m1_##NAME(                           \
    const uint8_t* __restrict__ wq,                                                                 \
    const uint8_t* __restrict__ wk,                                                                 \
    const uint8_t* __restrict__ wv,                                                                 \
    const float* __restrict__ bq,                                                                   \
    const float* __restrict__ bk,                                                                   \
    const float* __restrict__ bv,                                                                   \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ yq,                                                                         \
    float* __restrict__ yk,                                                                         \
    float* __restrict__ yv,                                                                         \
    int cols,                                                                                       \
    int q_dim,                                                                                      \
    int kv_dim                                                                                      \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    const int total = q_dim + 2 * kv_dim;                                                           \
    if (row >= total) return;                                                                       \
    const uint8_t* w;                                                                               \
    const float* b;                                                                                 \
    float* y;                                                                                       \
    int lrow;                                                                                       \
    if (row < q_dim) {                                                                              \
        w = wq; b = bq; y = yq; lrow = row;                                                         \
    } else if (row < q_dim + kv_dim) {                                                              \
        w = wk; b = bk; y = yk; lrow = row - q_dim;                                                 \
    } else {                                                                                        \
        w = wv; b = bv; y = yv; lrow = row - q_dim - kv_dim;                                        \
    }                                                                                               \
    const int lane = threadIdx.x & 31;                                                              \
    const uint8_t* row_w = w + size_t(lrow) * fast_row_bytes<FMT>(cols);                            \
    float acc[1];                                                                                   \
    fast_dot_row_tile<FMT, 1>(row_w, x, cols, cols >> 5, lane, 1, acc);                             \
    float val = s_wave_sum(acc[0]);                                                                 \
    if (lane == 0) {                                                                                \
        if (b) val += b[lrow];                                                                      \
        y[lrow] = val;                                                                              \
    }                                                                                               \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_ffn_gu_m1_##NAME(                        \
    const uint8_t* __restrict__ wg,                                                                 \
    const uint8_t* __restrict__ wu,                                                                 \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ out_act,                                                                    \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int act_mode                                                                                    \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int lane = threadIdx.x & 31;                                                              \
    const int nb = cols >> 5;                                                                       \
    const size_t rbytes = fast_row_bytes<FMT>(cols);                                                \
    float ag[1], au[1];                                                                             \
    fast_dot_row_tile<FMT, 1>(wg + size_t(row) * rbytes, x, cols, nb, lane, 1, ag);                 \
    fast_dot_row_tile<FMT, 1>(wu + size_t(row) * rbytes, x, cols, nb, lane, 1, au);                 \
    const float vg = s_wave_sum(ag[0]);                                                             \
    const float vu = s_wave_sum(au[0]);                                                             \
    if (lane == 0) out_act[row] = s_glu_act(vg, vu, act_mode);                                      \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_moe_gu_m1_##NAME(                        \
    const uint8_t* __restrict__ wg,                                                                 \
    const uint8_t* __restrict__ wu,                                                                 \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ out_act,                                                                    \
    int cols,                                                                                       \
    int rows,                                                                                       \
    const int* __restrict__ ids,                                                                    \
    int stride_g,                                                                                   \
    int stride_u,                                                                                   \
    const float* __restrict__ b_gate,                                                               \
    const float* __restrict__ b_up,                                                                 \
    int act_mode                                                                                    \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int lane = threadIdx.x & 31;                                                              \
    const int slot = blockIdx.z;                                                                    \
    const int exp_id = ids[slot];                                                                   \
    const int nb = cols >> 5;                                                                       \
    const size_t rbytes = fast_row_bytes<FMT>(cols);                                                \
    float ag[1], au[1];                                                                             \
    fast_dot_row_tile<FMT, 1>(                                                                      \
        wg + size_t(exp_id) * size_t(stride_g) + size_t(row) * rbytes, x, cols, nb, lane, 1, ag);   \
    fast_dot_row_tile<FMT, 1>(                                                                      \
        wu + size_t(exp_id) * size_t(stride_u) + size_t(row) * rbytes, x, cols, nb, lane, 1, au);   \
    float vg = s_wave_sum(ag[0]);                                                                   \
    float vu = s_wave_sum(au[0]);                                                                   \
    if (lane == 0) {                                                                                \
        if (b_gate) vg += b_gate[size_t(exp_id) * rows + row];                                      \
        if (b_up) vu += b_up[size_t(exp_id) * rows + row];                                          \
        out_act[size_t(slot) * rows + row] = s_glu_act(vg, vu, act_mode);                           \
    }                                                                                               \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_moe_down_accum_m1_##NAME(                \
    const uint8_t* __restrict__ w,                                                                  \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ hidden,                                                                     \
    const int* __restrict__ ids,                                                                    \
    const float* __restrict__ weights,                                                              \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int stride,                                                                                     \
    int top_k,                                                                                      \
    const float* __restrict__ b_down                                                                \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int lane = threadIdx.x & 31;                                                              \
    const int nb = cols >> 5;                                                                       \
    const size_t rbytes = fast_row_bytes<FMT>(cols);                                                \
    float total = 0.0f;                                                                             \
    for (int s = 0; s < top_k; ++s) {                                                               \
        const int exp_id = ids[s];                                                                  \
        const uint8_t* row_w = w + size_t(exp_id) * size_t(stride) + size_t(row) * rbytes;          \
        float acc[1];                                                                               \
        fast_dot_row_tile<FMT, 1>(row_w, x + size_t(s) * nb, cols, nb, lane, 1, acc);               \
        float val = s_wave_sum(acc[0]);                                                             \
        if (lane == 0) {                                                                            \
            if (b_down) val += b_down[size_t(exp_id) * rows + row];                                 \
            total = fmaf(weights[s], val, total);                                                   \
        }                                                                                           \
    }                                                                                               \
    if (lane == 0) hidden[row] += total;                                                            \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_batched_proj_m1_##NAME(                  \
    const uint8_t* __restrict__ w,                                                                  \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ out,                                                                        \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int w_stride,                                                                                   \
    int out_stride                                                                                  \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int lane = threadIdx.x & 31;                                                              \
    const int h = blockIdx.z;                                                                       \
    const int nb = cols >> 5;                                                                       \
    const uint8_t* row_w = w + size_t(h) * size_t(w_stride) + size_t(row) * fast_row_bytes<FMT>(cols); \
    float acc[1];                                                                                   \
    fast_dot_row_tile<FMT, 1>(row_w, x + size_t(h) * nb, cols, nb, lane, 1, acc);                   \
    const float val = s_wave_sum(acc[0]);                                                           \
    if (lane == 0) out[size_t(h) * size_t(out_stride) + row] = val;                                 \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_batched_proj_tile4_##NAME(               \
    const uint8_t* __restrict__ w,                                                                  \
    const StdQ8Act* __restrict__ x,                                                                 \
    float* __restrict__ out,                                                                        \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int m,                                                                                          \
    int w_stride,                                                                                   \
    int out_h_stride,                                                                               \
    int out_t_stride                                                                                \
) {                                                                                                 \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const int t0 = int(blockIdx.y) * 4;                                                             \
    const int valid_t = min(4, m - t0);                                                             \
    if (valid_t <= 0) return;                                                                       \
    const int lane = threadIdx.x & 31;                                                              \
    const int h = blockIdx.z;                                                                       \
    const int nb = cols >> 5;                                                                       \
    const uint8_t* row_w = w + size_t(h) * size_t(w_stride) + size_t(row) * fast_row_bytes<FMT>(cols); \
    float acc[4];                                                                                   \
    fast_dot_row_tile<FMT, 4>(row_w, x + (size_t(h) * size_t(m) + t0) * nb, cols, nb, lane, valid_t, acc); \
    _Pragma("unroll")                                                                               \
    for (int t = 0; t < 4; ++t) {                                                                   \
        if (t < valid_t) {                                                                          \
            const float val = s_wave_sum(acc[t]);                                                   \
            if (lane == 0) {                                                                        \
                out[size_t(h) * size_t(out_h_stride) + size_t(t0 + t) * size_t(out_t_stride) + row] = val; \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_moe_grouped_gu_##NAME(                   \
    const uint8_t* __restrict__ wg,                                                                 \
    const uint8_t* __restrict__ wu,                                                                 \
    const StdQ8Act* __restrict__ grouped_q8,                                                        \
    float* __restrict__ out_act,                                                                    \
    const StdMoeTask* __restrict__ tasks,                                                           \
    const int* __restrict__ n_tasks,                                                                \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int stride_g,                                                                                   \
    int stride_u,                                                                                   \
    const float* __restrict__ b_gate,                                                               \
    const float* __restrict__ b_up,                                                                 \
    int act_mode                                                                                    \
) {                                                                                                 \
    if (int(blockIdx.y) >= *n_tasks) return;                                                        \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const StdMoeTask task = tasks[blockIdx.y];                                                      \
    const int valid_t = task.count;                                                                 \
    const int exp_id = task.exp_id;                                                                 \
    const int lane = threadIdx.x & 31;                                                              \
    const int nb = cols >> 5;                                                                       \
    const size_t rbytes = fast_row_bytes<FMT>(cols);                                                \
    const StdQ8Act* x_in = grouped_q8 + size_t(task.start) * nb;                                    \
    float ag[4], au[4];                                                                             \
    fast_dot_row_tile<FMT, 4>(wg + size_t(exp_id) * size_t(stride_g) + size_t(row) * rbytes, x_in, cols, nb, lane, valid_t, ag); \
    fast_dot_row_tile<FMT, 4>(wu + size_t(exp_id) * size_t(stride_u) + size_t(row) * rbytes, x_in, cols, nb, lane, valid_t, au); \
    _Pragma("unroll")                                                                               \
    for (int t = 0; t < 4; ++t) {                                                                   \
        if (t < valid_t) {                                                                          \
            float vg = s_wave_sum(ag[t]);                                                           \
            float vu = s_wave_sum(au[t]);                                                           \
            if (lane == 0) {                                                                        \
                if (b_gate) vg += b_gate[size_t(exp_id) * rows + row];                              \
                if (b_up) vu += b_up[size_t(exp_id) * rows + row];                                  \
                out_act[size_t(task.start + t) * rows + row] = s_glu_act(vg, vu, act_mode);         \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
}                                                                                                   \
                                                                                                    \
extern "C" __global__ __launch_bounds__(128) void std_fast_moe_grouped_down_##NAME(                 \
    const uint8_t* __restrict__ wd,                                                                 \
    const StdQ8Act* __restrict__ grouped_act_q8,                                                    \
    float* __restrict__ out_down,                                                                   \
    const StdMoeTask* __restrict__ tasks,                                                           \
    const int* __restrict__ n_tasks,                                                                \
    int cols,                                                                                       \
    int rows,                                                                                       \
    int stride_d                                                                                    \
) {                                                                                                 \
    if (int(blockIdx.y) >= *n_tasks) return;                                                        \
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);                                       \
    if (row >= rows) return;                                                                        \
    const StdMoeTask task = tasks[blockIdx.y];                                                      \
    const int valid_t = task.count;                                                                 \
    const int exp_id = task.exp_id;                                                                 \
    const int lane = threadIdx.x & 31;                                                              \
    const int nb = cols >> 5;                                                                       \
    const size_t rbytes = fast_row_bytes<FMT>(cols);                                                \
    const StdQ8Act* x_in = grouped_act_q8 + size_t(task.start) * nb;                                \
    float acc[4];                                                                                   \
    fast_dot_row_tile<FMT, 4>(wd + size_t(exp_id) * size_t(stride_d) + size_t(row) * rbytes, x_in, cols, nb, lane, valid_t, acc); \
    _Pragma("unroll")                                                                               \
    for (int t = 0; t < 4; ++t) {                                                                   \
        if (t < valid_t) {                                                                          \
            const float val = s_wave_sum(acc[t]);                                                   \
            if (lane == 0) {                                                                        \
                out_down[size_t(task.start + t) * rows + row] = val;                                \
            }                                                                                       \
        }                                                                                           \
    }                                                                                               \
}

DEFINE_STD_FAST_KERNELS(q8_0,   8)
DEFINE_STD_FAST_KERNELS(q3_k,   11)
DEFINE_STD_FAST_KERNELS(q4_k,   12)
DEFINE_STD_FAST_KERNELS(q5_k,   13)
DEFINE_STD_FAST_KERNELS(q6_k,   14)
DEFINE_STD_FAST_KERNELS(iq4_nl, 20)
DEFINE_STD_FAST_KERNELS(iq4_xs, 23)
DEFINE_STD_FAST_KERNELS(mxfp4,  39)

#undef DEFINE_STD_FAST_KERNELS
