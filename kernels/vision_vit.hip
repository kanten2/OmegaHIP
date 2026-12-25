#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ float load_weight(const uint16_t* w, size_t idx, int is_bf16) {
    if (is_bf16) return bf16_to_f32(w[idx]);
    return __half2float(reinterpret_cast<const __half*>(w)[idx]);
}

static __device__ __forceinline__ float wave_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float wave_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// 1. LayerNorm: y[r, c] = (x[r, c] - mean) * rsqrt(var + eps) * w[c] + b[c]
// Grid: (rows, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void vit_layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int dim,
    float eps
) {
    __shared__ float s_sum[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;

    float sum = 0.0f;
    for (int c = tid; c < dim; c += 256) sum += xr[c];
    sum = wave_sum(sum);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_sum[0] = t / (float)dim;
    }
    __syncthreads();
    const float mean = s_sum[0];

    float var = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        float d = xr[c] - mean;
        var += d * d;
    }
    var = wave_sum(var);
    if (lane == 0) s_sum[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_sum[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    for (int c = tid; c < dim; c += 256) {
        float v = (xr[c] - mean) * inv * w[c];
        if (b) v += b[c];
        yr[c] = v;
    }
}

// 2. Tiled GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] + (res ? res[M, N] : 0)
// W is F16 (is_bf16=0) or BF16 (is_bf16=1), stored row-major [N, K].
// Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
extern "C" __global__ __launch_bounds__(256) void vit_gemm_f16_f32(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int N, int K,
    int is_bf16
) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int ka = k0 + tx;
        sA[ty][tx] = (row < M && ka < K) ? x[(size_t)row * K + ka] : 0.0f;
        const int kb = k0 + ty;
        sB[ty][tx] = (col < N && kb < K) ? load_weight(w, (size_t)col * K + kb, is_bf16) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            acc = fmaf(sA[ty][k], sB[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias) acc += bias[col];
        if (res) acc += res[(size_t)row * N + col];
        y[(size_t)row * N + col] = acc;
    }
}

// 3. GELU (tanh approximation matching ggml FFN_GELU) in-place
// Grid: (ceil(total/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void vit_gelu_f32(
    float* __restrict__ x,
    int total
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        const float v = x[i];
        const float c = 0.7978845608028654f; // sqrt(2/pi)
        x[i] = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
    }
}

// 4. Qwen3-VL 2D Vision M-RoPE on packed QKV [n_pos, 3 * n_embd]
// Applies 2D RoPE to Q (offset 0) and K (offset n_embd) in-place.
// Grid: (n_head, n_pos, 1), Block: (64, 1, 1) (supports d_head <= 128; half = d_head/2 <= 64)
extern "C" __global__ __launch_bounds__(64) void vit_rope_2d_qkv_f32(
    float* __restrict__ qkv,
    const int* __restrict__ pos_yx, // [2 * n_pos]: py = pos_yx[2*p], px = pos_yx[2*p + 1]
    int n_pos,
    int n_head,
    int d_head,
    float freq_base
) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int i = threadIdx.x; // 0 .. d_head/2 - 1
    const int half = d_head >> 1;
    const int quarter = d_head >> 2;
    if (i >= half) return;

    const int py = pos_yx[2 * p];
    const int px = pos_yx[2 * p + 1];
    const int sect = i / quarter; // 0 -> py, 1 -> px
    const int local = i - sect * quarter;
    const float coord = (sect == 0) ? (float)py : (float)px;
    const float theta = coord * powf(freq_base, -2.0f * (float)local / (float)half);
    const float cs = cosf(theta);
    const float sn = sinf(theta);

    const int n_embd = n_head * d_head;
    float* q = qkv + ((size_t)p * 3 * n_embd) + (size_t)h * d_head;
    float* k = q + n_embd;

    const float q0 = q[i], q1 = q[i + half];
    q[i]        = q0 * cs - q1 * sn;
    q[i + half] = q0 * sn + q1 * cs;

    const float k0 = k[i], k1 = k[i + half];
    k[i]        = k0 * cs - k1 * sn;
    k[i + half] = k0 * sn + k1 * cs;
}

// 5. Bidirectional Full Self-Attention on packed QKV [n_pos, 3 * n_embd] -> out [n_pos, n_embd]
// Grid: (n_head, n_pos, 1), Block: (128, 1, 1) (supports d_head <= 128)
extern "C" __global__ __launch_bounds__(128) void vit_full_attn_f32(
    const float* __restrict__ qkv,
    float* __restrict__ out,
    int n_pos,
    int n_head,
    int d_head,
    float scale
) {
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    const int h = blockIdx.x;
    const int qp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_embd = n_head * d_head;
    const size_t stride = (size_t)3 * n_embd;

    if (tid < d_head) {
        s_q[tid] = qkv[(size_t)qp * stride + (size_t)h * d_head + tid];
    }
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int kp = 0; kp < n_pos; kp++) {
        const float* k_ptr = qkv + (size_t)kp * stride + n_embd + (size_t)h * d_head;
        const float* v_ptr = k_ptr + n_embd;
        float dot = (tid < d_head) ? (s_q[tid] * k_ptr[tid]) : 0.0f;
        dot = wave_sum(dot);
        if (lane == 0) s_dot[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 4) ? s_dot[lane] : 0.0f;
            t = wave_sum(t);
            if (lane == 0) s_dot[0] = t * scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float beta = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        if (tid < d_head) {
            acc = acc * alpha + beta * v_ptr[tid];
        }
        m_max = new_max;
    }

    if (tid < d_head) {
        out[(size_t)qp * n_embd + (size_t)h * d_head + tid] = acc / l_sum;
    }
}

// 6. LLM-side 3D Interleaved M-RoPE + QK-RMSNorm + FP16 KV store for Qwen3.5/3.6/3.8 Vision chunks.
// Sections: [11 (T), 11 (H), 10 (W)] interleaved across 32 pairs (rope_dim = 64).
// Grid: (n_head + n_head_kv, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void qwen_gqa_qknorm_mrope_kv(
    const float* __restrict__ qg_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const int* __restrict__ pos_3d,  // [4 * M]: [kv_pos, t, h, w] per token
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
    const int kv_pos = pos_3d[4 * token + 0];
    const int pos_t  = pos_3d[4 * token + 1];
    const int pos_h  = pos_3d[4 * token + 2];
    const int pos_w  = pos_3d[4 * token + 3];

    const bool is_q = (idx < n_head);
    float raw_val;
    if (is_q) {
        const float* qg_head = qg_in + ((size_t)token * n_head + idx) * 512;
        raw_val = qg_head[d];
        gate_out[((size_t)token * n_head + idx) * 256 + d] = qg_head[256 + d];
    } else {
        const int kv_h = idx - n_head;
        raw_val = k_in[((size_t)token * n_head_kv + kv_h) * 256 + d];
        const float vv = v_in[((size_t)token * n_head_kv + kv_h) * 256 + d];
        v_cache[((size_t)kv_pos * n_head_kv + kv_h) * 256 + d] = __float2half(vv);
    }

    float sq = wave_sum(raw_val * raw_val);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? warp_sq[lane] : 0.0f;
        tot = wave_sum(tot);
        if (lane == 0) warp_sq[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();

    const float nw = is_q ? q_norm_w[d] : k_norm_w[d];
    vec[d] = (raw_val * warp_sq[0]) * nw;
    __syncthreads();

    const int half_rope = rope_dim >> 1; // 32
    float out_val = vec[d];
    if (d < rope_dim) {
        const int pair = (d < half_rope) ? d : (d - half_rope);
        // Interleaved M-RoPE [11, 11, 10]: pair % 3 == 1 -> H, pair % 3 == 2 && pair < 30 -> W, else T
        const int mpos = (pair % 3 == 1) ? pos_h : ((pair % 3 == 2 && pair < 30) ? pos_w : pos_t);
        const float theta = (float)mpos * powf(freq_base, -2.0f * (float)pair / (float)rope_dim);
        const float c = cosf(theta);
        const float s = sinf(theta);
        if (d < half_rope) out_val = vec[d] * c - vec[d + half_rope] * s;
        else               out_val = vec[pair] * s + vec[d] * c;
    }

    if (is_q) {
        q_out[((size_t)token * n_head + idx) * 256 + d] = out_val;
    } else {
        const int kv_h = idx - n_head;
        k_cache[((size_t)kv_pos * n_head_kv + kv_h) * 256 + d] = __float2half(out_val);
    }
}

// 7. Tiled GEMM for F32 weights (e.g. Inkling 2 Mini v.patch_embd.weight [1200, 1024]):
// Y[M, N] = X[M, K] @ W[N, K]^T + (bias ? bias[N] : 0) + (res ? res[M, N] : 0)
// Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
extern "C" __global__ __launch_bounds__(256) void vit_gemm_f32_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int ka = k0 + tx;
        sA[ty][tx] = (row < M && ka < K) ? x[(size_t)row * K + ka] : 0.0f;
        const int kb = k0 + ty;
        sB[ty][tx] = (col < N && kb < K) ? w[(size_t)col * K + kb] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            acc = fmaf(sA[ty][k], sB[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias) acc += bias[col];
        if (res) acc += res[(size_t)row * N + col];
        y[(size_t)row * N + col] = acc;
    }
}

// 8. Tiled GEMM for GGUF Q8_0 weights (K % 32 == 0) with optional bias, LayerScale (ls), and residual:
// Y[M, N] = (X[M, K] @ dequant(W[N, K])^T + bias) * (ls ? ls[N] : 1) + (res ? res[M, N] : 0)
// Grid: (ceil(N/16), ceil(M/16), 1), Block: (16, 16, 1)
extern "C" __global__ __launch_bounds__(256) void vit_gemm_q8_0_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ float sA[16][33];
    __shared__ float sB[32][17];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * 16 + ty;
    const int col = blockIdx.x * 16 + tx;
    const int col_b = blockIdx.x * 16 + ty;
    const int blocks_per_row = K >> 5;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (row < M) {
            const float* xr = x + (size_t)row * K + k0;
            sA[ty][tx]      = xr[tx];
            sA[ty][tx + 16] = xr[tx + 16];
        } else {
            sA[ty][tx]      = 0.0f;
            sA[ty][tx + 16] = 0.0f;
        }
        if (col_b < N) {
            const uint8_t* blk = w + ((size_t)col_b * blocks_per_row + (k0 >> 5)) * 34;
            const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            sB[tx][ty]      = d * (float)qs[tx];
            sB[tx + 16][ty] = d * (float)qs[tx + 16];
        } else {
            sB[tx][ty]      = 0.0f;
            sB[tx + 16][ty] = 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; k++) {
            acc = fmaf(sA[ty][k], sB[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        if (bias) acc += bias[col];
        if (ls)   acc *= ls[col];
        if (res)  acc += res[(size_t)row * N + col];
        y[(size_t)row * N + col] = acc;
    }
}

// 9. Exact erf GELU (matching ggml FFN_GELU_ERF) in-place
// Grid: (ceil(total/256), 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void vit_gelu_erf_f32(
    float* __restrict__ x,
    int total
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

// 10. Inkling 2 Mini 2D Interleaved RoPE (ggml mode=0, interleave_freq=false) on separate Q, K [n_pos, n_embd].
// First half [0, d_head/2) uses pos_w, second half [d_head/2, d_head) uses pos_h.
// Grid: (n_head, n_pos, 1), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void vit_rope_2d_interleaved_f32(
    float* __restrict__ q_buf,
    float* __restrict__ k_buf,
    const int* __restrict__ pos_wh, // [2 * n_pos]: pos_w = pos_wh[2*p], pos_h = pos_wh[2*p + 1]
    int n_pos,
    int n_head,
    int d_head,
    float freq_base
) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int i = threadIdx.x; // 0 .. d_head/2 - 1 (each thread handles one adjacent pair (2*i, 2*i+1))
    const int half = d_head >> 1;
    const int quarter = d_head >> 2;
    if (i >= half) return;

    const int pw = pos_wh[2 * p];
    const int ph = pos_wh[2 * p + 1];
    const bool second = (i >= quarter);
    const int local = second ? (i - quarter) : i;
    const float coord = second ? (float)ph : (float)pw;
    const float theta = coord * powf(freq_base, -2.0f * (float)local / (float)half);
    const float cs = cosf(theta);
    const float sn = sinf(theta);

    const int n_embd = n_head * d_head;
    const size_t base = (size_t)p * n_embd + (size_t)h * d_head + (size_t)(2 * i);
    const float q0 = q_buf[base], q1 = q_buf[base + 1];
    q_buf[base]     = q0 * cs - q1 * sn;
    q_buf[base + 1] = q0 * sn + q1 * cs;

    const float k0 = k_buf[base], k1 = k_buf[base + 1];
    k_buf[base]     = k0 * cs - k1 * sn;
    k_buf[base + 1] = k0 * sn + k1 * cs;
}

// 11. Bidirectional Full Self-Attention on separate Q, K, V [n_pos, n_embd] -> out [n_pos, n_embd]
// Grid: (n_head, n_pos, 1), Block: (128, 1, 1) (supports d_head <= 128)
extern "C" __global__ __launch_bounds__(128) void vit_full_attn_sep_f32(
    const float* __restrict__ q_buf,
    const float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    float* __restrict__ out,
    int n_pos,
    int n_head,
    int d_head,
    float scale
) {
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    const int h = blockIdx.x;
    const int qp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_embd = n_head * d_head;

    if (tid < d_head) {
        s_q[tid] = q_buf[(size_t)qp * n_embd + (size_t)h * d_head + tid];
    }
    __syncthreads();

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int kp = 0; kp < n_pos; kp++) {
        const size_t kv_off = (size_t)kp * n_embd + (size_t)h * d_head;
        float dot = (tid < d_head) ? (s_q[tid] * k_buf[kv_off + tid]) : 0.0f;
        dot = wave_sum(dot);
        if (lane == 0) s_dot[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 4) ? s_dot[lane] : 0.0f;
            t = wave_sum(t);
            if (lane == 0) s_dot[0] = t * scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float beta = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        if (tid < d_head) {
            acc = acc * alpha + beta * v_buf[kv_off + tid];
        }
        m_max = new_max;
    }

    if (tid < d_head) {
        out[(size_t)qp * n_embd + (size_t)h * d_head + tid] = acc / l_sum;
    }
}

// 12. Qwen4 Hyper-Connections FP32 visual embedding broadcast:
// state[stream * dim + j] = emb[j] for stream = blockIdx.y in 0..hc-1
// Grid: (ceil(dim/256), hc, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void hc_embed_f32(
    const float* __restrict__ emb,
    float* __restrict__ state,
    int dim
) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j < dim) {
        state[(size_t)blockIdx.y * dim + j] = emb[j];
    }
}

// 13. 2D Interleaved RoPE (ggml mode=0, interleave_freq=false) on packed QKV [n_pos, 3 * n_embd].
// Grid: (n_head, n_pos, 1), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void vit_rope_2d_interleaved_packed_f32(
    float* __restrict__ qkv,
    const int* __restrict__ pos_wh,
    int n_pos,
    int n_head,
    int d_head,
    float freq_base
) {
    const int h = blockIdx.x;
    const int p = blockIdx.y;
    const int i = threadIdx.x;
    const int half = d_head >> 1;
    const int quarter = d_head >> 2;
    if (i >= half) return;

    const int pw = pos_wh[2 * p];
    const int ph = pos_wh[2 * p + 1];
    const bool second = (i >= quarter);
    const int local = second ? (i - quarter) : i;
    const float coord = second ? (float)ph : (float)pw;
    const float theta = coord * powf(freq_base, -2.0f * (float)local / (float)half);
    const float cs = cosf(theta);
    const float sn = sinf(theta);

    const int n_embd = n_head * d_head;
    float* q = qkv + ((size_t)p * 3 * n_embd) + (size_t)h * d_head + (size_t)(2 * i);
    float* k = q + n_embd;

    const float q0 = q[0], q1 = q[1];
    q[0] = q0 * cs - q1 * sn;
    q[1] = q0 * sn + q1 * cs;

    const float k0 = k[0], k1 = k[1];
    k[0] = k0 * cs - k1 * sn;
    k[1] = k0 * sn + k1 * cs;
}

// 14. Bidirectional Window/Global Self-Attention (supports both packed QKV and separate Q/K/V).
// win_bounds != nullptr: [2 * n_pos] = (k_start, k_end) per query token (sparse block-diagonal window).
// win_bounds == nullptr: global attention over [0, n_pos).
// Grid: (n_head, n_pos, 1), Block: (128, 1, 1) (supports d_head <= 128)
extern "C" __global__ __launch_bounds__(128) void vit_window_attn_f32(
    const float* __restrict__ q_buf,
    const float* __restrict__ k_buf,
    const float* __restrict__ v_buf,
    const int* __restrict__ win_bounds,
    float* __restrict__ out,
    int n_pos,
    int n_head,
    int d_head,
    float scale,
    int is_packed
) {
    __shared__ float s_q[128];
    __shared__ float s_dot[4];
    const int h = blockIdx.x;
    const int qp = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_embd = n_head * d_head;
    const size_t p_stride = is_packed ? ((size_t)3 * n_embd) : (size_t)n_embd;

    if (tid < d_head) {
        s_q[tid] = q_buf[(size_t)qp * p_stride + (size_t)h * d_head + tid];
    }
    __syncthreads();

    const int k_start = win_bounds ? win_bounds[2 * qp] : 0;
    const int k_end   = win_bounds ? win_bounds[2 * qp + 1] : n_pos;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    for (int kp = k_start; kp < k_end; kp++) {
        const float* k_ptr = is_packed
            ? (q_buf + (size_t)kp * p_stride + n_embd + (size_t)h * d_head)
            : (k_buf + (size_t)kp * n_embd + (size_t)h * d_head);
        const float* v_ptr = is_packed
            ? (k_ptr + n_embd)
            : (v_buf + (size_t)kp * n_embd + (size_t)h * d_head);

        float dot = (tid < d_head) ? (s_q[tid] * k_ptr[tid]) : 0.0f;
        dot = wave_sum(dot);
        if (lane == 0) s_dot[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 4) ? s_dot[lane] : 0.0f;
            t = wave_sum(t);
            if (lane == 0) s_dot[0] = t * scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float new_max = fmaxf(m_max, score);
        const float alpha = expf(m_max - new_max);
        const float beta = expf(score - new_max);
        l_sum = l_sum * alpha + beta;
        if (tid < d_head) {
            acc = acc * alpha + beta * v_ptr[tid];
        }
        m_max = new_max;
    }

    if (tid < d_head) {
        out[(size_t)qp * n_embd + (size_t)h * d_head + tid] = acc / l_sum;
    }
}

// 15. Unweighted RMSNorm in-place for Muse Glimmer 1.5 visual embeddings (muse-glimmer.cpp:70).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void vit_rmsnorm_unweighted_f32(
    float* __restrict__ x,
    int dim,
    float eps
) {
    __shared__ float s_sum[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sq = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    sq = wave_sum(sq);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = wave_sum(t);
        if (lane == 0) s_sum[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int i = tid; i < dim; i += 256) {
        x[i] *= inv;
    }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)

using VitH = _Float16;
using VitFrag = VitH __attribute__((ext_vector_type(16)));
using VitAcc = float __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ VitH load_weight_f16(const uint16_t* w, size_t idx, int is_bf16) {
    if (is_bf16) return (VitH)bf16_to_f32(w[idx]);
    return reinterpret_cast<const VitH*>(w)[idx];
}

// 16. RDNA3 FP16 WMMA GEMM for F16/BF16 ViT weights:
// Y[M, N] = X[M, K] @ W[N, K]^T + (bias ? bias[N] : 0) + (res ? res[M, N] : 0)
// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1) [4 waves, 2x2 wave layout]
extern "C" __global__ __launch_bounds__(128) void vit_gemm_f16_wmma(
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int N, int K,
    int is_bf16
) {
    __shared__ VitH sA[64][24];
    __shared__ VitH sB[64][24];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int wy = wave >> 1;
    const int wx = wave & 1;

    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;

    VitAcc acc[2][2] = {};

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int r = idx >> 4;
            const int c = idx & 15;
            const int gm = bm + r;
            const int gk = k0 + c;
            sA[r][c] = (gm < M && gk < K) ? (VitH)x[(size_t)gm * K + gk] : (VitH)0.0f;
            const int gn = bn + r;
            sB[r][c] = (gn < N && gk < K) ? load_weight_f16(w, (size_t)gn * K + gk, is_bf16) : (VitH)0.0f;
        }
        __syncthreads();

        VitFrag fa0, fa1, fb0, fb1;
        const VitH* a0p = &sA[wy * 32 + lane16][0];
        const VitH* a1p = &sA[wy * 32 + 16 + lane16][0];
        const VitH* b0p = &sB[wx * 32 + lane16][0];
        const VitH* b1p = &sB[wx * 32 + 16 + lane16][0];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            fa0[k] = a0p[k];
            fa1[k] = a1p[k];
            fb0[k] = b0p[k];
            fb1[k] = b1p[k];
        }
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, acc[0][1]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, acc[1][1]);
        __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int m_base = bm + wy * 32 + tm * 16;
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int gn = bn + wx * 32 + tn * 16 + lane16;
            if (gn < N) {
                const float bv = bias ? bias[gn] : 0.0f;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int gm = m_base + 2 * l + half_l;
                    if (gm < M) {
                        float v = acc[tm][tn][l] + bv;
                        if (res) v += res[(size_t)gm * N + gn];
                        y[(size_t)gm * N + gn] = v;
                    }
                }
            }
        }
    }
}

// 17. RDNA3 FP16 WMMA GEMM for GGUF Q8_0 ViT weights (K % 32 == 0) with bias, LayerScale, residual:
// Y[M, N] = (X[M, K] @ dequant(W[N, K])^T + bias) * (ls ? ls[N] : 1) + (res ? res[M, N] : 0)
// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1) [4 waves, 2x2 wave layout]
extern "C" __global__ __launch_bounds__(128) void vit_gemm_q8_0_wmma(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ ls,
    const float* __restrict__ res,
    float* __restrict__ y,
    int M, int N, int K
) {
    __shared__ VitH sA[64][40];
    __shared__ VitH sB[64][40];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int wy = wave >> 1;
    const int wx = wave & 1;

    const int bm = blockIdx.y * 64;
    const int bn = blockIdx.x * 64;
    const int blocks_per_row = K >> 5;

    const int br = tid >> 1;
    const int bhalf = (tid & 1) << 4;
    const int gn_load = bn + br;

    VitAcc acc[2][2] = {};

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int idx = tid + it * 128;
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gm = bm + r;
            sA[r][c] = (gm < M) ? (VitH)x[(size_t)gm * K + k0 + c] : (VitH)0.0f;
        }
        if (gn_load < N) {
            const uint8_t* blk = w + ((size_t)gn_load * blocks_per_row + (k0 >> 5)) * 34;
            const uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            const float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2) + bhalf;
            VitH* dst = &sB[br][bhalf];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst[j] = (VitH)(d * (float)qs[j]);
            }
        } else {
            VitH* dst = &sB[br][bhalf];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                dst[j] = (VitH)0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            VitFrag fa0, fa1, fb0, fb1;
            const VitH* a0p = &sA[wy * 32 + lane16][kk];
            const VitH* a1p = &sA[wy * 32 + 16 + lane16][kk];
            const VitH* b0p = &sB[wx * 32 + lane16][kk];
            const VitH* b1p = &sB[wx * 32 + 16 + lane16][kk];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                fa0[k] = a0p[k];
                fa1[k] = a1p[k];
                fb0[k] = b0p[k];
                fb1[k] = b1p[k];
            }
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, acc[1][1]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int m_base = bm + wy * 32 + tm * 16;
        #pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int gn = bn + wx * 32 + tn * 16 + lane16;
            if (gn < N) {
                const float bv = bias ? bias[gn] : 0.0f;
                const float lsv = ls ? ls[gn] : 1.0f;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int gm = m_base + 2 * l + half_l;
                    if (gm < M) {
                        float v = (acc[tm][tn][l] + bv) * lsv;
                        if (res) v += res[(size_t)gm * N + gn];
                        y[(size_t)gm * N + gn] = v;
                    }
                }
            }
        }
    }
}

#endif // gfx1100 / gfx1101 / gfx1102
