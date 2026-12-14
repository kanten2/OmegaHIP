#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "attention_exp.h"

struct SeedCopyEntry {
    const float* src_k;
    float* dst_k;
    const float* src_v;
    float* dst_v;
    const float* src_o;
    float* dst_o;
    const float* src_f;
    float* dst_f;
    int kv_cols;
    int o_cols;
    int f_cols;
    int pad;
};
static_assert(sizeof(SeedCopyEntry) == 80, "SeedCopyEntry layout mismatch");

// Copies the 3 seed rows (len-3 .. len-1) across all 48 visits' 4 history planes in one launch.
// Grid: (visits, 3, 1), Block: (256, 1, 1).
extern "C" __global__ void verify_stage_seeds(const SeedCopyEntry* __restrict__ entries,
                                              const int* __restrict__ d_base,
                                              int ring_rows) {
    const int visit = blockIdx.x;
    const int r = blockIdx.y;
    const int len = d_base[0];
    const int src_pos = len - 3 + r;
    const int ring_pos = src_pos % ring_rows;
    const SeedCopyEntry e = entries[visit];
    const float4* sk = reinterpret_cast<const float4*>(e.src_k + size_t(src_pos) * e.kv_cols);
    float4* dk = reinterpret_cast<float4*>(e.dst_k + size_t(r) * e.kv_cols);
    const float4* sv = reinterpret_cast<const float4*>(e.src_v + size_t(src_pos) * e.kv_cols);
    float4* dv = reinterpret_cast<float4*>(e.dst_v + size_t(r) * e.kv_cols);
    const int kv4 = e.kv_cols >> 2;
    for (int i = threadIdx.x; i < kv4; i += blockDim.x) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
    const float4* so = reinterpret_cast<const float4*>(e.src_o + size_t(ring_pos) * e.o_cols);
    float4* do_ = reinterpret_cast<float4*>(e.dst_o + size_t(r) * e.o_cols);
    const int o4 = e.o_cols >> 2;
    for (int i = threadIdx.x; i < o4; i += blockDim.x) {
        do_[i] = so[i];
    }
    const float4* sf = reinterpret_cast<const float4*>(e.src_f + size_t(ring_pos) * e.f_cols);
    float4* df = reinterpret_cast<float4*>(e.dst_f + size_t(r) * e.f_cols);
    const int f4 = e.f_cols >> 2;
    for (int i = threadIdx.x; i < f4; i += blockDim.x) {
        df[i] = sf[i];
    }
}

// Bit-exact copy of decode_batch_qk reading base == prefix_end from device memory (d_base[0]).
extern "C" __global__ void verify_batch_qk_param(const float* prefix, const float* committed,
                                                 const float* suffix, const float* queries, float* output,
                                                 const int* d_base, int capacity, int prefix_stride,
                                                 int committed_stride, int suffix_stride,
                                                 int heads_per_kv, int channels, int tokens, int window) {
    constexpr int tile = 32;
    const int base = d_base[0];
    const int prefix_end = base;
    const int head = blockIdx.y;
    const int first = max(0, base + 1 - window) + blockIdx.x * tile;
    if (first >= base + tokens) return;
    const int channel_offset = (head / heads_per_kv) * channels;
    extern __shared__ float keys[];
    for (int i = threadIdx.x; i < tile * channels; i += blockDim.x) {
        const int c = i % channels;
        const int col = i / channels;
        const int p = first + col;
        float x = 0.f;
        if (p < prefix_end) x = prefix[size_t(p) * prefix_stride + channel_offset + c];
        else if (p < base) x = committed[size_t(p % capacity) * committed_stride + channel_offset + c];
        else if (p < base + tokens) x = suffix[size_t(p - base) * suffix_stride + channel_offset + c];
        keys[c * (tile + 1) + col] = x;
    }
    __syncthreads();
    for (int job = threadIdx.x; job < tokens * tile; job += blockDim.x) {
        const int t = job / tile, col = job % tile, pos = first + col;
        const int end = base + t + 1, n = min(window, end);
        if (pos < end - n || pos >= end) continue;
        const float* q = queries + (size_t(t) * gridDim.y + head) * channels;
        float sum = 0.f;
        for (int c = 0; c < channels; ++c)
            sum = __fadd_rn(sum, __fmul_rn(q[c], keys[c * (tile + 1) + col]));
        const int rising = min(t, max(0, window - base - 1));
        const size_t preceding = size_t(rising) * (base + 1) + rising * (rising - 1) / 2
                               + size_t(t - rising) * window;
        output[preceding * gridDim.y + size_t(head) * n + pos - (end - n)] = sum;
    }
}

// Bit-exact copy of decode_batch_probabilities reading base == prefix_end from d_base[0].
extern "C" __global__ void verify_batch_probabilities_param(const float* raw,
    const float* table, const float* params, float* output,
    int extent, const int* d_base, int window, float scale, int relative_width) {
    const int first = d_base[0] + 1;
    const int head = blockIdx.x, token = blockIdx.y, heads = gridDim.x, lane = threadIdx.x;
    const int end = first + token, n = min(end, window);
    const int rising = min(token, max(0, window - first));
    const int preceding = rising * first + rising * (rising - 1) / 2 + (token - rising) * window;
    const float* scores = raw + preceding * heads + head * n;
    const float* token_params = params + size_t(token) * heads * (relative_width + 1);
    extern __shared__ float row[];
    __shared__ float maxima[128], maximum, denominator;
    float m = 0.f;
    for (int j = lane; j < n; j += blockDim.x) {
        int distance = n - 1 - j;
        float relative = 0.f;
        if (distance < extent) {
            for (int k = 0; k < relative_width; ++k)
                relative = __fadd_rn(relative, __fmul_rn(token_params[head * relative_width + k], table[distance * relative_width + k]));
        }
        float bias = __fadd_rn(relative, -token_params[relative_width * heads + head]);
        row[j] = __fadd_rn(__fmul_rn(scores[j], scale), bias);
        m = fmaxf(m, row[j]);
    }
    maxima[lane] = m;
    __syncthreads();
    if (lane == 0) {
        for (int i = 1; i < blockDim.x; ++i) m = fmaxf(m, maxima[i]);
        maximum = m;
        row[n] = 0.f;
    }
    __syncthreads();
    for (int j = lane; j <= n; j += blockDim.x) row[j] = softmax_exp(row[j] - maximum);
    __syncthreads();
    if (lane == 0) {
        float sum = 0.f;
        for (int j = 0; j <= n; ++j) sum = __fadd_rn(sum, row[j]);
        denominator = sum;
    }
    __syncthreads();
    for (int j = lane; j < n; j += blockDim.x)
        row[j] = __half2float(__float2half_rn(__fdiv_rn(row[j], denominator)));
    for (int j = lane; j < n; j += blockDim.x)
        output[preceding * heads + head * n + j] = row[j];
}

// Bit-exact copy of decode_batch_weighted_value reading prefix_end = d_base[0], first = prefix_end + 1.
extern "C" __global__ void verify_batch_weighted_value_param(const float* probs,
        const float* prefix, const float* committed, const float* suffix, float* output,
        const int* d_base, int window, int capacity, int prefix_stride,
        int committed_stride, int suffix_stride, int channels, int group_size) {
    const int prefix_end = d_base[0];
    const int first = prefix_end + 1;
    const int head = blockIdx.x, token = blockIdx.y, heads = gridDim.x;
    const int c = blockIdx.z * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int end = first + token, n = min(end, window), begin = end - n;
    const int rising = min(token, max(0, window - first));
    const int preceding = rising * first + rising * (rising - 1) / 2 + (token - rising) * window;
    const float* row = probs + preceding * heads + head * n;
    const int offset = (head / group_size) * channels + c;
    float sum = 0.f;
    for (int pos = begin; pos < end;) {
        const float* src;
        int stride, limit;
        if (pos < prefix_end) {
            stride = prefix_stride;
            src = prefix + size_t(pos) * stride;
            limit = min(end, prefix_end);
        } else if (pos < first - 1) {
            stride = committed_stride;
            const int slot = pos % capacity;
            src = committed + size_t(slot) * stride;
            limit = min(min(end, first - 1), pos + capacity - slot);
        } else {
            stride = suffix_stride;
            src = suffix + size_t(pos - (first - 1)) * stride;
            limit = end;
        }
        src += offset;
        #pragma unroll 8
        for (int j = 0; j < limit - pos; ++j) {
            const float term = __half2float(__float2half_rn(row[pos - begin + j] * src[size_t(j) * stride]));
            sum = __fadd_rn(sum, term);
        }
        pos = limit;
    }
    output[(token * heads + head) * channels + c] = sum;
}
