#include <hip/hip_runtime.h>

// Positions [0, prefix_end), [prefix_end, base), and [base, base+tokens)
// may have distinct owners and strides. Committed slots use absolute position
// modulo capacity. The caller guarantees that the visible interval is retained.
extern "C" __global__ void decode_batch_qk(const float *prefix, const float *committed,
        const float *suffix, const float *queries, float *output,
        int prefix_end, int base, int capacity, int prefix_stride, int committed_stride,
        int suffix_stride, int heads_per_kv, int channels, int tokens, int window) {
    constexpr int tile = 32;
    const int head = blockIdx.y;
    const int first = max(0, base + 1 - window) + blockIdx.x * tile;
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
        const float *q = queries + (size_t(t) * gridDim.y + head) * channels;
        float sum = 0.f;
        for (int c = 0; c < channels; ++c)
            sum = __fadd_rn(sum, __fmul_rn(q[c], keys[c * (tile + 1) + col]));
        const int rising = min(t, max(0, window - base - 1));
        const size_t preceding = size_t(rising) * (base + 1) + rising * (rising - 1) / 2
                               + size_t(t - rising) * window;
        output[preceding * gridDim.y + size_t(head) * n + pos - (end - n)] = sum;
    }
}
