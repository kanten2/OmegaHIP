#include "decode_step.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "attention_exp.h"

// One block normalizes one visible history row including its extra sink.
// Keep the denominator and the channel sums in chronological order.
#ifdef INKLING_SEGMENTED_VALUE
extern "C" __global__ void decode_batch_value(const float* raw,
    const float* table, const float* params, const float* prefix, const float* committed,
    const float* suffix, float* output, int extent, int first, int window,
    int prefix_end, int capacity, int prefix_stride, int committed_stride, int suffix_stride,
    int channels, int group_size, float scale, int relative_width) {
#else
extern "C" __global__ void inkling_bias_softmax_value(const float* raw,
    const float* table, const float* params, const float* values, float* output,
    int extent, int first, int window, int stride, int channels, int group_size, float scale DYNAMIC_STEP) {
    constexpr int relative_width = 16;
#endif
#ifdef INKLING_GRAPH_STEP
    first=step->end;
#endif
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
#ifdef INKLING_STORE_PROBABILITIES
    for (int j = lane; j < n; j += blockDim.x)
        output[preceding * heads + head * n + j] = row[j];
#else
    __syncthreads();
    for (int c = lane; c < channels; c += blockDim.x) {
        float sum = 0.f;
#ifdef INKLING_SEGMENTED_VALUE
        const int base = first - 1, offset = (head / group_size) * channels + c;
        int pos = end - n;
        while (pos < end) {
            const float *source;
            int span, stride;
            if (pos < prefix_end) {
                stride = prefix_stride;
                source = prefix + size_t(pos) * stride;
                span = min(end, prefix_end) - pos;
            } else if (pos < base) {
                stride = committed_stride;
                const int slot = pos % capacity;
                source = committed + size_t(slot) * stride;
                span = min(min(end, base) - pos, capacity - slot);
            } else {
                stride = suffix_stride;
                source = suffix + size_t(pos - base) * stride;
                span = end - pos;
            }
            for (int j = 0; j < span; ++j)
                sum = __fadd_rn(sum, __half2float(__float2half_rn(row[pos - (end - n) + j] * source[size_t(j)*stride + offset])));
            pos += span;
        }
#else
        const float* v = values + (end - n) * stride + (head / group_size) * channels + c;
        for (int j = 0; j < n; ++j)
            sum = __fadd_rn(sum, __half2float(__float2half_rn(row[j] * v[j * stride])));
#endif
        output[(token * heads + head) * channels + c] = sum;
    }
#endif
}
