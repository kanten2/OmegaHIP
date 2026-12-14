#define INKLING_SEGMENTED_VALUE
#define INKLING_STORE_PROBABILITIES
#define decode_batch_value decode_batch_probabilities
#include "bias_softmax_value.hip"

// Each wave reads a contiguous slice of channels. Unroll independent loads
// across positions while accumulating the rounded products in token order.
extern "C" __global__ void decode_batch_weighted_value(const float *probs,
        const float *prefix, const float *committed, const float *suffix, float *output,
        int first, int window, int prefix_end, int capacity, int prefix_stride,
        int committed_stride, int suffix_stride, int channels, int group_size) {
    const int head = blockIdx.x, token = blockIdx.y, heads = gridDim.x;
    const int c = blockIdx.z * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int end = first + token, n = min(end, window), begin = end - n;
    const int rising = min(token, max(0, window - first));
    const int preceding = rising * first + rising * (rising - 1) / 2 + (token - rising) * window;
    const float *row = probs + preceding * heads + head * n;
    const int offset = (head / group_size) * channels + c;
    float sum = 0.f;
    for (int pos = begin; pos < end;) {
        const float *src;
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
        for (int j = 0; j < limit-pos; ++j) {
            const float term = __half2float(__float2half_rn(row[pos-begin+j] * src[size_t(j)*stride]));
            sum = __fadd_rn(sum, term);
        }
        pos = limit;
    }
    output[(token * heads + head) * channels + c] = sum;
}
