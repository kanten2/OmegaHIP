#include "decode_step.h"
#include <hip/hip_runtime.h>

// Each workgroup reuses 32 key rows across the queries in this chunk.
extern "C" __global__ void inkling_qk_batch(const float* keys, const float* queries,
    float* output, int stride, int first_end, int window, int tokens DYNAMIC_STEP) {
#ifdef INKLING_GRAPH_STEP
    first_end = step->end;
    if (blockIdx.x * 32 >= min(first_end, window)) return;
#endif
    __shared__ float key_tile[128][33];
    const int lane = threadIdx.x;
    const int head = blockIdx.y;
    const int heads = gridDim.y;
    const int first_key = max(0, first_end - window) + blockIdx.x * 32;
    const int last_end = first_end + tokens - 1;
    for (int i = lane; i < 32 * 128; i += blockDim.x) {
        const int pos = first_key + i / 128;
        const int ch = i % 128;
        key_tile[ch][i / 128] = pos < last_end ? keys[pos * stride + head / 3 * 128 + ch] : 0.f;
    }
    __syncthreads();
    for (int job = lane; job < tokens * 32; job += blockDim.x) {
        const int t = job / 32, col = job % 32;
        const int end = first_end + t;
        const int n = min(end, window);
        const int pos = first_key + col;
        if (pos < end - n || pos >= end) continue;
        const float* q = queries + (t * heads + head) * 128;
        float sum = 0.f;
        for (int ch = 0; ch < 128; ++ch)
            sum = __fadd_rn(sum, __fmul_rn(q[ch], key_tile[ch][col]));
        int preceding = 0;
        for (int j = 0; j < t; ++j) preceding += min(first_end + j, window);
        output[preceding * heads + head * n + pos - (end - n)] = sum;
    }
}
