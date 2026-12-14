#include "decode_step.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// A workgroup owns one query head and one token. Each lane sums one channel
// in chronological order, including the original FP16 product rounding.
extern "C" __global__ void inkling_value_batch(const float* values, const float* probs,
    float* output, int first_end, int window, int heads, int stride DYNAMIC_STEP) {
#ifdef INKLING_GRAPH_STEP
    first_end = step->end;
#endif
    int token = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    int end = first_end + token, length = min(end, window);
    int offset = head * length;
    for (int t = 0; t < token; ++t) offset += heads * min(first_end + t, window);
    __shared__ float rounded[128];
    float sum = 0.0f;
    const float* v = values + ((end - length) * stride + (head / 3) * 128 + lane);
    for (int base = 0; base < length; base += 128) {
        int count = min(128, length - base);
        if (lane < count) rounded[lane] = __half2float(__float2half_rn(probs[offset + base + lane]));
        __syncthreads();
        for (int j = 0; j < count; ++j)
            sum += __half2float(__float2half_rn(rounded[j] * v[(base + j) * stride]));
        __syncthreads();
    }
    output[(token * heads + head) * 128 + lane] = sum;
}
