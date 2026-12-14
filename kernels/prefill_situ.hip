#include "reference_situ.h"

extern "C" __global__ void inkling_prefill_situ(const float *raw, const float *scales,
    __half *hidden, int cols) {
    const int slot = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const float *pair = raw + slot * (2 * cols) + col;
    const float g = pair[0] * scales[slot], u = pair[cols] * scales[slot];
    hidden[slot * cols + col] = __float2half_rn(reference_situ(g,u));
}
