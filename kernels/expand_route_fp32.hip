#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// A block converts a tile once, then supplies the eight selected expert slots.
extern "C" __global__ void expand_route_fp32(const float *tokens, __half *slots, int cols) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    if (col >= cols) return;
    const __half value = __float2half_rn(tokens[token * cols + col]);
    for (int i = 0; i < 8; ++i) slots[(token * 8 + i) * cols + col] = value;
}
