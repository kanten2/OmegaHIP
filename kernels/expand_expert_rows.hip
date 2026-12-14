#include <hip/hip_runtime.h>

// Preserve the expert GEMV ABI while sending one FP16 row per token over PCIe.
extern "C" __global__ void expand_expert_rows(const unsigned short *tokens,
                                               unsigned short *slots, int cols) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int slot = blockIdx.y;
    if (col < cols) slots[slot * cols + col] = tokens[(slot / 8) * cols + col];
}
