#include "q8_dot.h"

// A wave owns a row. Four groups of eight lanes load consecutive Q8_0
// blocks, then replay their four FMAs in the reference block order.
__device__ static float wave_row(const Q8Block *weight, const Q8Block *input, int blocks) {
    const int lane = threadIdx.x % 32;
    const int part = lane / 8;
    float sum = 0.f;
    for (int base = 0; base < blocks; base += 4) {
        int b = base + part;
        int dot = 0;
        float scale = 0.f;
        if (b < blocks) {
            scale = __half2float(weight[b].scale) * __half2float(input[b].scale);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = (lane % 8) * 4 + k;
                dot += int(weight[b].codes[c]) * int(input[b].codes[c]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int source = j * 8 + lane % 8;
            int product = __shfl(dot, source, 32);
            float factor = __shfl(scale, source, 32);
            if (base + j < blocks) sum = fmaf(factor, float(product), sum);
        }
    }
    return reduce(sum);
}

extern "C" __global__ void decode_q8_rows(const Q8Block *first, const Q8Block *second,
        const Q8Block *input, float *out, int blocks, int first_rows, int second_rows) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= first_rows + second_rows) return;
    const Q8Block *weight = row < first_rows ? first + size_t(row) * blocks
                                              : second + size_t(row - first_rows) * blocks;
    float value = wave_row(weight, input, blocks);
    if (threadIdx.x % 32 == 0) out[row] = value;
}

extern "C" __global__ void decode_expert_q8_rows(const Q8Block *bank, const char *packed,
        const int *ids, float *out, int rows, int blocks, int pitch) {
    int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    int slot = blockIdx.y;
    const Q8Block *weight = bank + (size_t(ids[slot]) * rows + row) * blocks;
    const auto *input = reinterpret_cast<const Q8Block *>(packed + size_t(slot) * pitch);
    float value = wave_row(weight, input, blocks);
    if (threadIdx.x % 32 == 0) out[size_t(slot) * rows + row] = value;
}
