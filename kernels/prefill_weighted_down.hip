#include "fp16_dot.cuh"
#include "nvfp4_hip.h"
#include <hip/hip_fp16.h>

using namespace rdna_nvfp4;

// Each block computes one output row for one token. Each half-wave projects
// one of its eight selected experts; the final sum follows their routing order.
extern "C" __global__ void inkling_prefill_weighted_down(
    const nvfp4_matrix *bank, const uint16_t *inputs, const float *router,
    float *out, int cols) {
    const int expert = threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    const int slot = blockIdx.y * 8 + expert;
    const auto matrix = bank[slot];
    const auto *x = inputs + size_t(slot) * cols;
    const int groups = cols / 16;
    float acc = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const size_t index = size_t(blockIdx.x) * groups + g;
        const auto *block = matrix.data + index / 4 * 36;
        const auto *p = block + 4 + index % 4 * 8;
        const Word a = load_word(p), b = load_word(p + 4);
        const auto *v = x + g * 16;
        float dot = dot_four(a, load_word(v), load_word(v + 2), 0.f);
        dot = dot_four(b, load_word(v + 4), load_word(v + 6), dot);
        dot = dot_four(a >> 4, load_word(v + 8), load_word(v + 10), dot);
        dot = dot_four(b >> 4, load_word(v + 12), load_word(v + 14), dot);
        const unsigned scale = block[index % 4];
        const float d = scale == 127 ? 0.f :
            __half2float(__ushort_as_half(uint16_t(scale << 7))) * 256.f;
        acc = fmaf(dot, d, acc);
    }
    for (int offset = 1; offset < 16; offset *= 2)
        acc += __shfl_xor(acc, offset, 16);
    __shared__ float partial[8];
    if (lane == 0)
        partial[expert] = (acc * matrix.scale) * router[slot];
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.f;
        for (int i = 0; i < 8; ++i)
            sum += partial[i];
        out[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = sum;
    }
}
