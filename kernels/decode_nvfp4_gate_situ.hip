#include "fp16_dot.cuh"
#include "nvfp4_hip.h"
#include "reference_situ.h"

using namespace rdna_nvfp4;

// Both half-waves project the same output column for a selected expert.
// The activation row is converted once per block and shared by Gate and Up.
extern "C" __global__ void decode_nvfp4_gate_situ(const nvfp4_matrix *experts,
        const float *input, const float *scales, __half *hidden, int columns, int rows) {
    extern __shared__ unsigned cache[];
    auto *x = reinterpret_cast<uint16_t *>(cache);
    for (int i = threadIdx.x; i < columns; i += blockDim.x)
        x[i] = __half_as_ushort(__float2half_rn(input[i]));
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 16;
    const int slot = blockIdx.y;
    const auto w = experts[slot];
    const int groups = columns / 16;
    size_t first = size_t(row + (threadIdx.x % 32 >= 16 ? rows : 0)) * w.row_step * groups;
    float acc = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const size_t index = first + g;
        const auto *block = w.data + (index / 4) * 36;
        const auto *p = block + 4 + (index % 4) * 8;
        Word a = load_word(p), b = load_word(p + 4);
        const auto *v = x + g * 16;
        float dot = dot_four(a, load_word(v), load_word(v+2), 0.f);
        dot = dot_four(b, load_word(v+4), load_word(v+6), dot);
        dot = dot_four(a>>4, load_word(v+8), load_word(v+10), dot);
        dot = dot_four(b>>4, load_word(v+12), load_word(v+14), dot);
        unsigned scale = block[index % 4];
        float d = scale == 127 ? 0.f : __half2float(__ushort_as_half(uint16_t(scale << 7))) * 256.f;
        acc = fmaf(dot,d,acc);
    }
    for (int delta=1; delta<16; delta*=2) acc += __shfl_xor(acc,delta,16);
    float value = (acc * w.scale) * scales[slot];
    float up = __shfl_xor(value,16,32);
    if (threadIdx.x % 32 == 0)
        hidden[size_t(slot)*rows+row] = __float2half_rn(reference_situ(value,up));
}
