#include "fp16_dot.cuh"
#include "nvfp4_hip.h"
#include "reference_situ.h"

using namespace rdna_nvfp4;

// Width-1 NVFP4 Gate+Up+SiTU consuming the already-computed FP16 normalized row
// via uint4 loads (0 FP32->FP16 conversions) with 8 waves/WG (half the WGs).
// Grid: (rows / 8, 8), Block: (256, 1), LDS: columns * 2 bytes (4608 B).
extern "C" __global__ __launch_bounds__(256) void d2_nvfp4_gate_situ_half(
    const nvfp4_matrix* __restrict__ experts,
    const unsigned short* __restrict__ half_input,
    const float* __restrict__ scales,
    __half* __restrict__ hidden,
    int columns,
    int rows
) {
    extern __shared__ unsigned cache[];
    auto* x = reinterpret_cast<uint16_t*>(cache);
    auto* dst4 = reinterpret_cast<uint4*>(cache);
    const auto* src4 = reinterpret_cast<const uint4*>(half_input);
    const int n_vec = columns / 8;
    for (int i = threadIdx.x; i < n_vec; i += 256) dst4[i] = src4[i];
    __syncthreads();

    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 15;
    const int slot = blockIdx.y;
    const auto w = experts[slot];
    const int groups = columns / 16;
    const size_t first = size_t(row + ((threadIdx.x & 31) >= 16 ? rows : 0)) * w.row_step * groups;
    float acc = 0.f;
    for (int g = lane; g < groups; g += 16) {
        const size_t index = first + g;
        const auto* block = w.data + (index / 4) * 36;
        const auto* p = block + 4 + (index % 4) * 8;
        Word a = load_word(p), b = load_word(p + 4);
        const auto* v = x + g * 16;
        float dot = dot_four(a, load_word(v), load_word(v + 2), 0.f);
        dot = dot_four(b, load_word(v + 4), load_word(v + 6), dot);
        dot = dot_four(a >> 4, load_word(v + 8), load_word(v + 10), dot);
        dot = dot_four(b >> 4, load_word(v + 12), load_word(v + 14), dot);
        unsigned scale = block[index % 4];
        float d = scale == 127 ? 0.f : __half2float(__ushort_as_half(uint16_t(scale << 7))) * 256.f;
        acc = fmaf(dot, d, acc);
    }
    for (int delta = 1; delta < 16; delta <<= 1) acc += __shfl_xor(acc, delta, 16);
    float value = (acc * w.scale) * scales[slot];
    float up = __shfl_xor(value, 16, 32);
    if ((threadIdx.x & 31) == 0)
        hidden[size_t(slot) * rows + row] = __float2half_rn(reference_situ(value, up));
}
