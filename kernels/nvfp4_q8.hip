#include <hip/hip_runtime.h>
#include <stdint.h>

// Each group of 32 activation values carries the decoded FP16 scale of Q8_1.
// The scaled sum is unused for NVFP4's signed integer dot product.
struct Q8Block {
    float scale;
    int8_t codes[32];
};

__device__ static int fp4(uint8_t code) {
    constexpr int magnitudes[] = {0, 1, 2, 3, 4, 6, 8, 12};
    return (code & 8) ? -magnitudes[code & 7] : magnitudes[code & 7];
}

__device__ static float ue4m3(uint8_t code) {
    const int exponent = (code >> 3) & 15;
    const int fraction = code & 7;
    if (code == 0x7f) return 0.0f;
    if (exponent == 0) return ldexpf(static_cast<float>(fraction), -10);
    return ldexpf(1.0f + fraction / 8.0f, exponent - 8);
}

#ifdef INKLING_HIP_MMVQ_REDUCTION
__device__ static int dot16(const uint8_t *packed, const int8_t *codes) {
    int dot = 0;
    for (int i = 0; i < 8; ++i) dot += fp4(packed[i] & 15) * codes[i] + fp4(packed[i] >> 4) * codes[i + 8];
    return dot;
}

__device__ static float partial_sum(const uint8_t *row, const Q8Block *input,
                                    uint32_t lane, uint32_t blocks) {
    // Emulate the gfx1100 MMVQ reduction with eight physical lanes per row.
    // Each owns four virtual lanes of the reference's 32-lane wave.
    float acc[4] = {};
    for (uint32_t group = 0; group < 4; ++group) {
        const uint32_t wave_lane = lane + group * 8;
        const uint32_t half = wave_lane % 2;
        const uint32_t sub = 2 * half;
        for (uint32_t block = wave_lane / 2; block < blocks; block += 16) {
            const auto *w = row + block * 36;
            const auto &x = input[2 * block + half];
            const float first = (ue4m3(w[sub]) * x.scale) * dot16(w + 4 + 8 * sub, x.codes);
            const float scale = ue4m3(w[sub + 1]) * x.scale;
            acc[group] += fmaf(scale, dot16(w + 4 + 8 * (sub + 1), x.codes + 16), first);
        }
    }
    return (acc[0] + acc[2]) + (acc[1] + acc[3]);
}
#else
__device__ static float dot4(const uint8_t *block, const Q8Block &activation,
                             int sub, int group, float sum) {
    const int offset = 4 * group;
    const uint8_t *packed = block + 4 + 8 * sub + offset % 8;
    const int8_t *codes = activation.codes + 16 * (sub % 2) + offset;
    const int shift = offset >= 8 ? 4 : 0;
    int dot = 0;
    for (int i = 0; i < 4; ++i) dot += fp4((packed[i] >> shift) & 15) * codes[i];
    return fmaf(ue4m3(block[sub]) * activation.scale, static_cast<float>(dot), sum);
}

__device__ static float partial_sum(const uint8_t *row, const Q8Block *input,
                                    uint32_t lane, uint32_t blocks) {
    // Use the eight FP32 accumulators of the host AVX2 integer dot.
    float sum = 0.0f;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint8_t *w = row + block * 36;
        sum = dot4(w, input[block * 2], lane / 4, lane % 4, sum);
        sum = dot4(w, input[block * 2 + 1], lane / 4 + 2, lane % 4, sum);
    }
    return sum;
}
#endif

extern "C" __global__ void inkling_nvfp4_q8(const uint8_t *weights, const Q8Block *input,
                                             uint32_t rows, uint32_t blocks, float *out) {
    // Four rows per wave, regardless of the accumulation order.
    const uint32_t row = 4 * blockIdx.x + threadIdx.x / 8;
    if (row >= rows) return;
    const int lane = threadIdx.x % 8;
    const uint8_t *packed_row = weights + static_cast<size_t>(row) * blocks * 36;
    float sum = partial_sum(packed_row, input, lane, blocks);
    for (int offset = 4; offset > 0; offset /= 2) sum += __shfl_xor(sum, offset, 8);
    if (lane == 0) out[row] = sum;
}

