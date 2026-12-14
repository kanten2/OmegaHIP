#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// One group of eight lanes reproduces the eight accumulators of the AVX2 dot.
extern "C" __global__ void expert_q5_gate(const unsigned char *bank, const unsigned char *inputs,
        const int *expert_ids, float *output, int rows, int blocks, int input_stride) {
    const int slot = blockIdx.y;
    const int row = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (row >= rows) return;
    const int lane = threadIdx.x % 8;
    const auto *w = bank + (size_t(expert_ids[slot]) * rows + row) * blocks * 176;
    const auto *x = inputs + size_t(slot / 8) * input_stride;
    float acc = 0, correction = 0;
    for (int b = 0; b < blocks; ++b, w += 176, x += 292) {
        const float scale = *reinterpret_cast<const float *>(x);
        const auto *sc = w + 4;
        const auto *qs = reinterpret_cast<const signed char *>(x + 4);
        const auto *sums = reinterpret_cast<const short *>(x + 260);
        int dot = 0;
        for (int g = 0; g < 8; ++g) {
            int d = g < 4 ? sc[g] & 63 : (sc[4+g] & 15) | ((sc[g-4] >> 6) << 4);
            int partial = 0;
            for (int j = 4*lane; j < 4*lane+4; ++j) {
                int low = (w[48 + (g/2)*32 + j] >> (4*(g%2))) & 15;
                int high = (w[16+j] >> g) & 1;
                partial += (low + 16*high) * qs[32*g+j];
            }
            dot += d * partial;
        }
        int m = lane < 4 ? sc[4+lane] & 63 : (sc[4+lane] >> 4) | ((sc[lane] >> 6) << 4);
        int min_sum = m * (sums[2*lane] + sums[2*lane+1]);
        for (int stride = 4; stride; stride /= 2) min_sum += __shfl_xor(min_sum,stride,8);
        auto *factors = reinterpret_cast<const __half *>(w);
        acc = fmaf(scale * __half2float(factors[0]), float(dot), acc);
        correction = fmaf(-scale * __half2float(factors[1]), float(min_sum), correction);
    }
    for (int stride = 4; stride; stride /= 2) acc += __shfl_xor(acc,stride,8);
    if (lane == 0) output[size_t(slot)*rows+row] = acc + correction;
}
