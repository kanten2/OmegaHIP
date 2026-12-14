#include <hip/hip_runtime.h>
#include "reference_tanh.h"

// Four adjacent lanes handle one output row. The four partial sums in each
// lane reproduce the wave32 XOR reductions at distances 16, 8 and 4.
__device__ static float dot64(const float *weights, const float *input, int lane) {
    float pair[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = lane + 4*i;
        pair[i] = fmaf(weights[col + 32], input[col + 32],
                       fmaf(weights[col], input[col], 0.f));
    }
    const float low = (pair[0]+pair[4]) + (pair[2]+pair[6]);
    const float high = (pair[1]+pair[5]) + (pair[3]+pair[7]);
    float sum = low + high;
    sum += __shfl_xor(sum, 1, 4);
    return sum + __shfl_xor(sum, 2, 4);
}

extern "C" __global__ void decode_gain4(const float *gain, const float *forget,
        const float *input, const float *states, const float *messages, float *out) {
    const int row = blockIdx.x * 32 + threadIdx.x / 4;
    const int lane = threadIdx.x % 4;
    const float a = dot64(gain + 64*row, input, lane);
    const float b = dot64(forget + 64*row, input, lane);
    if (lane == 0)
        out[row] = (states[row] - reference_tanh(b)*states[row]) + reference_tanh(a)*messages[row];
}
