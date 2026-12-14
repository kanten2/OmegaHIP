#include <hip/hip_runtime.h>

// Raw projected rows occupy alternating chunks. Keep the preceding convolution tail.
#ifndef INKLING_RING_ROWS
#define INKLING_RING_ROWS 64
#endif
extern "C" __global__ void inkling_post_o(const float *ring, const float *weight,
        const float *residual, float *stream, int first, int width) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int position = first + blockIdx.y;
    float sum = 0.f;
    for (int lag = 0; lag <= min(position, 3); ++lag) {
        const float prev = ring[((position - lag) % INKLING_RING_ROWS) * width + col];
        sum = __fadd_rn(sum, __fmul_rn(prev, weight[col * 4 + 3 - lag]));
    }
    const float x = ring[(position % INKLING_RING_ROWS) * width + col];
    const float convolved = __fmul_rn(__fadd_rn(x, sum), 0.4472135901451111f);
    const int i = blockIdx.y * width + col;
    stream[i] = residual ? __fadd_rn(convolved, residual[i]) : convolved;
}
