#include <hip/hip_runtime.h>

// The scales buffer holds gate, down, and routing coefficients in slot order.
extern "C" __global__ void mix_expert_batch(const float *rows, const float *scales, float *ring) {
    const unsigned token = blockIdx.y;
    const unsigned slots = gridDim.y * 8;
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    for (unsigned expert = 0; expert < 8; ++expert) {
        const unsigned slot = token * 8 + expert;
        sum += (rows[slot * 2304 + col] * scales[slots + slot]) * scales[2 * slots + slot];
    }
    ring[token * 2304 + col] = sum;
}
