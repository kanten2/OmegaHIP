#include <hip/hip_runtime.h>

// raw holds chronological candidate rows. next names the slot after the
// newest committed row; it may differ from the absolute token position.
extern "C" __global__ void decode_batch_layer_conv(const float *raw, const float *ring,
        const float *weight, const float *residual, float *out, int width,
        int count, int next, int capacity) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const int token = blockIdx.y;
    const int i = token * width + col;
    const float x = raw[i];
    float sum = __fadd_rn(0.f, __fmul_rn(x, weight[4*col+3]));
    for (int lag = 1; lag <= min(3, count + token); ++lag) {
        const float prior = lag <= token ? raw[i - lag * width] :
            ring[((capacity + next + token - lag) % capacity) * width + col];
        sum = __fadd_rn(sum, __fmul_rn(prior, weight[4*col+3-lag]));
    }
    const float value = __fmul_rn(__fadd_rn(x, sum), 0.4472135901451111f);
    out[i] = residual ? __fadd_rn(residual[i], value) : value;
}
