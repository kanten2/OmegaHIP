#include <hip/hip_runtime.h>

// Each thread owns one column of all three cached rows (newest first).
// Only the first visit of a generation reads the chronological host seed.
extern "C" __global__ void decode_post_o_history(const float *current, const float *seed,
        float *history, const float *weight, const float *residual, float *stream, int count, int width) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const float x = current[col];
    float sum = __fadd_rn(0.f, __fmul_rn(x, weight[col*4 + 3]));
    float previous[3];
    for (int i = 0; i < count; ++i) {
        previous[i] = seed ? seed[(count-1-i)*width + col] : history[i*width + col];
        sum = __fadd_rn(sum, __fmul_rn(previous[i], weight[col*4 + 2-i]));
    }
    const float convolved = __fmul_rn(__fadd_rn(x, sum), 0.4472135901451111f);
    stream[col] = residual ? __fadd_rn(convolved, residual[col]) : convolved;
    if (count >= 2) history[2*width + col] = previous[1];
    if (count >= 1) history[width + col] = previous[0];
    history[col] = x;
}
