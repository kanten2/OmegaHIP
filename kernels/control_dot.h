#pragma once
// One wave32 per output row: mirror ggml Haswell's four AVX accumulators
// and its two horizontal adds so model scores can be compared bit-for-bit.
__device__ static float row_dot(const float *w, const float *x, int cols, int lane) {
    float sum = 0.f;
    for (int i = lane; i < cols; i += 32) sum = fmaf(w[i], x[i], sum);
    for (int delta = 16; delta >= 4; delta /= 2) sum += __shfl_xor(sum, delta, 32);
    sum += __shfl_xor(sum, 1, 32);
    return sum + __shfl_xor(sum, 2, 32);
}

