#include <hip/hip_runtime.h>

// Each work item owns one dot product. Match the CPU's FP32 channel order.
extern "C" __global__ void inkling_qk_scores(const float* keys, const float* queries,
                                             float* scores, int key_stride, int count) {
    const unsigned pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count) return;
    const unsigned head = blockIdx.y;
    const float* k = keys + pos * key_stride + (head / 3) * 128;
    const float* q = queries + head * 128;
    float score = 0.f;
    for (int channel = 0; channel < 128; ++channel)
        score = __fadd_rn(score, __fmul_rn(q[channel], k[channel]));
    scores[head * count + pos] = score;
}
