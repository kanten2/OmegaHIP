#include "decode_step.h"
#include <hip/hip_runtime.h>

// QK rows are packed by token, then head, then visible history position.
extern "C" __global__ void inkling_attention_score_bias(float* scores, const float* table,
    const float* params, int extent, int first_end, int window, float scale DYNAMIC_STEP) {
#ifdef INKLING_GRAPH_STEP
    first_end = step->end;
#endif
    const int t = blockIdx.z, head = blockIdx.y, heads = gridDim.y;
    const int n = min(first_end + t, window);
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const float* token = params + t * heads * 17;
    const int distance = n - 1 - j;
    float relative = 0.f;
    if (distance < extent) {
        for (int k = 0; k < 16; ++k)
            relative = __fadd_rn(relative, __fmul_rn(token[head * 16 + k], table[distance * 16 + k]));
    }
    int preceding = 0;
    for (int i = 0; i < t; ++i) preceding += min(first_end + i, window);
    const int index = preceding * heads + head * n + j;
    const float bias = __fadd_rn(relative, -token[16 * heads + head]);
    scores[index] = __fadd_rn(__fmul_rn(scores[index], scale), bias);
}
