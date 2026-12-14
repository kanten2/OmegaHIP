#include "q8_dot.h"
#include "reference_tanh.h"

struct Choice { float value; int id; };
__device__ static Choice best(Choice a, Choice b) {
    // Invalid logits take priority so the host can reject the step.
    if (isnan(a.value)) return a;
    if (isnan(b.value)) return b;
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}

extern "C" __global__ void vocab_rows(const Q8Block *weights, const Q8Block *input,
        int blocks, int rows, Choice *groups, float *logits) {
    const int lane = threadIdx.x % 8;
    const int local = threadIdx.x / 8;
    const int row = blockIdx.x * 32 + local;
    float sum = 0;
    if (row < rows) {
        const auto *w = weights + size_t(row) * blocks;
        for (int b = 0; b < blocks; ++b) {
            int codes[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) codes[k] = input[b].codes[lane * 4 + k];
            sum = accumulate(w[b], lane, codes, __half2float(input[b].scale), sum);
        }
        sum = reduce(sum);
    }
    __shared__ Choice candidates[32];
    if (lane == 0) {
        const float score = row < rows ? 30.f * reference_tanh(sum * (1.f / 30.f)) : -INFINITY;
        if (logits && row < rows) logits[row] = score;
        candidates[local] = {score, row};
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        Choice winner = candidates[0];
        for (int j = 1; j < 32; ++j) winner = best(winner, candidates[j]);
        groups[blockIdx.x] = winner;
    }
}

extern "C" __global__ void vocab_select(const Choice *groups, int count, int *result) {
    groups += size_t(blockIdx.x) * count;
    result += blockIdx.x;
    Choice winner = {-INFINITY, 0x7fffffff};
    for (int i = threadIdx.x; i < count; i += blockDim.x) winner = best(winner, groups[i]);
    __shared__ Choice candidates[256];
    candidates[threadIdx.x] = winner;
    __syncthreads();
    for (int d = 128; d; d /= 2) {
        if (threadIdx.x < d) candidates[threadIdx.x] = best(candidates[threadIdx.x], candidates[threadIdx.x+d]);
        __syncthreads();
    }
    if (!threadIdx.x) *result = isnan(candidates[0].value) ? -1 : candidates[0].id;
}

// One vocabulary row per grid.y. Partition the row before the final
// reduction so even LastArgmax can distribute reads across the device.
extern "C" __global__ void vocab_batch_groups(const float *scores, int width, Choice *groups) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ Choice tile[256];
    tile[threadIdx.x] = id < width ? Choice{scores[size_t(blockIdx.y) * width + id], id}
                                   : Choice{-INFINITY, 0x7fffffff};
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) tile[threadIdx.x] = best(tile[threadIdx.x], tile[threadIdx.x + stride]);
        __syncthreads();
    }
    if (!threadIdx.x) groups[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = tile[0];
}
