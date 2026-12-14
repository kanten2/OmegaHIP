#include "q8_dot.h"

// Each routed slot consumes its own SiTU activation and selected Down matrix.
extern "C" __global__ void expert_q8_down(const Q8Block *bank, const char *packed,
        const int *ids, float *output, int rows, int blocks, int pitch) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= rows) return;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x % 8;
    const auto *x = reinterpret_cast<const Q8Block *>(packed + size_t(slot) * pitch);
    const auto *w = bank + (size_t(ids[slot]) * rows + row) * blocks;
    float acc = 0;
    for (int b = 0; b < blocks; ++b) {
        int codes[4];
        #pragma unroll
        for (int k=0; k<4; ++k) codes[k] = x[b].codes[lane*4+k];
        acc = accumulate(w[b], lane, codes, __half2float(x[b].scale), acc);
    }
    acc = reduce(acc);
    if (lane == 0) output[size_t(slot)*rows+row] = acc;
}
