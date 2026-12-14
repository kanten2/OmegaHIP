#include "q8_dot.h"

extern "C" __global__ void inkling_attention_q_gate(
    const Q8Block *gate, const Q8Block *query, const Q8Block *input,
    float *output, int blocks, int gate_rows, int query_rows) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= gate_rows && row >= query_rows) return;
    const int lane = threadIdx.x % 8;
    const int token = blockIdx.y;
    float g = 0, q = 0;
    for (int b = 0; b < blocks; ++b) {
        const auto &x = input[token * blocks + b];
        int codes[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) codes[k] = x.codes[lane * 4 + k];
        const auto index = size_t(row) * blocks + b;
        if (row < gate_rows) g = accumulate(gate[index], lane, codes, __half2float(x.scale), g);
        if (row < query_rows) q = accumulate(query[index], lane, codes, __half2float(x.scale), q);
    }
    g = reduce(g);
    q = reduce(q);
    if (lane == 0) {
        auto *dst = output + size_t(token) * (gate_rows + query_rows);
        if (row < gate_rows) dst[row] = g;
        if (row < query_rows) dst[gate_rows + row] = q;
    }
}
