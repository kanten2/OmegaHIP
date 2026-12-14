#include "q8_dot.h"
#include "reference_tanh.h"

// Eight lanes maintain the same partial sums as the D2 Q8 kernel.
// Four token rows in a wave read the same weight addresses at each K block.
template<bool packed_dot, bool vocabulary = false>
static __device__ void batch_rows(const Q8Block *first, const Q8Block *second,
        const Q8Block *input, float *output, int blocks, int first_rows, int second_rows,
        int tokens) {
    const int lane = threadIdx.x % 8;
    const int group = (threadIdx.x % 32) / 8;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int rows = first_rows + second_rows;
    if (row >= rows || tokens < 1 || tokens > 16) return;
    const Q8Block *weight = row < first_rows ? first + size_t(row) * blocks
                                             : second + size_t(row - first_rows) * blocks;
    float sums[4] = {};
    for (int b = 0; b < blocks; ++b) {
        const float wscale = __half2float(weight[b].scale);
        unsigned word;
        __builtin_memcpy(&word, &weight[b].codes[lane * 4], sizeof(word));
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int token = tile * 4 + group;
            if (token < tokens) {
                const Q8Block &x = input[size_t(token) * blocks + b];
                int dot = 0;
                if constexpr (packed_dot) {
                    unsigned activation;
                    __builtin_memcpy(&activation, &x.codes[lane * 4], sizeof(activation));
                    dot = __builtin_amdgcn_sudot4(true, word, true, activation, 0, false);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        dot += int(static_cast<signed char>(word >> (8 * k))) * int(x.codes[lane * 4 + k]);
                }
                sums[tile] = fmaf(wscale * __half2float(x.scale), float(dot), sums[tile]);
            }
        }
    }
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int token = tile * 4 + group;
        const float sum = reduce(sums[tile]);
        if (lane == 0 && token < tokens)
            output[size_t(token) * rows + row] = vocabulary ? 30.f * reference_tanh(sum * (1.f / 30.f)) : sum;
    }
}

extern "C" __global__ void decode_batch_q8(const Q8Block *first, const Q8Block *second,
        const Q8Block *input, float *output, int blocks, int first_rows, int second_rows, int tokens) {
    batch_rows<false>(first, second, input, output, blocks, first_rows, second_rows, tokens);
}

extern "C" __global__ void decode_batch_q8_dot4(const Q8Block *first, const Q8Block *second,
        const Q8Block *input, float *output, int blocks, int first_rows, int second_rows, int tokens) {
    batch_rows<true>(first, second, input, output, blocks, first_rows, second_rows, tokens);
}

extern "C" __global__ void decode_batch_vocab(const Q8Block *weights, const Q8Block *input,
        float *output, int blocks, int rows, int tokens) {
    batch_rows<false,true>(weights,nullptr,input,output,blocks,rows,0,tokens);
}

extern "C" __global__ void decode_batch_vocab_dot4(const Q8Block *weights, const Q8Block *input,
        float *output, int blocks, int rows, int tokens) {
    batch_rows<true,true>(weights,nullptr,input,output,blocks,rows,0,tokens);
}
