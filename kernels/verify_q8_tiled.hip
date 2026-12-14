#include "q8_dot.h"
#include "reference_tanh.h"

// Bit-exact double-buffered LDS-tiled Q8_0 x Q8_0 projection for M in {7, 8} tokens.
// Preserves the exact 8-lane sequential block accumulation and shfl_xor(4,2,1) reduction
// order of decode_batch_q8_dot4 while:
//  - eliminating all inner-loop branches and 64-bit input address multiplies
//  - sharing Q8_0 input (4 blocks x M tokens) across all Waves in LDS (2.3 KB)
//  - pre-converting x.scale FP16->FP32 once per block in LDS
//  - unrolling 4 blocks x RowsPerWave to keep 8x more weight loads in flight per wave.
template<int M, int Waves, int RowsPerWave, bool Vocabulary>
static __device__ __forceinline__ void batch_q8_tiled(
    const Q8Block* __restrict__ first,
    const Q8Block* __restrict__ second,
    const Q8Block* __restrict__ input,
    float* __restrict__ output,
    int blocks, int first_rows, int second_rows) {
    __shared__ float x_scale[2][M][4];
    __shared__ unsigned x_codes[2][M][4][8];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 7;
    const int group = (tid & 31) >> 3;
    const int total = first_rows + second_rows;
    const int row_base = (blockIdx.x * Waves + wave) * RowsPerWave;

    const int r0 = min(row_base, total - 1);
    const Q8Block* wbase0 = (Vocabulary || r0 < first_rows) ? first : second;
    size_t woff0 = size_t(Vocabulary || r0 < first_rows ? r0 : (r0 - first_rows)) * blocks;

    const int r1 = (RowsPerWave == 2) ? min(row_base + 1, total - 1) : r0;
    const Q8Block* wbase1 = (Vocabulary || r1 < first_rows) ? first : second;
    size_t woff1 = size_t(Vocabulary || r1 < first_rows ? r1 : (r1 - first_rows)) * blocks;

    auto load_tile = [&](int buf, int b0) {
        #pragma unroll
        for (int idx = tid; idx < M * 32; idx += Waves * 32) {
            const int tok = idx >> 5;
            const int s = (idx >> 3) & 3;
            const int l = idx & 7;
            const Q8Block& xb = input[size_t(tok) * blocks + b0 + s];
            unsigned act;
            __builtin_memcpy(&act, &xb.codes[l * 4], sizeof(act));
            x_codes[buf][tok][s][l] = act;
            if (l == 0) x_scale[buf][tok][s] = __half2float(xb.scale);
        }
    };

    load_tile(0, 0);
    __syncthreads();

    const int tok0 = group;
    const int tok1 = (M == 8) ? (4 + group) : min(4 + group, M - 1);

    float s0_0 = 0.f, s0_1 = 0.f;
    float s1_0 = 0.f, s1_1 = 0.f;

    int buf = 0;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        if (b0 + 4 < blocks) {
            load_tile(buf ^ 1, b0 + 4);
        }

        // Issue all 4 blocks' weight loads for row 0 (and row 1) in one burst.
        float ws0_0, ws0_1, ws0_2, ws0_3;
        unsigned ww0_0, ww0_1, ww0_2, ww0_3;
        {
            const Q8Block* p = wbase0 + woff0;
            ws0_0 = __half2float(p[0].scale);
            __builtin_memcpy(&ww0_0, &p[0].codes[lane * 4], sizeof(unsigned));
            ws0_1 = __half2float(p[1].scale);
            __builtin_memcpy(&ww0_1, &p[1].codes[lane * 4], sizeof(unsigned));
            ws0_2 = __half2float(p[2].scale);
            __builtin_memcpy(&ww0_2, &p[2].codes[lane * 4], sizeof(unsigned));
            ws0_3 = __half2float(p[3].scale);
            __builtin_memcpy(&ww0_3, &p[3].codes[lane * 4], sizeof(unsigned));
            woff0 += 4;
        }
        float ws1_0 = 0.f, ws1_1 = 0.f, ws1_2 = 0.f, ws1_3 = 0.f;
        unsigned ww1_0 = 0, ww1_1 = 0, ww1_2 = 0, ww1_3 = 0;
        if constexpr (RowsPerWave == 2) {
            const Q8Block* p = wbase1 + woff1;
            ws1_0 = __half2float(p[0].scale);
            __builtin_memcpy(&ww1_0, &p[0].codes[lane * 4], sizeof(unsigned));
            ws1_1 = __half2float(p[1].scale);
            __builtin_memcpy(&ww1_1, &p[1].codes[lane * 4], sizeof(unsigned));
            ws1_2 = __half2float(p[2].scale);
            __builtin_memcpy(&ww1_2, &p[2].codes[lane * 4], sizeof(unsigned));
            ws1_3 = __half2float(p[3].scale);
            __builtin_memcpy(&ww1_3, &p[3].codes[lane * 4], sizeof(unsigned));
            woff1 += 4;
        }

        // Strict sequential block order s = 0, 1, 2, 3 for bit-exact IEEE-754 sums.
        {
            const float xs0 = x_scale[buf][tok0][0], xs1 = x_scale[buf][tok1][0];
            const unsigned xc0 = x_codes[buf][tok0][0][lane], xc1 = x_codes[buf][tok1][0][lane];
            s0_0 = fmaf(ws0_0 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_0, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_0 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_0, true, xc1, 0, false)), s0_1);
            if constexpr (RowsPerWave == 2) {
                s1_0 = fmaf(ws1_0 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_0, true, xc0, 0, false)), s1_0);
                s1_1 = fmaf(ws1_0 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_0, true, xc1, 0, false)), s1_1);
            }
        }
        {
            const float xs0 = x_scale[buf][tok0][1], xs1 = x_scale[buf][tok1][1];
            const unsigned xc0 = x_codes[buf][tok0][1][lane], xc1 = x_codes[buf][tok1][1][lane];
            s0_0 = fmaf(ws0_1 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_1, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_1 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_1, true, xc1, 0, false)), s0_1);
            if constexpr (RowsPerWave == 2) {
                s1_0 = fmaf(ws1_1 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_1, true, xc0, 0, false)), s1_0);
                s1_1 = fmaf(ws1_1 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_1, true, xc1, 0, false)), s1_1);
            }
        }
        {
            const float xs0 = x_scale[buf][tok0][2], xs1 = x_scale[buf][tok1][2];
            const unsigned xc0 = x_codes[buf][tok0][2][lane], xc1 = x_codes[buf][tok1][2][lane];
            s0_0 = fmaf(ws0_2 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_2, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_2 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_2, true, xc1, 0, false)), s0_1);
            if constexpr (RowsPerWave == 2) {
                s1_0 = fmaf(ws1_2 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_2, true, xc0, 0, false)), s1_0);
                s1_1 = fmaf(ws1_2 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_2, true, xc1, 0, false)), s1_1);
            }
        }
        {
            const float xs0 = x_scale[buf][tok0][3], xs1 = x_scale[buf][tok1][3];
            const unsigned xc0 = x_codes[buf][tok0][3][lane], xc1 = x_codes[buf][tok1][3][lane];
            s0_0 = fmaf(ws0_3 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_3, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_3 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_3, true, xc1, 0, false)), s0_1);
            if constexpr (RowsPerWave == 2) {
                s1_0 = fmaf(ws1_3 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_3, true, xc0, 0, false)), s1_0);
                s1_1 = fmaf(ws1_3 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_3, true, xc1, 0, false)), s1_1);
            }
        }

        __syncthreads();
        buf ^= 1;
    }

    auto emit = [&](int row, float a0, float a1) {
        const float sum0 = reduce(a0);
        const float sum1 = reduce(a1);
        if (lane == 0 && row < total) {
            output[size_t(group) * total + row] =
                Vocabulary ? 30.f * reference_tanh(sum0 * (1.f / 30.f)) : sum0;
            if (4 + group < M) {
                output[size_t(4 + group) * total + row] =
                    Vocabulary ? 30.f * reference_tanh(sum1 * (1.f / 30.f)) : sum1;
            }
        }
    };

    emit(row_base, s0_0, s0_1);
    if constexpr (RowsPerWave == 2) {
        emit(row_base + 1, s1_0, s1_1);
    }
}

extern "C" __global__ void verify_q8_m8_w4_r1(const Q8Block* first, const Q8Block* second,
        const Q8Block* input, float* output, int blocks, int first_rows, int second_rows) {
    batch_q8_tiled<8, 4, 1, false>(first, second, input, output, blocks, first_rows, second_rows);
}
extern "C" __global__ void verify_q8_m8_w8_r1(const Q8Block* first, const Q8Block* second,
        const Q8Block* input, float* output, int blocks, int first_rows, int second_rows) {
    batch_q8_tiled<8, 8, 1, false>(first, second, input, output, blocks, first_rows, second_rows);
}
extern "C" __global__ void verify_q8_m8_w8_r2(const Q8Block* first, const Q8Block* second,
        const Q8Block* input, float* output, int blocks, int first_rows, int second_rows) {
    batch_q8_tiled<8, 8, 2, false>(first, second, input, output, blocks, first_rows, second_rows);
}
extern "C" __global__ void verify_q8_m7_w4_r1(const Q8Block* first, const Q8Block* second,
        const Q8Block* input, float* output, int blocks, int first_rows, int second_rows) {
    batch_q8_tiled<7, 4, 1, false>(first, second, input, output, blocks, first_rows, second_rows);
}
extern "C" __global__ void verify_q8_m7_w8_r1(const Q8Block* first, const Q8Block* second,
        const Q8Block* input, float* output, int blocks, int first_rows, int second_rows) {
    batch_q8_tiled<7, 8, 1, false>(first, second, input, output, blocks, first_rows, second_rows);
}
extern "C" __global__ void verify_q8_m7_w8_r2(const Q8Block* first, const Q8Block* second,
        const Q8Block* input, float* output, int blocks, int first_rows, int second_rows) {
    batch_q8_tiled<7, 8, 2, false>(first, second, input, output, blocks, first_rows, second_rows);
}
extern "C" __global__ void verify_vocab_m8_w8_r2(const Q8Block* weights, const Q8Block* input,
        float* output, int blocks, int rows) {
    batch_q8_tiled<8, 8, 2, true>(weights, nullptr, input, output, blocks, rows, 0);
}
extern "C" __global__ void verify_vocab_m7_w8_r2(const Q8Block* weights, const Q8Block* input,
        float* output, int blocks, int rows) {
    batch_q8_tiled<7, 8, 2, true>(weights, nullptr, input, output, blocks, rows, 0);
}
