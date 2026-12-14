#include "q8_dot.h"

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using CodeFragment = signed char __attribute__((ext_vector_type(16)));
using Accumulator = float __attribute__((ext_vector_type(8)));

static __device__ HalfFragment unpack(const Q8Block *block, int half_index) {
    CodeFragment codes{};
    if (block) __builtin_memcpy(&codes, block->codes + half_index*16, sizeof(codes));
    return __builtin_convertvector(codes, HalfFragment);
}

// A wave computes 16 tokens by 16 output rows. Both matrices share the
// packed activations. Keep each Q8_0 scale outside the exact integer block dot.
extern "C" __global__ void inkling_q_gate_wmma(const Q8Block *gate, const Q8Block *query,
        const Q8Block *inputs, float *output, int blocks, int gate_rows, int query_rows, int tokens) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x*32 + (threadIdx.x/32)*16 + lane%16;
    const int first_token = blockIdx.y*16;
    const int input_token = first_token + lane%16;
    const int rows = blockIdx.z ? query_rows : gate_rows;
    const Q8Block *weights = blockIdx.z ? query : gate;
    Accumulator sum{};
    for (int b=0; b<blocks; ++b) {
        const Q8Block *w = row<rows ? weights + size_t(row)*blocks+b : nullptr;
        const Q8Block *x = input_token<tokens ? inputs + size_t(input_token)*blocks+b : nullptr;
        Accumulator dot{};
        #pragma unroll
        for (int h=0; h<2; ++h)
            dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(unpack(x,h),unpack(w,h),dot);
        const float sw = w ? __half2float(w->scale) : 0.f;
        const float sx = x ? __half2float(x->scale) : 0.f;
        #pragma unroll
        for (int i=0;i<8;++i) {
            const float scale = sw * __shfl(sx,2*i+lane/16,32);
            sum[i] = fmaf(scale,dot[i],sum[i]);
        }
    }
    if (row>=rows) return;
    for (int i=0;i<8;++i) {
        const int token = first_token+2*i+lane/16;
        if (token<tokens)
            output[size_t(token)*(gate_rows+query_rows)+(blockIdx.z ? gate_rows : 0)+row]=sum[i];
    }
}

#endif
// Eight lanes each sum four codes per Q8_0 block, matching the tile4 Q accumulation order.
extern "C" __global__ void inkling_ordered_query(const Q8Block *query, const Q8Block *inputs,
        float *output, int blocks, int gate_rows, int query_rows, int tokens) {
    constexpr int tile = 16;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= query_rows) return;
    const int lane = threadIdx.x % 8;
    const int first = blockIdx.y * tile;
    float sums[tile]{};
    for (int b=0; b<blocks; ++b) {
        const auto &w=query[size_t(row)*blocks+b];
        unsigned packed_w;
        __builtin_memcpy(&packed_w,w.codes+4*lane,sizeof(packed_w));
        #pragma unroll
        for (int t=0;t<tile;++t) {
            if (first+t>=tokens) continue;
            const auto &x=inputs[size_t(first+t)*blocks+b];
            unsigned packed_x;
            __builtin_memcpy(&packed_x,x.codes+4*lane,sizeof(packed_x));
            int dot=__builtin_amdgcn_sudot4(true,packed_w,true,packed_x,0,false);
            sums[t]=fmaf(__half2float(w.scale)*__half2float(x.scale),float(dot),sums[t]);
        }
    }
    #pragma unroll
    for (int t=0;t<tile;++t) {
        if (first+t>=tokens) continue;
        float q=reduce(sums[t]);
        if (!lane) output[size_t(first+t)*(gate_rows+query_rows)+gate_rows+row]=q;
    }
}
