#include "q8_dot.h"

// Keep the eight-lane reduction and K-block FMA order identical for both tiles.
#ifdef INKLING_O_TILE32
constexpr int token_tile = 32;
#define O_KERNEL inkling_resident_o_tile32
#else
constexpr int token_tile = 16;
#define O_KERNEL inkling_resident_o_tile16
#endif
extern "C" __global__ void O_KERNEL(
        const Q8Block *weights, const Q8Block *input, float *output,
        int blocks, int rows, int tokens) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    if (row>=rows) return;
    const int first=token_tile*blockIdx.y, lane=threadIdx.x%8;
    float accum[token_tile]={};
    for (int block=0;block<blocks;++block) {
        const Q8Block &w=weights[size_t(row)*blocks+block];
        unsigned weight;
        __builtin_memcpy(&weight,w.codes+4*lane,sizeof(weight));
        float scale=__half2float(w.scale);
        #pragma unroll
        for (int t=0;t<token_tile;++t) {
            if (first+t>=tokens) continue;
            const Q8Block &x=input[size_t(first+t)*blocks+block];
            unsigned values;
            __builtin_memcpy(&values,x.codes+4*lane,sizeof(values));
            int dot=__builtin_amdgcn_sudot4(true,weight,true,values,0,false);
            accum[t]=fmaf(scale*__half2float(x.scale),float(dot),accum[t]);
        }
    }
    #pragma unroll
    for (int t=0;t<token_tile;++t) {
        if (first+t>=tokens) continue;
        float value=reduce(accum[t]);
        if (!lane) output[size_t(first+t)*rows+row]=value;
    }
}
