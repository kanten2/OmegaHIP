#include "q8_dot.h"

static __device__ unsigned packed_codes(const Q8Block &block, int lane) {
    unsigned word;
    __builtin_memcpy(&word, block.codes + 4 * lane, sizeof(word));
    return word;
}

// Each workgroup projects eight rows from each matrix for up to sixteen inputs.
extern "C" __global__ void inkling_q_gate_tile16(
        const Q8Block *gate, const Q8Block *query, const Q8Block *inputs,
        float *output, int blocks, int gate_rows, int query_rows, int tokens) {
    constexpr int tile = 16;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= gate_rows) return; // dispatch requires matching matrix heights
    const int lane = threadIdx.x % 8, first = blockIdx.y * tile;
    float g[tile] = {}, q[tile] = {};
    for (int b=0; b<blocks; ++b) {
        const size_t idx = size_t(row)*blocks+b;
        unsigned gw=packed_codes(gate[idx],lane), qw=packed_codes(query[idx],lane);
        float gs=__half2float(gate[idx].scale), qs=__half2float(query[idx].scale);
        #pragma unroll
        for (int t=0; t<tile; ++t) {
            if (first+t >= tokens) continue;
            const Q8Block &x=inputs[size_t(first+t)*blocks+b];
            unsigned v=packed_codes(x,lane);
            int gd=__builtin_amdgcn_sudot4(true,gw,true,v,0,false);
            int qd=__builtin_amdgcn_sudot4(true,qw,true,v,0,false);
            float xs=__half2float(x.scale);
            g[t]=fmaf(gs*xs,float(gd),g[t]);
            q[t]=fmaf(qs*xs,float(qd),q[t]);
        }
    }
    #pragma unroll
    for (int t=0;t<tile;++t) {
        if (first+t>=tokens) continue;
        float gv=reduce(g[t]), qv=reduce(q[t]);
        if (!lane) {
            float *dst=output+size_t(first+t)*(gate_rows+query_rows);
            dst[row]=gv;
            dst[gate_rows+row]=qv;
        }
    }
}
