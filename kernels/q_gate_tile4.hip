#include "q8_dot.h"

// Each group of eight lanes shares its two weight fragments across four tokens.
extern "C" __global__ void inkling_q_gate_tile4(
        const Q8Block *gate, const Q8Block *query, const Q8Block *input,
        float *out, int blocks, int gate_rows, int query_rows, int tokens) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= gate_rows) return; // Caller selects equal-sized matrices.
    const int lane = threadIdx.x % 8;
    const int first = blockIdx.y * 4;
    float g[4] = {}, q[4] = {};
    for (int b = 0; b < blocks; ++b) {
        const int index = row * blocks + b;
        const float gs = __half2float(gate[index].scale);
        const float qs = __half2float(query[index].scale);
        int gw[4], qw[4];
        #pragma unroll
        for (int k=0; k<4; ++k) {
            gw[k] = gate[index].codes[lane*4+k];
            qw[k] = query[index].codes[lane*4+k];
        }
        #pragma unroll
        for (int t=0; t<4; ++t) {
            if (first+t >= tokens) continue;
            const Q8Block &x = input[(first+t)*blocks+b];
            int gd=0, qd=0;
            #pragma unroll
            for (int k=0; k<4; ++k) {
                int v=x.codes[lane*4+k];
                gd+=v*gw[k];
                qd+=v*qw[k];
            }
            float xs=__half2float(x.scale);
            g[t]=fmaf(gs*xs,float(gd),g[t]);
            q[t]=fmaf(qs*xs,float(qd),q[t]);
        }
    }
    #pragma unroll
    for (int t=0; t<4; ++t) {
        if (first+t >= tokens) continue;
        float gv=reduce(g[t]), qv=reduce(q[t]);
        if (!lane) {
            float *dst=out+(first+t)*(gate_rows+query_rows);
            dst[row]=gv;
            dst[gate_rows+row]=qv;
        }
    }
}
