#include "moe_route.hip"

extern "C" __global__ void route_q5(const float *scores, const float *bias,
        const float *gs, const float *ds, int *ids, float *scales) {
    __shared__ unsigned keys[128];
    __shared__ int top[8];
    rank_experts(scores, bias, keys, top);
    int slot=threadIdx.x;
    if (slot >= 8) return;
    float sum=0;
    for (int j=0; j<8; ++j) sum += scores[top[j]];
    int id=top[slot];
    ids[slot]=id;
    scales[slot]=gs ? gs[id] : 1.f;
    scales[8+slot]=ds ? ds[id] : 1.f;
    scales[16+slot]=scores[id]/sum*8.f;
}

extern "C" __global__ void mix_q8(const float *expert_rows, const float *scales, float *out) {
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col >= 2304) return;
    float sum=0;
    for (int i=0; i<8; ++i)
        sum += (expert_rows[i*2304+col] * scales[8+i]) * scales[16+i];
    out[col]=sum;
}
