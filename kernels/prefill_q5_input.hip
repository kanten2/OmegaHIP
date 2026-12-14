#include "moe_route.hip"

extern "C" __global__ void route_q5_batch(const float *scores, const float *bias,
        const float *gs, const float *ds, int *ids, float *scales) {
    __shared__ unsigned keys[128];
    __shared__ int top[8];
    scores += blockIdx.x * 128;
    rank_experts(scores, bias, keys, top);
    const int j = threadIdx.x;
    if (j >= 8) return;
    float sum = 0.f;
    for (int i = 0; i < 8; ++i) sum += scores[top[i]];
    const int id = top[j], slot = blockIdx.x * 8 + j, slots = gridDim.x * 8;
    ids[slot] = id;
    scales[slot] = gs ? gs[id] : 1.f;
    scales[slots+slot] = ds ? ds[id] : 1.f;
    scales[2*slots+slot] = scores[id] / sum * 8.f;
}

extern "C" __global__ void pack_q8_k(const float *input, unsigned char *packed) {
    const unsigned lane = threadIdx.x;
    input += blockIdx.y*2304 + blockIdx.x*256;
    packed += blockIdx.y*2632 + blockIdx.x*292;
    __shared__ unsigned index[256];
    __shared__ int codes[256];
    index[lane] = lane;
    __syncthreads();
    // ggml keeps the first signed value with greatest magnitude on ties.
    for (int stride=128; stride; stride/=2) {
        if (lane < stride) {
            const unsigned a=index[lane], b=index[lane+stride];
            const float x=fabsf(input[a]), y=fabsf(input[b]);
            if (y>x || (x==y && b<a)) index[lane]=b;
        }
        __syncthreads();
    }
    const float peak=input[index[0]];
    const float scale=peak==0.f ? 0.f : -127.f/peak;
    const int code=min(127,__float2int_rn(input[lane]*scale));
    reinterpret_cast<signed char *>(packed+4)[lane]=code;
    codes[lane]=code;
    __syncthreads();
    if (lane<16) {
        int sum=0;
        for (int i=0;i<16;++i) sum+=codes[lane*16+i];
        reinterpret_cast<short *>(packed+260)[lane]=sum;
    }
    if (!lane) *reinterpret_cast<float *>(packed)=peak==0.f ? 0.f : 1.f/scale;
}
