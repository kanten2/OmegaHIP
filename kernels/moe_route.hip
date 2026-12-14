#include <hip/hip_runtime.h>
#include "exp2_64.inc"
// One wave32 per output row: mirror ggml Haswell's four AVX accumulators
// and its two horizontal adds so model scores can be compared bit-for-bit.
__device__ static float row_dot(const float *w, const float *x, int cols, int lane) {
    float sum = 0.f;
    for (int i = lane; i < cols; i += 32) sum = fmaf(w[i], x[i], sum);
    for (int delta = 16; delta >= 4; delta /= 2) sum += __shfl_xor(sum, delta, 32);
    sum += __shfl_xor(sum, 1, 32);
    return sum + __shfl_xor(sum, 2, 32);
}

__device__ static float reference_exp(float x) {
    if (!isfinite(x) || x >= 89.f || x <= -104.f) return (float)exp((double)x);
    const int n = __double2int_rn((double)x * 92.33248261689366);
    const double r = fma(-(double)n, 0.010830424696249145, (double)x);
    const double poly = fma(r*r, fma(r, 1./6., 0.5), r);
    const double scale = exp2_64[n & 63];
    return (float)ldexp(fma(scale, poly, scale), n >> 6);
}


struct Matrix { const unsigned char *data, *scales; int stride; float scale; };
extern "C" __global__ void route_scores(const float *w,const float *x,float *scores) {
    int row=blockIdx.x*4+threadIdx.x/32, t=blockIdx.y, lane=threadIdx.x%32;
    float logit=row_dot(w+row*2304,x+t*2304,2304,lane);
    if (!lane) scores[t*128+row]=1.f/(1.f+reference_exp(-logit));
}
__device__ static void rank_experts(const float *scores, const float *bias, unsigned *keys, int *top) {
    int id=threadIdx.x;
    unsigned bits=__float_as_uint(scores[id]+bias[id]);
    keys[id]=bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    __syncthreads();
    unsigned key=keys[id];
    int rank=0;
    for(int j=0;j<128;++j) rank+= keys[j]>key || (keys[j]==key && j<id);
    if(rank<8) top[rank]=id;
    __syncthreads();
}
extern "C" __global__ void route_experts(const float *scores,const float *bias,
        const unsigned char *gate,const unsigned char *down,const float *gs,const float *ds,
        Matrix *g,Matrix *d,float *coeff) {
    int t=blockIdx.x, id=threadIdx.x;
    __shared__ unsigned keys[128];
    __shared__ int top[8];
    scores+=t*128;
    rank_experts(scores, bias, keys, top);
    if(id>=8) return;
    float sum=0.f;
    for(int j=0;j<8;++j) sum+=scores[top[j]];
    int expert=top[id], slot=t*8+id;
    g[slot]={gate+expert*(2304*2304/64*36),nullptr,1,1.f};
    d[slot]={down+expert*(2304*1152/64*36),nullptr,1,ds?ds[expert]:1.f};
    coeff[slot]=gs?gs[expert]:1.f;
    coeff[gridDim.x*8+slot]=scores[expert]/sum*8.f;
}
