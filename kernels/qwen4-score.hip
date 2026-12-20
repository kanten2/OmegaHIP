#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Qwen4, 16 query heads, two KV heads and 256 channels. One wave
// evaluates a key. Keep the four original 64-channel reductions and
// the final xor tree (0+2)+(1+3), without LDS or block barriers.
extern "C" __global__ void q4_scores_wave(
    const float* q, const __half* k, const int* pos, float* scores,
    int capacity, float scale) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.z*16 + blockIdx.y;
    const int n = *pos + blockIdx.z + 1;
    float2 query[4];
    #pragma unroll
    for (int i=0;i<4;++i)
        query[i]=reinterpret_cast<const float2*>(q)[h*128+i*32+lane];
    for (int t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4) {
        float v[4];
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int j = (t*2+blockIdx.y/8)*256+i*64+lane*2;
            v[i]=fmaf(query[i].y,__half2float(k[j+1]),query[i].x*__half2float(k[j]));
        }
        #pragma unroll
        for (int delta=16;delta;delta>>=1) {
            #pragma unroll
            for (int i=0;i<4;++i) v[i]+=__shfl_xor(v[i],delta,32);
        }
        if (!lane) scores[h*capacity+t]=((v[0]+v[2])+(v[1]+v[3]))*scale;
    }
}
