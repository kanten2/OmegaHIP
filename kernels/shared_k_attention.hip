#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "attention_exp.h"

// Four wave32s attend to four adjacent query positions of one head.
// K is transposed in LDS so consecutive lanes consume adjacent history rows.
extern "C" __global__ void inkling_shared_k_attention(
    const float* keys, const float* queries, const float* table, const float* params,
    const float* values, float* output, int extent, int first, int window,
    int stride, int channels, int group_size, float scale, int count) {
    constexpr int tile = 32, query_tile = 4;
    const int tid = threadIdx.x, wave = tid / tile, lane = tid % tile;
    const int head = blockIdx.x, heads = gridDim.x, base = query_tile * blockIdx.y;
    const int active = min(query_tile, count-base), token = base+wave;
    const int first_pos = max(0, first+base-window), last = first+base+active-1;
    const int end = first+token, start = max(0,end-window), n = end-start;
    const int kv = (head/group_size)*channels;
    const int pitch = min(first+count-1,window)+1;
    extern __shared__ float storage[];
    float* key_tile = storage;
    float* query = key_tile + channels*(tile+1);
    float* scores = query + channels*query_tile;
    float* row = scores + wave*pitch;
    if (wave < active)
        for (int c=lane;c<channels;c+=tile)
            query[wave*channels+c]=queries[(token*heads+head)*channels+c];
    float maximum=0.f; // sink score
    for (int pos=first_pos;pos<last;pos+=tile) {
        for (int i=tid;i<tile*channels;i+=blockDim.x) {
            const int key=pos+i/channels, c=i%channels;
            key_tile[c*(tile+1)+i/channels]=key<last ? keys[key*stride+kv+c] : 0.f;
        }
        __syncthreads();
        const int key=pos+lane;
        if (wave<active && key>=start && key<end) {
            float dot=0.f;
            for (int c=0;c<channels;++c)
                dot=__fadd_rn(dot,__fmul_rn(query[wave*channels+c],key_tile[c*(tile+1)+lane]));
            const float* p=params+token*heads*17;
            int distance=end-1-key;
            float relative=0.f;
            if(distance<extent) for(int c=0;c<16;++c)
                relative=__fadd_rn(relative,__fmul_rn(p[head*16+c],table[distance*16+c]));
            float score=__fadd_rn(__fmul_rn(dot,scale),__fadd_rn(relative,-p[heads*16+head]));
            row[key-start]=score;
            maximum=fmaxf(maximum,score);
        }
        __syncthreads();
    }
    for(int d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_xor(maximum,d,tile));
    if(wave<active) for(int j=lane;j<=n;j+=tile)
        row[j]=softmax_exp((j==n ? 0.f : row[j])-maximum);
    __syncthreads();
    float denominator=0.f;
    if(wave<active && !lane)
        for(int j=0;j<=n;++j) denominator=__fadd_rn(denominator,row[j]);
    denominator=__shfl(denominator,0,tile);
    if(wave<active) for(int j=lane;j<n;j+=tile)
        row[j]=__half2float(__float2half_rn(__fdiv_rn(row[j],denominator)));
    __syncthreads();
    for(int c=tid;c<channels;c+=blockDim.x) {
        float sum[query_tile]={};
        for(int key=first_pos;key<last;++key) {
            const float value=values[key*stride+kv+c];
            #pragma unroll
            for(int t=0;t<query_tile;++t) {
                int limit=first+base+t, begin=max(0,limit-window);
                if(t<active && key>=begin && key<limit)
                    sum[t]=__fadd_rn(sum[t],__half2float(__float2half_rn(scores[t*pitch+key-begin]*value)));
            }
        }
        for(int t=0;t<active;++t) output[((base+t)*heads+head)*channels+c]=sum[t];
    }
}
