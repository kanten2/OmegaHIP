// Only this module writes intermediate recurrent states during verification.
#define Q4_JOURNAL
#include "qwen4-batch.hip"

// One contiguous [enorm(token), hnorm(stream)] row per stream.
extern "C" __global__ void mtp_pair(const float* e,const float* h,Q8ActBlock* packed){
    int tile=blockIdx.x, stream=blockIdx.y, token=stream/4;
    const float* src=tile<8 ? e+token*2048+tile*256 : h+stream*2048+(tile-8)*256;
    pack_gqa_head(src,packed,stream*16+tile,threadIdx.x,256);
}

extern "C" __global__ void mtp_rank(const float* low,Q8ActBlock* out){
    __shared__ float row[256];
    int i=threadIdx.x;
    row[i]=silu_f32(low[blockIdx.x*260+i]/4.f);
    __syncthreads();
    pack_gqa_head(row,out,blockIdx.x,i,256);
}

// The second reduction uses the ordinary vocabulary argmax. A non-finite
// score wins with the invalid ID vocab, which the host rejects.
extern "C" __global__ void mtp_groups(const float* logits,Choice* out,int vocab){
    __shared__ Choice partial[8];
    int tid=threadIdx.x,lane=tid&31;
    Choice best{-INFINITY,vocab};
    for(int i=blockIdx.x*256+tid;i<vocab;i+=gridDim.x*256){
        float v=logits[i];
        if(!isfinite(v)){best={INFINITY,vocab};break;}
        if(v>best.value || (v==best.value && i<best.id))best={v,i};
    }
    for(int stage=0;stage<2;stage++){
        if(stage){
            if(tid>=32)return;
            best=lane<8?partial[lane]:Choice{-INFINITY,vocab};
        }
        #pragma unroll
        for(int d=16;d;d/=2){
            float v=__shfl_xor(best.value,d,32);
            int id=__shfl_xor(best.id,d,32);
            if(v>best.value || (v==best.value && id<best.id))best={v,id};
        }
        if(stage==0){
            if(!lane)partial[tid/32]=best;
            __syncthreads();
        }
    }
    if(!tid)out[blockIdx.x]=best;
}
