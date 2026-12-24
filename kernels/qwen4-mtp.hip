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

// The verifier uses 8-lane Q8 dots, exactly as dense_proj/batch_shared.
// One grid covers both projections. Shared slots follow the routed slots.
extern "C" __global__ void mtp_q8_pair(const uint8_t* u,const uint8_t* v,
        const Q8ActBlock* x,float* y,float* z,int cols,int rows,int top){
    int i=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x&7,r=blockIdx.y;
    if(i>=rows)return;
    float a=dot_row_any(8,blockIdx.z?v:u,i,x+r*(cols/32),cols,lane);
    if(!lane)(blockIdx.z?z:y)[(r*(top+1)+top)*rows+i]=a;
}

// Disjoint blocks copy the QZ planes and project the two control vectors.
// No cross-block dependency and no intermediate BA round-trip.
extern "C" __global__ void mtp_split(const float* qz,const uint8_t* w,const Q8ActBlock* x,
        const float* a,const float* bias,float* qkv,float* z,float* controls,
        int conv,int width,int heads,int cols){
    int r=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    if(j<conv){
        qz+=r*(conv+width);
        qkv[r*conv+j]=qz[j];
        if(j<width)z[r*width+j]=qz[conv+j];
        return;
    }
    int i=(j-conv)/8,lane=j&7;
    if(i>=2*heads)return;
    float v=dot_row_any(8,w,i,x+r*(cols/32),cols,lane);
    if(!lane){
        if(i<heads)controls[r*heads+i]=sigmoid_f32(v);
        else controls[(gridDim.y+r)*heads+i-heads]=a[i-heads]*softplus_f32(v+bias[i-heads]);
    }
}

// Each wave copies contiguous routed values; the remaining blocks compute
// the independent shared Down dot into the ninth slot.
extern "C" __global__ void mtp_down(const float* paired,float* out,const int* inverse,
        const uint8_t* w,const Q8ActBlock* x,int cols,int rows,int top){
    int r=blockIdx.y,i=blockIdx.x*128+threadIdx.x;
    if(i<rows*top){
        int slot=r*top+i/rows;
        out[r*(top+1)*rows+i]=paired[inverse[slot]*rows+i%rows];
        return;
    }
    int slot=r*(top+1)+top,j=(i-rows*top)/8,lane=i&7;
    if(j>=rows)return;
    float v=dot_row_any(8,w,j,x+slot*(cols/32),cols,lane);
    if(!lane)out[slot*rows+j]=v;
}

// Decode-only graph entry points. Position and ids share the pinned PLE upload.
#define Q4_GRAPH_QSA
#include "qwen4-qsa.h"
#undef Q4_GRAPH_QSA

extern "C" __global__ void graph_ple_conv(float* state,const float* x,const float* gated,
        const __half* w,float* history,int width,int kernel,int dil,const int* position,int m){
    #pragma clang fp contract(off)
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    int pos=*position;
    int hist=dil*(kernel-1);
    for(int row=0;row<m;row++,pos++){
        int at=row*width+i;
        float sum=0;
        for(int j=0;j<kernel;j++){
            int t=pos-dil*(kernel-1-j);
            float a=t<0?0:t==pos?x[at]:history[(t%hist)*width+i];
            sum+=a*__half2float(w[i*kernel+j]);
        }
        history[(pos%hist)*width+i]=x[at];
        state[at]+=gated[at]+silu_f32(sum);
    }
}

// Each block owns one complete HC stream. Preserve hc_add contraction and
// the four-element lane fold, then pack the same normalized values.
extern "C" __global__ void hc_add_norm_pack(float* x,const float* branch,const float* inject,const float* w,float* out,
        Q8ActBlock* packed,int dim,float eps){
#ifdef Q4_MULTI
    x+=blockIdx.z*gridDim.x*dim; out+=blockIdx.z*gridDim.x*dim; packed+=blockIdx.z*gridDim.x*(dim/32);
#endif
    __shared__ float tmp[32];
    extern __shared__ float row[];
    const int i=threadIdx.x, lane=i&31, base=blockIdx.x*dim;
    const float inj=inject[blockIdx.z*gridDim.x+blockIdx.x];
    const float4 xv=reinterpret_cast<const float4*>(x+base)[i];
    const float4 bv=reinterpret_cast<const float4*>(branch+blockIdx.z*dim)[i];
    const float4 v={xv.x+bv.x*inj,xv.y+bv.y*inj,xv.z+bv.z*inj,xv.w+bv.w*inj};
    reinterpret_cast<float4*>(x+base)[i]=v;
    float s=fmaf(v.x,v.x,v.y*v.y);
    s=fmaf(v.z,v.z,s);
    s=wave_reduce_sum(fmaf(v.w,v.w,s));
    if(!lane) tmp[i/32]=s;
    __syncthreads();
    const float inv=rsqrtf(wave_reduce_sum(lane<dim/128?tmp[lane]:0.f)/dim+eps);
    const float4 wv=reinterpret_cast<const float4*>(w+base)[i];
    const float4 ov={v.x*inv*wv.x,v.y*inv*wv.y,v.z*inv*wv.z,v.w*inv*wv.w};
    reinterpret_cast<float4*>(out+base)[i]=ov;
    reinterpret_cast<float4*>(row)[i]=ov;
    __syncthreads();
    pack_gqa_head(row,packed,blockIdx.x,i,dim);
}

// The shared expert is unconditional. Run its two projections alongside
// the selection wave, never reading expert IDs from a sibling workgroup.
extern "C" __global__ void q4_route_shared(const float* scores,int* ids,float* weights,
        int experts,int top,const uint8_t* u,const uint8_t* v,const Q8ActBlock* x,
        float* y,float* z,int cols,int rows){
    if(blockIdx.x){
        int r=blockIdx.z, part=(blockIdx.x-1)*16+threadIdx.x/8;
        bool up=part>=rows;
        int i=up?part-rows:part, lane=threadIdx.x&7;
        if(i>=rows)return;
        float a=dot_row_any(8,up?v:u,i,x+r*(cols/32),cols,lane);
        if(!lane)(up?z:y)[(r*(top+1)+top)*rows+i]=a;
        return;
    }
    if(threadIdx.x>=32)return;
#ifdef Q4_MULTI
    scores+=blockIdx.z*(experts+1); ids+=blockIdx.z*top; weights+=blockIdx.z*(top+1);
#endif
    const int lane=threadIdx.x;
    float p[8], high=-INFINITY;
    #pragma unroll
    for(int i=0;i<8;i++){
        int id=i*32+lane;
        p[i]=id<experts?scores[id]:-INFINITY;
        high=fmaxf(high,p[i]);
    }
    #pragma unroll
    for(int s=16;s;s>>=1) high=fmaxf(high,__shfl_xor(high,s,32));
    float sum=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        p[i]=expf(p[i]-high);
        sum+=p[i];
    }
    const float inv=1.f/wave_reduce_sum(sum);
    #pragma unroll
    for(int i=0;i<8;i++) p[i]=(i*32+lane<experts)?p[i]*inv:-2.f;
    float selected=0, own=0;
    int chosen=0;
    for(int k=0;k<top;k++){
        float best=-1.f;
        int id=experts;
        #pragma unroll
        for(int i=0;i<8;i++){
            if(p[i]>best){best=p[i];id=i*32+lane;}
        }
        #pragma unroll
        for(int s=16;s;s>>=1){
            float b=__shfl_xor(best,s,32);
            int other=__shfl_xor(id,s,32);
            if(b>best || (b==best && other<id)){best=b;id=other;}
        }
        if(lane==k){chosen=id;own=best;}
        if((id&31)==lane) selected+=best;
        #pragma unroll
        for(int i=0;i<8;i++) if(i*32+lane==id) p[i]=-2.f;
    }
    const float total=wave_reduce_sum(selected);
    if(lane<top){
        ids[lane]=chosen;
        weights[lane]=own*(total>0?1.f/total:0.f);
    }
    if(lane==top) weights[top]=sigmoid_f32(scores[experts]);
}
