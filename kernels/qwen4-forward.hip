// Qwen4 text path. Reuse existing width-one dot products and state kernels.
#define QWEN4_FORWARD
#define QWEN_GDN_ORDER
#define QWEN_GDN_MMVF
#define QWEN_GQA_ORDER
#define QWEN_GQA_HALF_V
#define QWEN_GQA_TREE
#define QWEN_GQA_PARALLEL
#define QWEN_ROUTER_MMVF
#define QWEN_TOPK_WAVE
#include "qwen38.hip"
#include "qwen4-iq3.hip"

// Per-stream RMS for HC and PLE. One block per stream.
extern "C" __global__ void hc_norm(const float* x,const float* w,float* out,int dim,float eps){
#ifdef Q4_MULTI
    x+=blockIdx.z*gridDim.x*dim; out+=blockIdx.z*gridDim.x*dim;
#endif
    __shared__ float tmp[32];
    const int base=blockIdx.x*dim;
    // gfx1100 GGML RMS reduces one float4 per logical thread.
    int waves=dim/128;
    for(int i=threadIdx.x;i<dim/4;i+=blockDim.x){
        const float4 v=reinterpret_cast<const float4*>(x+base)[i];
        float s=fmaf(v.x,v.x,v.y*v.y);
        s=fmaf(v.z,v.z,s);
        s=wave_reduce_sum(fmaf(v.w,v.w,s));
        if(!(i&31))tmp[i/32]=s;
    }
    __syncthreads();
    const int lane=threadIdx.x&31;
    const float inv=rsqrtf(wave_reduce_sum(lane<waves?tmp[lane]:0.f)/dim+eps);
    for(int j=threadIdx.x;j<dim;j+=blockDim.x) out[base+j]=x[base+j]*inv*w[base+j];
}
extern "C" __global__ void hc_low(float* lo,int rank,int hc){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<rank+hc) lo[j]=j<rank?silu_f32(lo[j]/hc):2.f*sigmoid_f32(lo[j]/hc);
}
extern "C" __global__ void hc_mix(const float* norm,const float* gate,float* out,int dim,int hc){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim) return;
    float v=0;
    for(int i=0;i<hc;i++) v+=norm[i*dim+j]*sigmoid_f32(gate[i*dim+j]);
    out[j]=v/hc;
}
// Unlike the layer HC pre-op, the output head materializes each product
// before the left-to-right additions. One ulp can change a Q8 scale.
extern "C" __global__ void hc_head_mix(const float* norm,const float* gate,float* out,int dim,int hc){
    #pragma clang fp contract(off)
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    float v=norm[j]*sigmoid_f32(gate[j]);
    for(int i=1;i<hc;i++) v+=norm[i*dim+j]*sigmoid_f32(gate[i*dim+j]);
    out[j]=v/hc;
}
extern "C" __global__ void hc_add(float* state,const float* branch,const float* inject,int dim){
#ifdef Q4_MULTI
    state+=blockIdx.z*gridDim.y*dim; branch+=blockIdx.z*dim; inject+=blockIdx.z*gridDim.y;
#endif
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<dim) state[blockIdx.y*dim+j]+=branch[j]*inject[blockIdx.y];
}
extern "C" __global__ void hc_embed(const uint8_t* w,float* state,int token,int dim){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim) return;
    const uint8_t* b=w+18*(size_t(token)*(dim/32)+j/32);
    const int q=(b[2+(j%16)]>>(4*((j%32)/16)))&15;
    state[blockIdx.y*dim+j]=load_f16_align2(b)*kvalues_iq4nl[q];
}
extern "C" __global__ void hc_embed_q5k(const uint8_t* w,float* state,int token,int dim){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim) return;
    const uint8_t* b=w+176*(size_t(token)*(dim/256)+j/256);
    const int g=(j&255)>>5, l=j&31;
    const uint8_t* sc=b+4;
    const int s=g<4 ? sc[g]&63 : (sc[g+4]&15)|((sc[g-4]>>6)<<4);
    const int m=g<4 ? sc[g+4]&63 : (sc[g+4]>>4)|((sc[g]>>6)<<4);
    const int q=((b[48+32*(g>>1)+l]>>(4*(g&1)))&15)|(((b[16+l]>>g)&1)<<4);
    state[blockIdx.y*dim+j]=(load_f16_align2(b)*float(s))*float(q)-load_f16_align2(b+2)*float(m);
}
extern "C" __global__ void ple_bf16(const uint16_t* w,const float* x,float* out,int cols,int rows){
#ifdef Q4_MULTI
    x+=blockIdx.z*cols; out+=blockIdx.z*rows;
#endif
    const int r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, l=threadIdx.x%32;
    if(r>=rows) return;
    // Reproduce the 256 logical lanes of the BF16 matrix-vector reduction.
    float v=0;
    for(int wave=0;wave<8;wave++){
        float part=0;
        for(int i=2*(wave*32+l);i<cols;i+=512){
            for(int j=0;j<2;j++) part=fmaf(__uint_as_float(unsigned(w[size_t(r)*cols+i+j])<<16),x[i+j],part);
        }
        part=wave_reduce_sum(part);
        if(l==wave)v=part;
    }
    v=wave_reduce_sum(v);
    if(!l) out[r]=v;
}
extern "C" __global__ void ple_gate(const float* q,const float* k,const float* v,float* gated,int dim){
    #pragma clang fp contract(off)
#ifdef Q4_MULTI
    q+=blockIdx.z*dim*gridDim.x; k+=blockIdx.z*dim*gridDim.x; gated+=blockIdx.z*dim*gridDim.x; v+=blockIdx.z*dim;
#endif
    // GGML multiplies before sum_rows, so round each product first.
    __shared__ float tmp[32];
    const int base=blockIdx.x*dim;
    const int lane=threadIdx.x%32;
    for(int tid=threadIdx.x;tid<512;tid+=blockDim.x){
        float s=0;
        for(int j=tid;j<dim;j+=512) s+=q[base+j]*k[base+j];
        s=wave_reduce_sum(s);
        if(!lane)tmp[tid/32]=s;
    }
    __syncthreads();
    const float z=wave_reduce_sum(lane<16?tmp[lane]:0.f)*(1.f/sqrtf(float(dim)));
    const float g=sigmoid_f32(z==0?0.f:copysignf(sqrtf(fmaxf(fabsf(z),1e-6f)),z));
    for(int j=threadIdx.x;j<dim;j+=blockDim.x) gated[base+j]=v[j]*g;
}
extern "C" __global__ void ple_conv(float* state,const float* x,const float* gated,
        const __half* w,float* history,int width,int kernel,int dil,int pos){
    #pragma clang fp contract(off)
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    const int hist=dil*(kernel-1);
    float sum=0;
    for(int j=0;j<kernel;j++){
        const int t=pos-dil*(kernel-1-j);
        const float a=t<0?0:t==pos?x[i]:history[(t%hist)*width+i];
        sum+=a*__half2float(w[i*kernel+j]);
    }
    history[(pos%hist)*width+i]=x[i];
    state[i]+=gated[i]+silu_f32(sum);
}
extern "C" __global__ void delta_controls(float* ba,const float* a,const float* bias,int heads){
    const int h=threadIdx.x;
    if(h<heads){
        ba[h]=sigmoid_f32(ba[h]);
        ba[heads+h]=a[h]*softplus_f32(ba[heads+h]+bias[h]);
    }
}
extern "C" __global__ void routed_projection(const uint8_t* w,int fmt,const Q8ActBlock* x,
        float* y,int cols,int rows,const int* ids,int down,int stride){
    const int slot=blockIdx.z;
    w+=size_t(ids[slot])*stride;
    if(down) x+=slot*(cols/32);
    y+=slot*rows;
    if(fmt==12) dense_batch<1,12>(w,x,y,cols,rows,nullptr,0,1);
    else if(fmt==13) dense_batch<1,13>(w,x,y,cols,rows,nullptr,0,1);
    else if(fmt==14) dense_batch<1,14>(w,x,y,cols,rows,nullptr,0,1);
    else dense_ordered<1>(w,fmt,x,y,cols,rows,nullptr,0);
}
extern "C" __global__ void moe_product(float* gate,const float* up,int n){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n) gate[j]=silu_f32(gate[j])*up[j];
}
extern "C" __global__ void moe_merge(float* out,const float* down,const float* weights,int dim,int top){
    // Fused routed accumulation, separately rounded shared expert.
    #pragma clang fp contract(off)
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    float v=0;
    for(int i=0;i<top;i++) v=fmaf(weights[i],down[i*dim+j],v);
    out[j]=v+weights[top]*down[top*dim+j];
}

// One workgroup per Q8 block. Each wave reads four contiguous V channels.
// Preserve the reference's two half accumulators and both XOR reductions.
template<bool Paired> __device__ __forceinline__ void q4_values(
        const float* probs, const float* gate, const __half* v, const int* pos,
        Q8ActBlock* output, int kv_heads, int dim, int capacity) {
#ifdef Q4_MULTI
    pos+=blockIdx.z; probs+=blockIdx.z*gridDim.y*capacity; gate+=blockIdx.z*gridDim.y*dim; output+=blockIdx.z*gridDim.y*(dim/32);
#endif
    __shared__ float row[32];
    const int h=blockIdx.y, kvh=h/(gridDim.y/kv_heads);
    const int d=threadIdx.x, lane=d&31, j=4*(d/32);
    const int first=32*blockIdx.x+j, stride=kv_heads*dim;
    const int n=*pos+1;
    const float* p=probs+h*capacity;
    const int padded=((n+255)/256)*256;
    const int passes=(padded+511)/512;
    const int waves=(padded+64*passes-1)/(64*passes);
    float partial[4]={};
    for(int w=0;w<waves;++w){
        __half2 acc[4];
        #pragma unroll
        for(int r=0;r<4;++r) acc[r]=__float2half2_rn(0.f);
        for(int t=2*(32*w+lane);t<n;t+=waves*64){
            const int off=t*stride+kvh*dim+first;
            const __half2 prob=__floats2half2_rn(p[t],t+1<n?p[t+1]:0.f);
            #pragma unroll
            for(int r=0;r<4;++r){
                const __half2 pair=Paired ? reinterpret_cast<const __half2*>(v)[(kvh*dim+first+r)*(capacity/2)+t/2] : __halves2half2(v[off+r],t+1<n?v[off+stride+r]:__float2half(0.f));
                acc[r]=__hfma2(pair,prob,acc[r]);
            }
        }
        #pragma unroll
        for(int r=0;r<4;++r){
            const float sum=wave_reduce_sum(__low2float(acc[r])+__high2float(acc[r]));
            if(lane==w) partial[r]=sum;
        }
    }
    #pragma unroll
    for(int r=0;r<4;++r){
        const float sum=wave_reduce_sum(partial[r]);
        if(!lane) row[j+r]=sum*sigmoid_f32(gate[h*dim+first+r]);
    }
    __syncthreads();
    pack_gqa_head(row,output,h*gridDim.x+blockIdx.x,d,32);
}
extern "C" __global__ void qwen4_gqa_values(
        const float* probs, const float* gate, const __half* v, const int* pos,
        Q8ActBlock* output, int kv_heads, int dim, int capacity) {
    q4_values<false>(probs,gate,v,pos,output,kv_heads,dim,capacity);
}
#ifdef Q4_MULTI
extern "C" __global__ void batch_v_reduce(
        const float* probs, const float* gate, const __half* v, const int* pos,
        Q8ActBlock* output, int kv_heads, int dim, int capacity) {
    q4_values<true>(probs,gate,v,pos,output,kv_heads,dim,capacity);
}
#endif

// Preserve the HC float4 reduction and quantize the same normalized rows.
extern "C" __global__ void hc_norm_pack(const float* x,const float* w,float* out,
        Q8ActBlock* packed,int dim,float eps){
#ifdef Q4_MULTI
    x+=blockIdx.z*gridDim.x*dim; out+=blockIdx.z*gridDim.x*dim; packed+=blockIdx.z*gridDim.x*(dim/32);
#endif
    __shared__ float tmp[32];
    extern __shared__ float row[];
    const int i=threadIdx.x, lane=i&31, base=blockIdx.x*dim;
    const float4 v=reinterpret_cast<const float4*>(x+base)[i];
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

// Each physical lane corresponds to one of dot_row_q8_0's logical lanes.
// Accumulate a stride-64 sequence before folding waves in increasing order.
__device__ static inline float hc_partial(const uint8_t* w,const Q8ActBlock* x,
        int nb,int tid){
    const int j=2*(tid&3);
    float v=0;
    #pragma unroll 4
    for(int b=tid/4;b<nb;b+=64){
        const auto* p=w+b*34;
        int dot=__builtin_amdgcn_sudot4(true,load_u32_align2(p+2+4*j),true,x[b].qs[j],0,false);
        dot=__builtin_amdgcn_sudot4(true,load_u32_align2(p+6+4*j),true,x[b].qs[j+1],dot,false);
        v+=(load_f16_align2(p)*x[b].d)*float(dot);
    }
    return v;
}
extern "C" __global__ void hc_down_act(const uint8_t* w,const Q8ActBlock* x,
        float* low,int cols,int rank,int hc){
#ifdef Q4_MULTI
    x+=blockIdx.z*(cols/32); low+=blockIdx.x<rank ? blockIdx.z*rank : (gridDim.z-1)*rank+blockIdx.z*hc;
#endif
    __shared__ float part[256];
    const int t=threadIdx.x, row=blockIdx.x, nb=cols/32;
    part[t]=hc_partial(w+size_t(row)*nb*34,x,nb,t);
    __syncthreads();
    if(t<32){
        float v=0;
        #pragma unroll
        for(int i=0;i<8;i++) v+=part[i*32+t];
        v=wave_reduce_sum(v)/hc;
        if(!t) low[row]=row<rank?silu_f32(v):2.f*sigmoid_f32(v);
    }
}

// For a short rank only the first logical wave has nonzero terms.
extern "C" __global__ void hc_up_wave(const uint8_t* w,const Q8ActBlock* x,
        float* gates,int cols){
#ifdef Q4_MULTI
    x+=blockIdx.z*(cols/32); gates+=blockIdx.z*gridDim.x*(blockDim.x/32);
#endif
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    float v=wave_reduce_sum(hc_partial(w+size_t(row)*(cols/32)*34,x,cols/32,lane));
    if(!lane) gates[row]=v;
}
extern "C" __global__ void hc_mix_pack(const float* norm,const float* gate,
        float* out,Q8ActBlock* packed,int dim,int hc){
#ifdef Q4_MULTI
    norm+=blockIdx.z*dim*hc; gate+=blockIdx.z*dim*hc; out+=blockIdx.z*dim; packed+=blockIdx.z*(dim/32);
#endif
    __shared__ float row[256];
    const int t=threadIdx.x, j=blockIdx.x*blockDim.x+t;
    float v=0;
    for(int i=0;i<hc;i++) v+=norm[i*dim+j]*sigmoid_f32(gate[i*dim+j]);
    row[t]=out[j]=v/hc;
    __syncthreads();
    pack_gqa_head(row,packed,blockIdx.x,t,blockDim.x);
}

// One workgroup per routed/shared score. Preserve dot_mmvf's wave tree.
extern "C" __global__ void q4_router_rows(const float* router,const float* shared_w,
        const float* x,float* scores,int dim,int experts){
#ifdef Q4_MULTI
    x+=blockIdx.z*dim; scores+=blockIdx.z*(experts+1);
#endif
    __shared__ float sums[8];
    const int t=threadIdx.x, row=blockIdx.x;
    const float* w=row==experts?shared_w:router+size_t(row)*dim;
    float v=0;
    #pragma unroll 4
    for(int j=t*2;j<dim;j+=512){
        v=fmaf(x[j],w[j],v);
        v=fmaf(x[j+1],w[j+1],v);
    }
    v=wave_reduce_sum(v);
    if(!(t&31)) sums[t>>5]=v;
    __syncthreads();
    if(!t) scores[row]=((sums[0]+sums[4])+(sums[2]+sums[6]))
                      +((sums[1]+sums[5])+(sums[3]+sums[7]));
}

// One Wave32. Preserve softmax ownership (id % 32), rank order within
// each lane, and lowest expert ID for equal rounded probabilities.
extern "C" __global__ void q4_router_select(const float* scores,int* ids,float* weights,
        int experts,int top){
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

extern "C" __global__ void q4_product_pack(const float* gate,const float* up,Q8ActBlock* packed){
    __shared__ float row[256];
    const int t=threadIdx.x,j=blockIdx.x*blockDim.x+t;
    row[t]=silu_f32(gate[j])*up[j];
    __syncthreads();
    pack_gqa_head(row,packed,blockIdx.x,t,blockDim.x);
}

extern "C" __global__ void q4_merge_add(float* out,const float* down,const float* weights,
        float* state,const float* inject,int dim,int top,int streams){
    #pragma clang fp contract(off)
#ifdef Q4_MULTI
    out+=blockIdx.z*dim; down+=blockIdx.z*dim*(top+1); weights+=blockIdx.z*(top+1); state+=blockIdx.z*dim*streams; inject+=blockIdx.z*streams;
#endif
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    float v=0;
    for(int i=0;i<top;i++) v=fmaf(weights[i],down[i*dim+j],v);
    v+=weights[top]*down[top*dim+j];
    out[j]=v;
    for(int i=0;i<streams;i++){
        int at=i*dim+j;
        state[at]=fmaf(v,inject[i],state[at]);
    }
}
#include "qwen4-qsa.h"

#if !defined(Q4_MULTI) || defined(Q4_JOURNAL)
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

// Phase 7-B2: Single-pass Top-2 extraction from Draft::step(root) logits (0.0 ms extra draft cost).
__device__ static __forceinline__ void top2_insert(Choice& b1, Choice& b2, Choice c) {
    if (c.id < 0) return;
    if (c.id == b1.id || c.id == b2.id) return;
    if (b1.id < 0 || c.value > b1.value || (c.value == b1.value && c.id < b1.id)) {
        b2 = b1; b1 = c;
    } else if (b2.id < 0 || c.value > b2.value || (c.value == b2.value && c.id < b2.id)) {
        b2 = c;
    }
}
extern "C" __global__ __launch_bounds__(256) void mtp_top2_groups(
        const float* __restrict__ logits, Choice* __restrict__ out, int vocab) {
    __shared__ Choice p1[8], p2[8];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    Choice b1{-INFINITY, -1}, b2{-INFINITY, -1};
    for (int i = blockIdx.x * 256 + tid; i < vocab; i += gridDim.x * 256) {
        float v = logits[i];
        if (!isfinite(v)) { b1 = {INFINITY, vocab}; b2 = {INFINITY, vocab}; break; }
        top2_insert(b1, b2, Choice{v, i});
    }
    for (int stage = 0; stage < 2; ++stage) {
        if (stage) {
            if (tid >= 32) return;
            b1 = lane < 8 ? p1[lane] : Choice{-INFINITY, -1};
            b2 = lane < 8 ? p2[lane] : Choice{-INFINITY, -1};
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            Choice o1{__shfl_xor(b1.value, d, 32), __shfl_xor(b1.id, d, 32)};
            Choice o2{__shfl_xor(b2.value, d, 32), __shfl_xor(b2.id, d, 32)};
            top2_insert(b1, b2, o1);
            top2_insert(b1, b2, o2);
        }
        if (stage == 0) {
            if (!lane) { p1[warp] = b1; p2[warp] = b2; }
            __syncthreads();
        }
    }
    if (!tid) { out[2 * blockIdx.x] = b1; out[2 * blockIdx.x + 1] = b2; }
}
extern "C" __global__ __launch_bounds__(256) void qwen_vocab_top2(
        const Choice* __restrict__ groups, int group_count, int* __restrict__ out_ids) {
    __shared__ Choice p1[8], p2[8];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    Choice b1{-INFINITY, -1}, b2{-INFINITY, -1};
    for (int i = tid; i < 2 * group_count; i += 256) {
        top2_insert(b1, b2, groups[i]);
    }
    for (int stage = 0; stage < 2; ++stage) {
        if (stage) {
            if (tid >= 32) return;
            b1 = lane < 8 ? p1[lane] : Choice{-INFINITY, -1};
            b2 = lane < 8 ? p2[lane] : Choice{-INFINITY, -1};
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            Choice o1{__shfl_xor(b1.value, d, 32), __shfl_xor(b1.id, d, 32)};
            Choice o2{__shfl_xor(b2.value, d, 32), __shfl_xor(b2.id, d, 32)};
            top2_insert(b1, b2, o1);
            top2_insert(b1, b2, o2);
        }
        if (stage == 0) {
            if (!lane) { p1[warp] = b1; p2[warp] = b2; }
            __syncthreads();
        }
    }
    if (!tid) { out_ids[0] = b1.id; out_ids[1] = b2.id; }
}
#endif

#ifndef Q4_MULTI
// Same eight-lane dot and store rounding as dense_proj. A second grid
// dimension selects a second independent matrix using the same input.
extern "C" __global__ void q4_decode_pair(const uint8_t* left,const uint8_t* right,
        const Q8ActBlock* x,float* y0,float* y1,int cols,int rows) {
    const int i=blockIdx.x*16+threadIdx.x/8, lane=threadIdx.x&7;
    if(i>=rows)return;
    const float v=dot_row_any(8,blockIdx.y?right:left,i,x,cols,lane);
    if(!lane)(blockIdx.y?y1:y0)[i]=v;
}

extern "C" __global__ void q4_decode_ba(const uint8_t* w,const Q8ActBlock* x,
        float* ba,const float* a,const float* bias,int cols,int heads) {
    const int i=blockIdx.x*16+threadIdx.x/8, lane=threadIdx.x&7;
    if(i>=2*heads)return;
    const float v=dot_row_any(8,w,i,x,cols,lane);
    if(!lane)ba[i]=i<heads?sigmoid_f32(v):a[i-heads]*softplus_f32(v+bias[i-heads]);
}
#endif
#include "qwen4-bw.h"
#include "qwen4-b32.h"
