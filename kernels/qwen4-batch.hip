// Multi-row versions of the Qwen4 kernels. The decode module remains unchanged.
#define Q4_MULTI
#include "qwen4-forward.hip"

extern "C" __global__ void batch_embed(const uint8_t* w,float* state,const int* ids,int dim){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    const auto* b=w+18*(size_t(ids[blockIdx.z])*(dim/32)+j/32);
    int q=(b[2+j%16]>>(4*((j%32)/16)))&15;
    state[(blockIdx.z*gridDim.y+blockIdx.y)*dim+j]=load_f16_align2(b)*kvalues_iq4nl[q];
}
extern "C" __global__ void batch_embed_q5k(const uint8_t* w,float* state,const int* ids,int dim){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    const auto* b=w+176*(size_t(ids[blockIdx.z])*(dim/256)+j/256);
    const int g=(j&255)>>5, l=j&31;
    const auto* sc=b+4;
    const int s=g<4 ? sc[g]&63 : (sc[g+4]&15)|((sc[g-4]>>6)<<4);
    const int m=g<4 ? sc[g+4]&63 : (sc[g+4]>>4)|((sc[g]>>6)<<4);
    const int q=((b[48+32*(g>>1)+l]>>(4*(g&1)))&15)|(((b[16+l]>>g)&1)<<4);
    state[(blockIdx.z*gridDim.y+blockIdx.y)*dim+j]=(load_f16_align2(b)*float(s))*float(q)-load_f16_align2(b+2)*float(m);
}

extern "C" __global__ void batch_ple_conv(float* state,const float* x,const float* gated,
        const __half* w,float* history,int width,int kernel,int dil,int pos,int m){
    #pragma clang fp contract(off)
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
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

// Split interleaved QKV/Z and beta/alpha for the existing causal scan.
extern "C" __global__ void batch_split(const float* qz,const float* ba,const float* a,
        const float* bias,float* qkv,float* z,float* controls,int conv,int width,int heads){
    int j=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;
    qz+=r*(conv+width);
    if(j<conv)qkv[r*conv+j]=qz[j];
    if(j<width)z[r*width+j]=qz[conv+j];
    if(j<heads){
        ba+=r*heads*2;
        controls[r*heads+j]=sigmoid_f32(ba[j]);
        controls[(gridDim.y+r)*heads+j]=a[j]*softplus_f32(ba[heads+j]+bias[j]);
    }
}

// One thread per expert. Store stable pairs of slots and the inverse map.
// Pair tails are padded only in scratch, never in the final top-k reduction.
extern "C" __global__ void batch_group(const int* ids,int* pairs,int* inverse,int slots,int experts){
    __shared__ int count;
    int e=threadIdx.x;
    if(!e)count=0;
    __syncthreads();
    if(e<experts){
        int last=-1;
        for(int i=0;i<=slots;i++){
            if(i!=slots && ids[i]!=e)continue;
            if(last<0){last=i;continue;}
            int p=atomicAdd(&count,1);
            pairs[3*p]=e;
            pairs[3*p+1]=last;
            pairs[3*p+2]=i==slots?last:i;
            inverse[last]=2*p;
            if(i<slots)inverse[i]=2*p+1;
            last=-1;
        }
    }
    __syncthreads();
    if(!e)pairs[3*slots]=count;
}

extern "C" __global__ void batch_gather(const Q8ActBlock* in,Q8ActBlock* grouped,
        const int* pairs,int top,int blocks,int down,int slots){
    int r=blockIdx.x,j=threadIdx.x;
    if(r>=2*slots){
        int src=(r-2*slots)*(top+1)+top;
        for(;j<blocks;j+=blockDim.x)grouped[r*blocks+j]=in[src*blocks+j];
        return;
    }
    if(r>=2*pairs[3*slots])return;
    int i=pairs[3*(r/2)+1+(r%2)];
    int source=i/top;
    if(down)source=source*(top+1)+i%top;
    for(;j<blocks;j+=blockDim.x)grouped[r*blocks+j]=in[source*blocks+j];
}

template<int B>
__device__ __forceinline__ void iq3_tile(const uint8_t* w,const Q8ActBlock* in,float* out,int cols,int rows){
    int nb=cols/32;
    int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=rows)return;
    w+=size_t(row)*(cols/256)*98;
    float acc[B]={};
    for(int g=lane;g<nb;g+=32){
        const auto* b=w+(g/8)*98;
        const auto* q=b+2+(g%8)*8;
        uint32_t aux=load_u32_align2(b+66+(g%8)*4);
        int dot[B]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned signs=ksigns_iq2xs[(aux>>(7*j))&127];
            auto lo=q4_bw_negate_bytes4(iq3xxs_grid[q[2*j]],signs&15u),hi=q4_bw_negate_bytes4(iq3xxs_grid[q[2*j+1]],(signs>>4)&15u);
            #pragma unroll
            for(int i=0;i<B;i++){
                const auto& x=in[i*nb+g];
                dot[i]=__builtin_amdgcn_sudot4(true,lo,true,x.qs[2*j],dot[i],false);
                dot[i]=__builtin_amdgcn_sudot4(true,hi,true,x.qs[2*j+1],dot[i],false);
            }
        }
        #pragma unroll
        for(int i=0;i<B;i++){
            int scaled=(int(aux>>28)*dot[i]+dot[i]/2)/2;
            acc[i]=fmaf(load_f16_align2(b)*in[i*nb+g].d,float(scaled),acc[i]);
        }
    }
    for(int i=0;i<B;i++){
        float u=wave_reduce_sum(acc[i]);
        if(!lane)out[i*rows+row]=u;
    }
}

extern "C" __global__ void batch_pair(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* pairs,int stride,int slots){
    const int p=blockIdx.z;
    if(p>=pairs[3*slots])return;
    w+=size_t(pairs[3*p])*stride;
    int nb=cols/32;
    in+=size_t(p)*2*nb;
    out+=size_t(p)*2*rows;
    if(fmt==12){dense_batch<2,12>(w,in,out,cols,rows,nullptr,0,2);return;}
    if(fmt!=18){dense_ordered<2>(w,fmt,in,out,cols,rows,nullptr,0);return;}
    iq3_tile<2>(w,in,out,cols,rows);
}

// One CTA owns a whole prompt chunk. Only integer slot allocation uses
// atomics. The inverse permutation restores rank order before q4_merge_add.
#ifndef Q4_JOURNAL
extern "C" __global__ void moe_tiles(const int* ids,int* map,int slots,int width){
    __shared__ int cursor[256], order[4096], tiles, padded;
    int e=threadIdx.x;
    cursor[e]=0;
    if(!e)tiles=padded=0;
    __syncthreads();
    for(int i=e;i<slots;i+=256)atomicAdd(cursor+ids[i],1);
    __syncthreads();
    int n=cursor[e], first=n;
    for(int shift=1;shift<256;shift*=2){
        int add=e>=shift?cursor[e-shift]:0;
        __syncthreads();
        first+=add;
        cursor[e]=first;
        __syncthreads();
    }
    first-=n;
    cursor[e]=first;
    __syncthreads();
    for(int i=e;i<slots;i+=256)order[atomicAdd(cursor+ids[i],1)]=i;
    __syncthreads();
    // Reserve consecutive tiles per expert. Round just the last tile
    // up to 2/4/8. Padded rows <= 2*slots, descriptors <= slots.
    if(n){
        int full=(n-1)/width, tail=n-full*width;
        int last=tail<=2?2:tail<=4?4:8;
        int base=atomicAdd(&padded,full*width+last);
        int desc=atomicAdd(&tiles,full+1);
        for(int j=0;j<=full;j++)
            map[desc+j]=e|((base+j*width)<<8)|((j==full?last:width)<<24);
        for(int i=0;i<full*width+last;i++){
            int slot=order[first+min(i,n-1)];
            map[slots+base+i]=slot;
            if(i<n)map[3*slots+1+slot]=base+i;
        }
    }
    __syncthreads();
    if(!e)map[3*slots]=tiles|(padded<<16);
}

extern "C" __global__ void moe_gather(const Q8ActBlock* in,Q8ActBlock* grouped,
        const int* map,int top,int blocks,int down,int slots){
    int r=blockIdx.x, src;
    if(r>=2*slots)src=(r-2*slots)*(top+1)+top;
    else{
        if(r>=map[3*slots]>>16)return;
        int i=map[slots+r];
        src=down?i+i/top:i/top;
    }
    for(int j=threadIdx.x;j<blocks;j+=blockDim.x)
        grouped[r*blocks+j]=in[src*blocks+j];
}

template<int B>
__device__ __forceinline__ void moe_dot(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows){
    if(fmt==12){dense_batch<B,12>(w,in,out,cols,rows,nullptr,0,B);return;}
    if(fmt==13){dense_batch<B,13>(w,in,out,cols,rows,nullptr,0,B);return;}
    if(fmt!=18){dense_ordered<B>(w,fmt,in,out,cols,rows,nullptr,0);return;}
    iq3_tile<B>(w,in,out,cols,rows);
}

extern "C" __global__ void moe_project(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int desc=map[p], start=(desc>>8)&65535;
    w+=size_t(desc&255)*stride;
    in+=size_t(start)*(cols/32);
    out+=size_t(start)*rows;
    switch(desc>>24){
        case 2:moe_dot<2>(w,fmt,in,out,cols,rows);break;
        case 4:moe_dot<4>(w,fmt,in,out,cols,rows);break;
        case 8:moe_dot<8>(w,fmt,in,out,cols,rows);break;
    }
}


#if defined(__gfx1100__)
using D4=int __attribute__((ext_vector_type(4)));
using D8=int __attribute__((ext_vector_type(8)));
using DF8=float __attribute__((ext_vector_type(8)));
__device__ inline void down16(const uint8_t* w,const Q8ActBlock* in,float* out){
    int l=threadIdx.x%32,r=(blockIdx.x*4+threadIdx.x/32)*16+l%16;
    if(r>=2048)return;
    DF8 tree[4],value;
    // Two 16-byte integer products per 32-value group. Traverse
    // groups in bit-reversed order to match the XOR lane tree.
    #pragma unroll 1
    for(int i=0;i<16;i++){
        int u=__builtin_bitreverse32(unsigned(i))>>28,g=u&7;
        auto b=w+(r*2+u/8)*110;
        const auto& a=in[l%16*16+u];
        D8 dot={};
        #pragma unroll
        for(int h=0;h<2;h++){
            D4 av,bv;
            #pragma unroll
            for(int j=0;j<4;j++){
                int k=h*4+j;
                uint32_t q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                int s=b[74+4*g+k/2]>>(4*(k&1));
                uint32_t v=0;
                #pragma unroll
                for(int z=0;z<4;z++){
                    int c=(q>>(8*z))&255;
                    v|=uint32_t(uint8_t(s&(1<<z)?-c:c))<<(8*z);
                }
                av[j]=a.qs[k];bv[j]=v;
            }
            dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv,dot,false);
        }
        int sc=1+2*((b[106+g/2]>>(4*(g&1)))&15);
        float d=load_f16_align2(b);
        #pragma unroll
        for(int j=0;j<8;j++)value[j]=(d*__shfl(a.d,2*j+l/16))*float(dot[j]*sc);
        if(!(i&1))tree[0]=value;
        else if(!(i&2))tree[1]=tree[0]+value;
        else if(!(i&4))tree[2]=tree[1]+(tree[0]+value);
        else if(!(i&8))tree[3]=tree[2]+(tree[1]+(tree[0]+value));
        else value=tree[3]+(tree[2]+(tree[1]+(tree[0]+value)));
    }
    for(int j=0;j<8;j++)out[(2*j+l/16)*2048+r]=value[j];
}

template<bool Matrix>
__device__ inline void paired_down(const uint8_t* w,const Q8ActBlock* in,float* out,const int* map,int stride,int slots){
    int p=blockIdx.z,count=map[3*slots]&65535;
    if(p>=count)return;
    int d=map[p],e=d&255,start=(d>>8)&65535;
    w+=size_t(e)*stride;
    in+=start*16;
    out+=start*2048;
    // Consecutive descriptors belong to one expert. Do not pair a
    // padded last tile: its final packed slot is a duplicate.
    if(d>>24==8){
        int first=p;
        while(first && (map[first-1]&255)==e)--first;
        int odd=(p-first)&1, next=p+1-odd, end=slots+start+15-8*odd;
        if(next<count && (map[next]&255)==e && map[next]>>24==8 && map[end]!=map[end-1]){
            if(odd)return;
            if(Matrix)down16(w,in,out);
            else dense_ordered<16>(w,21,in,out,512,2048,nullptr,0);
            return;
        }
        dense_ordered<8>(w,21,in,out,512,2048,nullptr,0);
    }else if(d>>24==4)dense_ordered<4>(w,21,in,out,512,2048,nullptr,0);
    else dense_ordered<2>(w,21,in,out,512,2048,nullptr,0);
}
#define PAIRED(name,M) extern "C" __global__ void name(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){paired_down<M>(w,in,out,map,stride,slots);}
PAIRED(moe_down_dot,false)
PAIRED(moe_down_matrix,true)
#undef PAIRED
#ifndef Q4_JOURNAL
// One wave computes 16 expert rows x 16 output channels. A logical
// reduction lane owns u and (for Gate/Up) u+32, in that order.
template<int F, int K>
__device__ __forceinline__ void expert16(const uint8_t* w,const Q8ActBlock* x,float* out){
    constexpr int N=1048576/K, NB=K/32, S=F==18?98:F==21?110:F==23?136:144;
    int l=threadIdx.x&31,r=(K==2048?blockIdx.x:blockIdx.x*4+threadIdx.x/32)*16+l%16;
    if(r>=N)return;
    DF8 tree[5],value;
    #pragma unroll 1
    for(int i=0;i<(K==2048?8:F==12?32:16);++i){
        int u=__builtin_bitreverse32(unsigned(i+(K==2048?(threadIdx.x/32)*8:0)))>>(F==12 || K==2048?27:28);
        value=DF8{};
        if constexpr(F==12){
            // dense_batch<8,12> scales two 8-element partial products
            // before min correction. Combining 32 terms would change rounding.
            int pair=(u/4)&3,col=u&3;
            auto b=w+(r*2+u/16)*144;
            auto sc=b+4;
            DF8 corr={};
            #pragma unroll
            for(int p=0;p<2;p++){
                int g=pair*2+p;
                int scale=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
                int mn=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
                const auto& a=x[l%16*16+8*(u/16)+g];
                D4 av={},bv={};
                int sx=0;
                #pragma unroll
                for(int j=0;j<2;j++){
                    av[j]=a.qs[col+j*4];
                    bv[j]=(load_u32_unaligned(b+16+pair*32+4*col+j*16)>>(p*4))&0x0f0f0f0fu;
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[j],sx,false);
                }
                D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv,D8{},false);
                #pragma unroll
                for(int j=0;j<8;j++){
                    int t=2*j+l/16;
                    float d=__shfl(a.d,t);
                    value[j]+=d*float(dot[j]*scale);
                    corr[j]+=d*float(__shfl(sx,t)*mn);
                }
            }
            #pragma unroll
            for(int j=0;j<8;j++)value[j]=fmaf(load_f16_align2(b),value[j],-load_f16_align2(b+2)*corr[j]);
        }else{
            #pragma unroll 1
            for(int t=u;t<NB;t+=32){
                int g=t&7;
                auto b=w+(r*(NB/8)+t/8)*S;
                const auto& a=x[l%16*NB+t];
                unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
                D8 dot={};
                #pragma unroll
                for(int h=0;h<2;h++){
                    D4 av,bv;
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        int k=4*h+j;
                        av[j]=a.qs[k];
                        if constexpr(F==18){
                            unsigned signs=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                            bv[j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(signs>>(4*(k&1)))&15u);
                        }else if constexpr(F==23){
                            bv[j]=iq4_lookup(load_u32_unaligned(b+8+16*g+4*j)>>(4*h));
                        }else{
                            unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                            unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                            bv[j]=q4_bw_negate_bytes4(q,s);
                        }
                    }
                    dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv,dot,false);
                }
                int scale=F==23 ? ((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32 :
                          F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
                #pragma unroll
                for(int j=0;j<8;j++){
                    int v=F==18?(scale*dot[j]+dot[j]/2)/2:scale*dot[j];
                    value[j]=fmaf(load_f16_align2(b)*__shfl(a.d,2*j+l/16),float(v),value[j]);
                }
            }
        }
        if(!(i&1))tree[0]=value;
        else if(!(i&2))tree[1]=tree[0]+value;
        else if(!(i&4))tree[2]=tree[1]+(tree[0]+value);
        else if(!(i&8))tree[3]=tree[2]+(tree[1]+(tree[0]+value));
        else{
            value=tree[3]+(tree[2]+(tree[1]+(tree[0]+value)));
            if constexpr(F==12 || K==2048){
                if(i==15)tree[4]=value;
                else value=tree[4]+value;
            }
        }
    }

    // Gate/Up has only 512 channels. Split the bit-reversed traversal
    // across four waves at subtree boundaries, then join adjacent pairs.
    if constexpr(K==2048){
        __shared__ float parts[4][8][32];
        int wave=threadIdx.x/32;
        #pragma unroll
        for(int j=0;j<8;j++)parts[wave][j][l]=tree[3][j];
        __syncthreads();
        if(wave)return;
        #pragma unroll
        for(int j=0;j<8;j++)
            value[j]=(parts[0][j][l]+parts[1][j][l])+(parts[2][j][l]+parts[3][j][l]);
    }
    for(int j=0;j<8;j++)out[(2*j+l/16)*N+r]=value[j];
}

template<int F,int K>
__device__ __forceinline__ void expert_pair(const uint8_t* w,const Q8ActBlock* x,float* out,
        int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z,count=map[3*slots]&65535;
    if(p>=count)return;
    int d=map[p],e=d&255,start=(d>>8)&65535;
    w+=size_t(e)*stride;
    x+=start*(K/32);
    out+=start*rows;
    if(d>>24==8){
        int first=p;
        while(first && (map[first-1]&255)==e)--first;
        int odd=(p-first)&1,next=p+1-odd,end=slots+start+15-8*odd;
        if(next<count && (map[next]&255)==e && map[next]>>24==8 && map[end]!=map[end-1]){
            if(!odd)expert16<F,K>(w,x,out);
            return;
        }
        moe_dot<8>(w,F,x,out,cols,rows);
    }else if(d>>24==4)moe_dot<4>(w,F,x,out,cols,rows);
    else moe_dot<2>(w,F,x,out,cols,rows);
}
#define EXPS(name,F,K) extern "C" __global__ void name(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){expert_pair<F,K>(w,in,out,k,n,map,stride,slots);}
EXPS(gu_iq3xxs,18,2048)
EXPS(gu_iq3s,21,2048)
EXPS(gu_iq4xs,23,2048)
EXPS(down_iq4xs,23,512)
EXPS(down_q4k,12,512)
EXPS(down_iq3s,21,512)
#undef EXPS

// Phase 3-B: Fast non-ordered INT8 WMMA expert kernel for QWEN4_PREFILL_FAST_WMMA=1.
// Eliminates bit-reversed tree[5] and Gate/Up 4-wave Split-K LDS overhead; all 4 waves compute 64 rows/block.
template<int F, int K>
__device__ __forceinline__ void expert16_fast(const uint8_t* w,const Q8ActBlock* x,float* out){
    constexpr int N=1048576/K, NB=K/32, S=F==18?98:F==21?110:F==23?136:144;
    const int l=threadIdx.x&31, r=(blockIdx.x*4+threadIdx.x/32)*16+l%16;
    if(r>=N)return;
    DF8 total={};
    if constexpr(F==12){
        #pragma unroll 1
        for(int blk=0;blk<NB/8;++blk){
            auto b=w+(r*(NB/8)+blk)*144;
            auto sc=b+4;
            DF8 vsum={}, csum={};
            #pragma unroll 1
            for(int pair=0;pair<4;++pair){
                #pragma unroll 1
                for(int p=0;p<2;++p){
                    int g=pair*2+p;
                    int scale=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
                    int mn=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
                    const auto& a=x[l%16*NB+blk*8+g];
                    D8 dot={};
                    int sx=0;
                    #pragma unroll
                    for(int h=0;h<2;++h){
                        D4 av,bv;
                        #pragma unroll
                        for(int j=0;j<4;++j){
                            av[j]=a.qs[4*h+j];
                            bv[j]=(load_u32_unaligned(b+16+pair*32+4*j+h*16)>>(p*4))&0x0f0f0f0fu;
                            sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[j],sx,false);
                        }
                        dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv,dot,false);
                    }
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        int t=2*j+l/16;
                        float d=__shfl(a.d,t);
                        vsum[j]+=d*float(dot[j]*scale);
                        csum[j]+=d*float(__shfl(sx,t)*mn);
                    }
                }
            }
            const float bd=load_f16_align2(b), bm=load_f16_align2(b+2);
            #pragma unroll
            for(int j=0;j<8;++j) total[j]=fmaf(bd,vsum[j],fmaf(-bm,csum[j],total[j]));
        }
    }else{
        #pragma unroll 1
        for(int t=0;t<NB;++t){
            int g=t&7;
            auto b=w+(r*(NB/8)+t/8)*S;
            const auto& a=x[l%16*NB+t];
            unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
            D8 dot={};
            #pragma unroll
            for(int h=0;h<2;++h){
                D4 av,bv;
                #pragma unroll
                for(int j=0;j<4;++j){
                    int k=4*h+j;
                    av[j]=a.qs[k];
                    if constexpr(F==18){
                        unsigned signs=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                        bv[j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(signs>>(4*(k&1)))&15u);
                    }else if constexpr(F==23){
                        bv[j]=iq4_lookup(load_u32_unaligned(b+8+16*g+4*j)>>(4*h));
                    }else{
                        unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                        unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                        bv[j]=q4_bw_negate_bytes4(q,s);
                    }
                }
                dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv,dot,false);
            }
            int scale=F==23 ? ((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32 :
                      F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
            const float bd=load_f16_align2(b);
            #pragma unroll
            for(int j=0;j<8;++j){
                int v=F==18?(scale*dot[j]+dot[j]/2)/2:scale*dot[j];
                total[j]=fmaf(bd*__shfl(a.d,2*j+l/16),float(v),total[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<8;++j) out[(2*j+l/16)*N+r]=total[j];
}

template<int F,int K>
__device__ __forceinline__ void expert_pair_fast(const uint8_t* w,const Q8ActBlock* x,float* out,
        int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z,count=map[3*slots]&65535;
    if(p>=count)return;
    int d=map[p],e=d&255,start=(d>>8)&65535;
    w+=size_t(e)*stride;
    x+=start*(K/32);
    out+=start*rows;
    if(d>>24==8){
        int first=p;
        while(first && (map[first-1]&255)==e)--first;
        int odd=(p-first)&1,next=p+1-odd,end=slots+start+15-8*odd;
        if(next<count && (map[next]&255)==e && map[next]>>24==8 && map[end]!=map[end-1]){
            if(!odd)expert16_fast<F,K>(w,x,out);
            return;
        }
        moe_dot<8>(w,F,x,out,cols,rows);
    }else if(d>>24==4)moe_dot<4>(w,F,x,out,cols,rows);
    else moe_dot<2>(w,F,x,out,cols,rows);
}
#define EXPS_FAST(name,F,K) extern "C" __global__ void name##_fast(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){expert_pair_fast<F,K>(w,in,out,k,n,map,stride,slots);}
EXPS_FAST(gu_iq3xxs,18,2048)
EXPS_FAST(gu_iq3s,21,2048)
EXPS_FAST(gu_iq4xs,23,2048)
EXPS_FAST(down_iq4xs,23,512)
EXPS_FAST(down_q4k,12,512)
EXPS_FAST(down_iq3s,21,512)
#undef EXPS_FAST
#endif
#endif
// B-3c: the KV group has 8 queries. Keep the B-3b four XOR trees per query.
// A wave owns 4 heads and one time position. Masking still follows this pass.
#ifdef __gfx1100__
extern "C" __global__ void batch_score_shared(const float* q,const __half* k,
        const int* pos,float* scores,int cap,float scale){
    const int lane=threadIdx.x%32, h=blockIdx.z*16+4*blockIdx.y;
    const int n=*pos+blockIdx.z+1;
    float2 query[4][4];
    #pragma unroll
    for(int a=0;a<4;a++)
        #pragma unroll
        for(int i=0;i<4;i++)
            query[a][i]=reinterpret_cast<const float2*>(q)[(h+a)*128+i*32+lane];
    for(int t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4){
        float2 key[4];
        #pragma unroll
        for(int i=0;i<4;i++)
            key[i]=__half22float2(reinterpret_cast<const __half2*>(k)[(t*2+blockIdx.y/2)*128+i*32+lane]);
        #pragma unroll
        for(int a=0;a<4;a++){
            float v[4];
            #pragma unroll
            for(int i=0;i<4;i++)
                v[i]=fmaf(query[a][i].y,key[i].y,query[a][i].x*key[i].x);
            #pragma unroll
            for(int delta=16;delta;delta>>=1)
                #pragma unroll
                for(int i=0;i<4;i++)v[i]+=__shfl_xor(v[i],delta,32);
            if(!lane)scores[(h+a)*cap+t]=((v[0]+v[2])+(v[1]+v[3]))*scale;
        }
    }
}

// Keep both half accumulators and both FP32 trees. Each V pair serves
// two heads. The sparse mask has already zeroed unselected probabilities.
template<int Heads,bool Skip>
__device__ __forceinline__ void b4_values(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    __shared__ float row[2][32];
    const int h=blockIdx.z*16+Heads*blockIdx.y;
    const int d=threadIdx.x,lane=d&31,j=4*(d/32),first=blockIdx.x*32+j;
    const int n=pos[blockIdx.z]+1,padded=((n+255)/256)*256,passes=(padded+511)/512;
    const int waves=(padded+64*passes-1)/(64*passes);
    float partial[2][4]={};
    for(int w=0;w<waves;w++){
        __half2 acc[2][4];
        #pragma unroll
        for(int a=0;a<Heads;a++)
            #pragma unroll
            for(int r=0;r<4;r++) acc[a][r]=__float2half2_rn(0.f);
        for(int t=2*(32*w+lane);t<n;t+=waves*64){
            __half2 prob[2];
            bool zero=true;
            #pragma unroll
            for(int a=0;a<Heads;a++){
                const float2 p=reinterpret_cast<const float2*>(probs)[((h+a)*cap+t)/2];
                zero=zero && p.x==0.f && (t+1>=n || p.y==0.f);
                prob[a]=__floats2half2_rn(p.x,t+1<n?p.y:0.f);
            }
            if(Skip && zero)continue;
            #pragma unroll
            for(int r=0;r<4;r++){
                const __half2 pair=v[(blockIdx.y*Heads/8*dim+first+r)*(cap/2)+t/2];
                #pragma unroll
                for(int a=0;a<Heads;a++)acc[a][r]=__hfma2(pair,prob[a],acc[a][r]);
            }
        }
        #pragma unroll
        for(int a=0;a<Heads;a++)
            #pragma unroll
            for(int r=0;r<4;r++){
                float s=wave_reduce_sum(__low2float(acc[a][r])+__high2float(acc[a][r]));
                if(lane==w)partial[a][r]=s;
            }
    }
    #pragma unroll
    for(int a=0;a<Heads;a++)
        #pragma unroll
        for(int r=0;r<4;r++){
            float s=wave_reduce_sum(partial[a][r]);
            if(!lane)row[a][j+r]=s*sigmoid_f32(gate[(h+a)*dim+first+r]);
        }
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Heads;a++)pack_gqa_head(row[a],output,(h+a)*gridDim.x+blockIdx.x,d,32);
}
extern "C" __global__ void batch_value_shared(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    b4_values<2,false>(probs,gate,v,pos,output,kv,dim,cap);
}
extern "C" __global__ void batch_v_skip(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    b4_values<1,true>(probs,gate,v,pos,output,kv,dim,cap);
}
extern "C" __global__ void batch_v_both(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    b4_values<2,true>(probs,gate,v,pos,output,kv,dim,cap);
}
extern "C" __global__ void batch_score_skip(
    const float* q, const __half* k, const int* pos, float* scores,
    int capacity, float scale, const int* keep) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.z*16 + blockIdx.y;
    const int n = *pos + blockIdx.z + 1;
    float2 query[4];
    #pragma unroll
    for (int i=0;i<4;++i)
        query[i]=reinterpret_cast<const float2*>(q)[h*128+i*32+lane];
    for (int t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4) {
        // Only complete pools participate. The unfinished causal tail stays live.
        if(n/4>512 && t/4<n/4 && !keep[blockIdx.z*1024+t/4]){
            if(!lane)scores[h*capacity+t]=-INFINITY;
            continue;
        }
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
// Preserve every logical lane and both reductions, including positive zeros.
extern "C" __global__ void batch_prob_skip(float* buf,const int* pos,int capacity){
    __shared__ float shared[32];
    const int dim=blockDim.x,d=threadIdx.x,lane=d&31,n=*pos+blockIdx.z+1;
    float* scores=buf+(blockIdx.z*gridDim.x+blockIdx.x)*capacity;
    const int nw = dim/32;
    float peak = -INFINITY;
    for (int t=d; t<n; t+=dim) peak = fmaxf(peak, scores[t]);
    for (int mask=16; mask; mask>>=1) peak=fmaxf(peak,__shfl_xor(peak,mask,32));
    if (!lane) shared[d/32]=peak;
    __syncthreads();
    peak = lane<nw ? shared[lane] : -INFINITY;
    for (int mask=16; mask; mask>>=1) peak=fmaxf(peak,__shfl_xor(peak,mask,32));
    __syncthreads();

    // Reproduce the reduction tree for the padded GGML KV length.
    const int logical = n <= 256 ? 256 : n <= 512 ? 512 : 1024;
    for (int i=d;i<logical;i+=dim) {
        float sum=0;
        for(int t=i;t<n;t+=logical){
            scores[t]=scores[t]==-INFINITY ? 0.f : expf(scores[t]-peak);
            sum+=scores[t];
        }
        sum=wave_reduce_sum(sum);
        if(!lane) shared[i/32]=sum;
    }
    __syncthreads();
    float inv=1.f/wave_reduce_sum(lane<logical/32?shared[lane]:0.f);
    for(int t=d;t<n;t+=dim) scores[t]=scores[t]*inv;
    __syncthreads();
    // Store FP32 before rounding the probability to half, including ties.
    for(int t=d;t<n;t+=dim) scores[t]=__half2float(__float2half(scores[t]));
}

// Two adjacent output rows share each Q8_1 input. Both K sizes have
// exactly one contribution per active logical wave in dense_batch_16_8.
template<int NB,int Tile>
__device__ __forceinline__ void shared_pair(const uint8_t* w,const Q8ActBlock* x,float* out,int m){
    // Round the single-block dot contribution before folding logical waves.
    #pragma clang fp contract(off)
    constexpr int N=NB==64?512:2048;
    int row=blockIdx.x*8+2*(threadIdx.x/32),lane=threadIdx.x&31,j=2*(lane&3);
    int start=blockIdx.y*Tile,first=min(start,m-Tile);
    float sums[2][Tile]={};
    #pragma unroll 2
    for(int b=lane/4;b<NB;b+=8){
        uint32_t lo[2],hi[2];float dw[2];
        #pragma unroll
        for(int r=0;r<2;r++){
            const auto* p=w+((row+r)*NB+b)*34;
            dw[r]=load_f16_align2(p);
            lo[r]=load_u32_align2(p+2+j*4);
            hi[r]=load_u32_align2(p+6+j*4);
        }
        #pragma unroll
        for(int t=0;t<Tile;t++){
            const auto& a=x[(first+t)*NB+b];
            #pragma unroll
            for(int r=0;r<2;r++){
                int dot=__builtin_amdgcn_sudot4(true,lo[r],true,a.qs[j],0,false);
                dot=__builtin_amdgcn_sudot4(true,hi[r],true,a.qs[j+1],dot,false);
                float term=(dw[r]*a.d)*float(dot);
                sums[r][t]+=term;
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        #pragma unroll
        for(int t=0;t<Tile;t++){
            float f=wave_reduce_sum(sums[r][t]);
            if(!lane && first+t>=start) out[(first+t)*N+row+r]=f;
        }
    }
}
extern "C" __global__ void batch_pair_16_8(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<16,8>(w,x,out,m);}
extern "C" __global__ void batch_pair_16_16(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<16,16>(w,x,out,m);}
extern "C" __global__ void batch_pair_64_8(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<64,8>(w,x,out,m);}
extern "C" __global__ void batch_pair_64_16(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<64,16>(w,x,out,m);}
#endif

#ifdef __gfx1100__
extern "C" __global__ void moe_tiles16(const int* ids,int* map,int slots,int width){
    __shared__ int cursor[256], order[4096], tiles, padded;
    int e=threadIdx.x;
    cursor[e]=0;
    if(!e)tiles=padded=0;
    __syncthreads();
    for(int i=e;i<slots;i+=256)atomicAdd(cursor+ids[i],1);
    __syncthreads();
    int n=cursor[e], first=n;
    for(int shift=1;shift<256;shift*=2){
        int add=e>=shift?cursor[e-shift]:0;
        __syncthreads();
        first+=add;
        cursor[e]=first;
        __syncthreads();
    }
    first-=n;
    cursor[e]=first;
    __syncthreads();
    for(int i=e;i<slots;i+=256)order[atomicAdd(cursor+ids[i],1)]=i;
    __syncthreads();
    // Reserve consecutive tiles per expert. Round just the last tile
    // up to 2/4/8. Padded rows <= 2*slots, descriptors <= slots.
    if(n){
        // Full 16s, at most one 8, then the conventional padded tail.
        int full=n/16, rem=n%16, extra=rem>8, tail=rem-8*extra;
        int count=full+extra+(tail!=0);
        int last=!tail?0:tail<=2?2:tail<=4?4:8;
        int base=atomicAdd(&padded,full*16+8*extra+last);
        int desc=atomicAdd(&tiles,count);
        for(int j=0;j<full;j++)
            map[desc+j]=e|((base+j*16)<<8)|(16<<24);
        if(extra)map[desc+full]=e|((base+full*16)<<8)|(8<<24);
        if(tail)map[desc+count-1]=e|((base+full*16+8*extra)<<8)|(last<<24);
        for(int i=0;i<full*16+8*extra+last;i++){
            int slot=order[first+min(i,n-1)];
            map[slots+base+i]=slot;
            if(i<n)map[3*slots+1+slot]=base+i;
        }
    }
    __syncthreads();
    if(!e)map[3*slots]=tiles|(padded<<16);
}

extern "C" __global__ void moe_project16(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int desc=map[p], start=(desc>>8)&65535;
    w+=size_t(desc&255)*stride;
    in+=size_t(start)*(cols/32);
    out+=size_t(start)*rows;
    switch(desc>>24){
        case 2:moe_dot<2>(w,fmt,in,out,cols,rows);break;
        case 4:moe_dot<4>(w,fmt,in,out,cols,rows);break;
        case 16:moe_dot<16>(w,fmt,in,out,cols,rows);break;
        case 8:moe_dot<8>(w,fmt,in,out,cols,rows);break;
    }
}

#endif
// Step B-3a: Bit-exact multi-row tiles for HC down/up, PLE/Indexer BF16, and MoE router.
// Each kernel preserves the exact FP32 accumulation and wave reduction order of its width-1 baseline.
template<int Tile>
__device__ __forceinline__ void hc_down_tile_impl(const uint8_t* weights,const Q8ActBlock* x,
        float* low,int cols,int rank,int hc,int m){
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const int rows=rank+hc;
    if(row>=rows)return;
    const int lane=threadIdx.x&31;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const int nb=cols/32, j=2*(lane&3);
    x+=size_t(first)*nb;
    float sum[Tile]={};
    for(int wave=0;wave<8;wave++){
        float local[Tile]={};
        for(int b=wave*8+lane/4;b<nb;b+=64){
            const auto* w=weights+(size_t(row)*nb+b)*34;
            const uint32_t lo=load_u32_align2(w+2+4*j);
            const uint32_t hi=load_u32_align2(w+6+4*j);
            const float dw=load_f16_align2(w);
            #pragma unroll
            for(int t=0;t<Tile;t++){
                const auto& a=x[t*nb+b];
                int dot=__builtin_amdgcn_sudot4(true,lo,true,a.qs[j],0,false);
                dot=__builtin_amdgcn_sudot4(true,hi,true,a.qs[j+1],dot,false);
                local[t]+=(dw*a.d)*float(dot);
            }
        }
        #pragma unroll
        for(int t=0;t<Tile;t++) sum[t]+=local[t];
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float v=wave_reduce_sum(sum[t])/hc;
        const int tok=first+t;
        if(!lane && tok>=start){
            if(row<rank) low[tok*rank+row]=silu_f32(v);
            else low[m*rank+tok*hc+(row-rank)]=2.f*sigmoid_f32(v);
        }
    }
}

template<int Tile>
__device__ __forceinline__ void hc_up_tile_impl(const uint8_t* weights,const Q8ActBlock* x,
        float* gates,int cols,int rows,int m){
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return;
    const int lane=threadIdx.x&31;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const int nb=cols/32, j=2*(lane&3);
    x+=size_t(first)*nb;
    float sum[Tile]={};
    for(int b=lane/4;b<nb;b+=64){
        const auto* w=weights+(size_t(row)*nb+b)*34;
        const uint32_t lo=load_u32_align2(w+2+4*j);
        const uint32_t hi=load_u32_align2(w+6+4*j);
        const float dw=load_f16_align2(w);
        #pragma unroll
        for(int t=0;t<Tile;t++){
            const auto& a=x[t*nb+b];
            int dot=__builtin_amdgcn_sudot4(true,lo,true,a.qs[j],0,false);
            dot=__builtin_amdgcn_sudot4(true,hi,true,a.qs[j+1],dot,false);
            sum[t]+=(dw*a.d)*float(dot);
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float v=wave_reduce_sum(sum[t]);
        const int tok=first+t;
        if(!lane && tok>=start) gates[size_t(tok)*rows+row]=v;
    }
}

template<int Tile>
__device__ __forceinline__ void ple_bf16_tile_impl(const uint16_t* w,const float* x,
        float* out,int cols,int rows,int m){
    const int r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, l=threadIdx.x&31;
    if(r>=rows)return;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    x+=size_t(first)*cols;
    const uint16_t* wr=w+size_t(r)*cols;
    float v[Tile]={};
    for(int wave=0;wave<8;wave++){
        float part[Tile]={};
        for(int i=2*(wave*32+l);i<cols;i+=512){
            const float w0=__uint_as_float(unsigned(wr[i])<<16);
            const float w1=__uint_as_float(unsigned(wr[i+1])<<16);
            #pragma unroll
            for(int t=0;t<Tile;t++){
                part[t]=fmaf(w0,x[size_t(t)*cols+i],part[t]);
                part[t]=fmaf(w1,x[size_t(t)*cols+i+1],part[t]);
            }
        }
        #pragma unroll
        for(int t=0;t<Tile;t++){
            const float u=wave_reduce_sum(part[t]);
            if(l==wave) v[t]=u;
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float u=wave_reduce_sum(v[t]);
        const int tok=first+t;
        if(!l && tok>=start) out[size_t(tok)*rows+r]=u;
    }
}

template<int Tile>
__device__ __forceinline__ void q4_router_tile_impl(const float* router,const float* shared_w,
        const float* x,float* scores,int dim,int experts,int m){
    __shared__ float sums[Tile][8];
    const int t=threadIdx.x, row=blockIdx.x;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const float* w=row==experts?shared_w:router+size_t(row)*dim;
    x+=size_t(first)*dim;
    float v[Tile]={};
    #pragma unroll 4
    for(int j=t*2;j<dim;j+=512){
        const float w0=w[j], w1=w[j+1];
        #pragma unroll
        for(int k=0;k<Tile;k++){
            v[k]=fmaf(x[size_t(k)*dim+j],w0,v[k]);
            v[k]=fmaf(x[size_t(k)*dim+j+1],w1,v[k]);
        }
    }
    #pragma unroll
    for(int k=0;k<Tile;k++){
        const float u=wave_reduce_sum(v[k]);
        if(!(t&31)) sums[k][t>>5]=u;
    }
    __syncthreads();
    if(t<Tile){
        const int tok=first+t;
        if(tok>=start){
            scores[size_t(tok)*(experts+1)+row]=
                ((sums[t][0]+sums[t][4])+(sums[t][2]+sums[t][6]))
               +((sums[t][1]+sums[t][5])+(sums[t][3]+sums[t][7]));
        }
    }
}

#define B3_TILES(T) \
extern "C" __global__ DENSE_BLOCK_LIMIT void hc_down_tile_##T(const uint8_t* w,const Q8ActBlock* x, \
        float* low,int cols,int rank,int hc,int m){ hc_down_tile_impl<T>(w,x,low,cols,rank,hc,m); } \
extern "C" __global__ DENSE_BLOCK_LIMIT void hc_up_tile_##T(const uint8_t* w,const Q8ActBlock* x, \
        float* gates,int cols,int rows,int m){ hc_up_tile_impl<T>(w,x,gates,cols,rows,m); } \
extern "C" __global__ DENSE_BLOCK_LIMIT void ple_bf16_tile_##T(const uint16_t* w,const float* x, \
        float* out,int cols,int rows,int m){ ple_bf16_tile_impl<T>(w,x,out,cols,rows,m); } \
extern "C" __global__ DENSE_BLOCK_LIMIT void q4_router_tile_##T(const float* router,const float* shared_w, \
        const float* x,float* scores,int dim,int experts,int m){ q4_router_tile_impl<T>(router,shared_w,x,scores,dim,experts,m); }
B3_TILES(8)
B3_TILES(16)
#undef B3_TILES
#endif

extern "C" __global__ void batch_scatter(const float* paired,float* out,const int* inverse,int rows,int top,int slots){
    int i=blockIdx.y;
    if(i>=slots){
        for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<rows;j+=gridDim.x*blockDim.x)
            out[((i-slots)*(top+1)+top)*rows+j]=paired[(slots+i)*rows+j];
        return;
    }
    for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<rows;j+=gridDim.x*blockDim.x)
        out[(i+i/top)*rows+j]=paired[inverse[i]*rows+j];
}

extern "C" __global__ void batch_shared(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,int top,int down){
    int row=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x&7;
    if(row>=rows)return;
    int r=blockIdx.y,slot=r*(top+1)+top;
    float v=dot_row_any(fmt,w,row,in+(down?slot:r)*(cols/32),cols,lane);
    if(!lane)out[slot*rows+row]=v;
}

// Convert V to contiguous time pairs only for wide prompt batches.
// The original KV layout remains authoritative for decode and restoration.
extern "C" __global__ void batch_v_pairs(const __half* v,__half2* pairs,
                                       int stride,int n,int capacity){
    const int j=blockIdx.x*blockDim.x+threadIdx.x,t=2*blockIdx.y;
    if(j<stride) pairs[j*(capacity/2)+t/2]=__halves2half2(
        v[t*stride+j],t+1<n?v[(t+1)*stride+j]:__float2half(0.f));
}
