// gfx1102 defaults to a 1024-thread limit, forcing VGPR spills in the wide tiles.
// These projection kernels launch at most 256 threads per block.
#if defined(__gfx1102__)
#define DENSE_BLOCK_LIMIT __launch_bounds__(256)
#else
#define DENSE_BLOCK_LIMIT
#endif
// Build with the matching llama.cpp ggml/src include directory for IQ tables.
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#ifndef QWEN4_FORWARD
#define QWEN_PREFIX_STATE
#endif
#include "qwen35.hip"

extern "C" __global__ void dense_embed(const uint8_t* w, const int* ids, float* out, int cols, int vocab) {
    const int id=ids[blockIdx.y], c=blockIdx.x*256+threadIdx.x;
    if(id<0 || id>=vocab || c>=cols) return;
    const auto* b=w+(size_t(id)*(cols/256)+blockIdx.x)*144;
    const int g=threadIdx.x/32;
    const auto* sc=b+4;
    const int s=g<4 ? sc[g]&63 : (sc[g+4]&15)|((sc[g-4]>>6)<<4);
    const int m=g<4 ? sc[g+4]&63 : (sc[g+4]>>4)|((sc[g]>>6)<<4);
    int q=(b[16+32*(g/2)+(c&31)]>>(4*(g&1)))&15;
    out[size_t(blockIdx.y)*cols+c]=load_f16_align2(b)*float(s*q)-load_f16_align2(b+2)*float(m);
}

// Each lane handles four consecutive coefficients in a 32-element group.
template<int Tile>
__device__ static __forceinline__ void dense_iq_rows(const uint8_t* w,int fmt,const Q8ActBlock* x,int nb,int lane,float* acc) {
    for(int g=0;g<nb;g++) {
        const int l=g&7;
        uint32_t q=0;
        float d;
        if(fmt==23 || fmt==20) {
            const auto* b=fmt==23?w+136*(g/8):w+18*g;
            d=load_f16_align2(b);
            if(fmt==23) {
                int lo=(b[4+l/2]>>(4*(l&1)))&15;
                int hi=(b[2+l/4]>>(2*(l&3)))&3;
                d*=float(lo+16*hi-32);
            }
            const auto* qs=b+(fmt==23?8+l*16:2)+4*(lane&3);
            #pragma unroll
            for(int j=0;j<4;j++)
                q|=uint32_t(uint8_t(kvalues_iq4nl[(qs[j]>>(4*(lane>>2)))&15]))<<(8*j);
        } else if(fmt==21) {
            const auto* b=w+110*(g/8);
            d=load_f16_align2(b)*(1+2*((b[106+l/2]>>(4*(l&1)))&15));
            q=iq3s_grid[b[2+8*l+lane]+256*((b[66+l]>>lane)&1)];
            const int signs=b[74+4*l+lane/2]>>(4*(lane&1));
            #pragma unroll
            for(int j=0;j<4;j++) if(signs&(1<<j)) q^=(uint32_t((-(q>>(8*j)))^(q>>(8*j)))&255)<<(8*j);
        } else {
            const auto* b=w+110*(g/8);
            int k=2*l+lane/4;
            int sc=((b[96+k%8]>>(4*(k/8)))&15)+16*((b[104+k%4]>>(2*(k/4)))&3)-32;
            d=load_f16_align2(b+108)*sc;
            #pragma unroll
            for(int j=0;j<4;j++) {
                int i=4*lane+j;
                int v=((b[32+32*(l/4)+i]>>(2*(l&3)))&3)-((b[i]&(1<<l))?0:4);
                q|=uint32_t(uint8_t(v))<<(8*j);
            }
        }
        #pragma unroll
        for (int t=0;t<Tile;++t) {
            const auto& a=x[t*nb+g];
            int dot=__builtin_amdgcn_sudot4(true,q,true,a.qs[lane],0,false);
            acc[t]=fmaf(d*a.d,float(dot),acc[t]);
        }
    }
    #pragma unroll
    for (int t=0;t<Tile;++t) acc[t]=sub8_reduce_sum(acc[t]);
}

extern "C" __global__ void dense_proj(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,
        int cols,int rows,const float* residual,int op) {
    const int row=blockIdx.x*16+threadIdx.x/8, lane=threadIdx.x&7;
    if(row>=rows) return;
    int nb=cols/32;
    const auto* x=in+size_t(blockIdx.y)*nb;
    float sum;
    if(fmt==11 || fmt==20 || fmt==21 || fmt==23) {
        int stride=fmt==20?nb*18:nb/8*(fmt==23?136:110);
        sum=0;
        dense_iq_rows<1>(w+size_t(row)*stride,fmt,x,nb,lane,&sum);
    } else sum=dot_row_any(fmt,w,row,x,cols,lane);
    if(!lane) {
        size_t i=size_t(blockIdx.y)*rows+row;
        if(residual) sum+=residual[i];
        if(op==1) sum=sigmoid_f32(sum);
        if(op==2) sum=silu_f32(out[i])*sum;
        out[i]=sum;
    }
}
extern "C" __global__ void dense_decay(float* g,const float* a,const float* dt,int n) {
    int h=threadIdx.x;
    if(h<n) {
        int i=blockIdx.y*n+h;
        g[i]=a[h]*softplus_f32(g[i]+dt[h]);
    }
}

extern "C" __global__ void dense_tap(const float* x,float* y,int width,int taps,int slot) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) y[(blockIdx.y*taps+slot)*width+i]=x[blockIdx.y*width+i];
}
__device__ static float dense_q4_at(const uint8_t* w,int row,int width,int c) {
    const auto* b=w+(size_t(row)*(width/256)+c/256)*144;
    int g=(c%256)/32;
    const auto* sc=b+4;
    int s=g<4 ? sc[g]&63 : (sc[g+4]&15)|((sc[g-4]>>6)<<4);
    int m=g<4 ? sc[g+4]&63 : (sc[g+4]>>4)|((sc[g]>>6)<<4);
    int q=(b[16+32*(g/2)+(c&31)]>>(4*(g&1)))&15;
    return load_f16_align2(b)*float(s*q)-load_f16_align2(b+2)*float(m);
}
extern "C" __global__ void dense_lattice(const float* logits,const int* ids,const float* gate,
        const uint8_t* pred,const uint8_t* succ,float* lattice,int vocab,int rank,int top,int anchor) {
    const int t=blockIdx.y+1, pair=blockIdx.x*blockDim.x+threadIdx.x;
    if(pair>=top*top)return;
    const int prior=t==1?anchor:ids[(t-1)*top+pair/top], id=ids[t*top+pair%top];
    float sum=0;
    for(int r=0;r<rank;r++) sum=fmaf(dense_q4_at(succ,id,rank,r),
        gate[t*rank+r]*dense_q4_at(pred,prior,rank,r),sum);
    lattice[(t-1)*top*top+pair]=sum+logits[t*vocab+id];
}

// Nonlinear IQ4 codebook packed little-endian, identical to kvalues_iq4nl.
// v_perm selects four signed bytes at once from two 8-byte halves.
__device__ static __forceinline__ uint32_t iq4_lookup(uint32_t idx) {
    uint32_t sel = idx & 0x07070707u;
    uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    uint32_t mask = ((idx >> 3) & 0x01010101u) * 255u;
    return (hi & mask) | (lo & ~mask);
}

__device__ static __forceinline__ void dense_store(float* out, int row, float value,
        const float* residual, int op) {
    if (residual) value += residual[row];
    if (op == 1) value = sigmoid_f32(value);
    if (op == 2) value = silu_f32(out[row]) * value;
    out[row] = value;
}

// Preserve the sequential FMA chain of each of the eight lanes. Unroll
// across the scale groups to overlap independent loads and integer work.
template<int Tile>
__device__ static __forceinline__ void iq4_tile(const uint8_t* weights, int fmt,
        const Q8ActBlock* x, float* out, int cols, int rows, const float* residual, int op) {
    const int row = blockIdx.x*(blockDim.x/8) + threadIdx.x/8;
    const int lane = threadIdx.x & 7;
    if (row >= rows) return;
    const int blocks = cols/256;
    const int stride = fmt == 23 ? 136 : 144;
    const auto* w = weights + size_t(row)*blocks*stride;
    float sum[Tile] = {};
    for (int b=0; b<blocks; ++b) {
        const auto* p = w + b*stride;
        const uint32_t scales = fmt==23 ? load_u32_unaligned(p+4) : 0;
        const int high = fmt==23 ? (p[2] | (int(p[3])<<8)) : 0;
        #pragma unroll
        for (int j=0; j<8; ++j) {
            const auto* q = fmt==23 ? p+8+j*16 : p+2+j*18;
            const uint32_t raw = load_u32_unaligned(q+4*(lane&3));
            const uint32_t v = iq4_lookup(raw >> (4*(lane/4)));
            const int scale = int((scales>>(4*j))&15) + 16*((high>>(2*j))&3) - 32;
            const float d = fmt==23 ? load_f16_align2(p)*scale : load_f16_align2(p+j*18);
            #pragma unroll
            for (int t=0; t<Tile; ++t) {
                const auto& a = x[8*(t*blocks+b)+j];
                int dot = __builtin_amdgcn_sudot4(true,v,true,a.qs[lane],0,false);
                sum[t] = fmaf(d*a.d,float(dot),sum[t]);
            }
        }
    }
    #pragma unroll
    for (int t=0; t<Tile; ++t) {
        float value = sub8_reduce_sum(sum[t]);
        if (!lane) dense_store(out,t*rows+row,value,residual,op);
    }
}

extern "C" __global__ void dense_iq4_gemv(const uint8_t* weights, int fmt,
        const Q8ActBlock* x, float* out, int cols, int rows, const float* residual, int op) {
    iq4_tile<1>(weights,fmt,x,out,cols,rows,residual,op);
}

// Each lane owns one of the four ordered partials of dot_k_rows<...,1>.
// XOR 16/8 combines block parity and group pairs before sub8_reduce_sum.
template<bool Five>
__device__ static __forceinline__ float dense_k_wave(const uint8_t* row, const Q8ActBlock* x,
        int blocks, int lane) {
    const int pair = (lane>>2)&3;
    const int col = lane&3;
    float sum=0;
    for (int b=lane/16; b<blocks; b+=2) {
        const auto* w = row + b*(Five ? 176 : 144);
        const auto* sc = w+4;
        float weighted=0, correction=0;
        #pragma unroll
        for (int parity=0; parity<2; ++parity) {
            const int g = 2*pair+parity;
            const int scale = g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
            const int minimum = g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
            const auto& a=x[8*b+g];
            int dot=0, sx=0;
            #pragma unroll
            for(int i=col;i<8;i+=4) {
                const auto* q=w+16+4*i;
                uint32_t v=(load_u32_unaligned(q+(Five?32:0)+pair*32)>>(parity*4))&0x0f0f0f0fu;
                if(Five) v|=((load_u32_unaligned(q)>>g)&0x01010101u)<<4;
                dot=__builtin_amdgcn_sudot4(true,v,true,a.qs[i],dot,false);
                sx=__builtin_amdgcn_sudot4(true,0x01010101,true,a.qs[i],sx,false);
            }
            weighted += a.d*float(dot*scale);
            correction += a.d*float(sx*minimum);
        }
        sum += fmaf(load_f16_align2(w),weighted,-load_f16_align2(w+2)*correction);
    }
    return wave_reduce_sum(sum);
}

extern "C" __global__ void dense_k_gemv(const uint8_t* w, int fmt, const Q8ActBlock* x,
        float* out, int cols, int rows, const float* residual, int op) {
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (row>=rows) return;
    const int lane=threadIdx.x&31, blocks=cols/256;
    const auto* p=w+size_t(row)*blocks*(fmt==13?176:144);
    const float value=fmt==13 ? dense_k_wave<true>(p,x,blocks,lane) : dense_k_wave<false>(p,x,blocks,lane);
    if (!lane) dense_store(out,row,value,residual,op);
}

// The host dispatches only complete tiles. Every lane retains the same
// block order as dense_proj, broadcasting each decoded weight across tokens.
template<int Tile>
__device__ static __forceinline__ void dense_tile(const uint8_t* w,int fmt,
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op) {
    const int first=blockIdx.y*Tile;
    x+=size_t(first)*(cols/32);
    out+=size_t(first)*rows;
    if (residual) residual+=size_t(first)*rows;
    if (fmt==20 || fmt==23) {
        iq4_tile<Tile>(w,fmt,x,out,cols,rows,residual,op);
        return;
    }
    const int row=blockIdx.x*16+threadIdx.x/8, lane=threadIdx.x&7;
    if (row>=rows) return;
    const int n=cols/256;
    float sum[Tile]={};
    if (Tile<=4) {
        if (fmt==12) dot_k_rows<false,Tile>(w+size_t(row)*n*144,x,n,lane,sum);
        else if (fmt==13) dot_k_rows<true,Tile>(w+size_t(row)*n*176,x,n,lane,sum);
        else dense_iq_rows<Tile>(w+size_t(row)*n*110,fmt,x,cols/32,lane,sum);
    } else {
        dense_iq_rows<Tile>(w+size_t(row)*n*110,fmt,x,cols/32,lane,sum);
    }
    #pragma unroll
    for(int t=0;t<Tile;t++) if(!lane) dense_store(out,t*rows+row,sum[t],residual,op);
}

#define DENSE_TILE(T) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_tile_##T(const uint8_t* w,int fmt, \
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op) { \
    dense_tile<T>(w,fmt,x,out,cols,rows,residual,op); \
}
DENSE_TILE(2)
DENSE_TILE(4)
DENSE_TILE(8)
#undef DENSE_TILE

// Reconstruct just the accepted recurrent prefix from the pre-round snapshot.
// The untouched causal KV suffix is outside the next attention length.
extern "C" __global__ void dense_gdn_commit(
        const float* journal, const float* conv0, const float* state0,
        float* conv, float* state, int width, int used, int channels,
        int hk, int hv, int dim) {
    const int layer=blockIdx.y;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int key=hk*dim;
    const int stride=channels+key+hv+hv*dim;
    const auto* records=journal+size_t(layer)*width*stride;
    if (i<channels) {
        const size_t dst=(size_t(layer)*channels+i)*3;
        #pragma unroll
        for (int tap=0;tap<3;++tap) {
            int t=used+tap-3;
            conv[dst+tap]=t<0 ? conv0[dst+(t+3)] : records[t*stride+i];
        }
    }
    if (i>=hv*dim*dim) return;
    const size_t idx=size_t(layer)*hv*dim*dim+i;
    const int column=i/dim, head=column/dim;
    const int ki=(head%hk)*dim+i%dim;
    float val=state0[idx];
    for (int t=0;t<used;++t) {
        const auto* k=records+t*stride+channels;
        val=fmaf(k[key+head],val,k[ki]*k[key+hv+column]);
    }
    state[idx]=val;
}

// RDNA3 MMVQ order. One wave owns an output row. Each lane first completes
// an integer dot and applies the signed group scale before the FP32 FMA.
template<int Tile>
__device__ static __forceinline__ void dense_ordered(const uint8_t* w, int fmt,
        const Q8ActBlock* x, float* out, int cols, int rows, const float* residual, int op, int m=0) {
    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int start = blockIdx.y*Tile;
    const int first = m ? min(start,m-Tile) : start;
    const int nb = cols/32;
    x += size_t(first)*nb;
    float sum[Tile] = {};
    if (fmt == 20) {
        // IQ4_NL: two lanes per 32 values. Fold eight logical waves in order.
        const int j = (lane&1)*2;
        for (int wave=0; wave<8; ++wave) {
            float part[Tile] = {};
            for (int g=wave*16+lane/2; g<nb; g+=128) {
                const auto* b=w+(size_t(row)*nb+g)*18;
                const float d=load_f16_align2(b);
                uint32_t v[4];
                #pragma unroll
                for (int i=0;i<2;i++) {
                    const uint32_t q=load_u32_align2(b+2+4*(j+i));
                    v[i]=iq4_lookup(q);
                    v[i+2]=iq4_lookup(q>>4);
                }
                #pragma unroll
                for(int t=0;t<Tile;t++) {
                    const auto& a=x[t*nb+g];
                    int dot=0;
                    #pragma unroll
                    for(int i=0;i<4;i++)
                        dot=__builtin_amdgcn_sudot4(true,v[i],true,a.qs[j+(i&1)+4*(i/2)],dot,false);
                    part[t]=fmaf(d*a.d,float(dot),part[t]);
                }
            }
            #pragma unroll
            for(int t=0;t<Tile;t++) sum[t]+=part[t];
        }
    } else if (fmt == 11) {
        // Q3_K: one lane spans four scale groups within a 128-value half.
        const int j=2*(lane&3), half_idx=(lane>>2)&1;
        for(int block=lane/8;block<nb/8;block+=4) {
            const auto* b=w+(size_t(row)*(nb/8)+block)*110;
            float part[Tile]={};
            #pragma unroll
            for(int i=0;i<4;i++) {
                const int g=half_idx*4+i, k=2*g+j/4;
                const int sc=((b[96+k%8]>>(4*(k/8)))&15)+16*((b[104+k%4]>>(2*(k/4)))&3)-32;
                uint32_t v[2];
                #pragma unroll
                for(int l=0;l<2;l++) {
                    const int off=4*(j+l);
                    v[l]=((load_u32_align2(b+32+32*half_idx+off)>>(2*i))&0x03030303u)
                       | (((load_u32_align2(b+off)>>g)&0x01010101u)<<2);
                }
                #pragma unroll
                for(int t=0;t<Tile;t++) {
                    const auto& a=x[t*nb+8*block+g];
                    int dot=0;
                    #pragma unroll
                    for(int l=0;l<2;l++) {
                        dot=__builtin_amdgcn_sudot4(true,v[l],true,a.qs[j+l],dot,false);
                        dot=__builtin_amdgcn_sudot4(true,0xfcfcfcfcu,true,a.qs[j+l],dot,false);
                    }
                    part[t]=fmaf(a.d,float(dot*sc),part[t]);
                }
            }
            #pragma unroll
            for(int t=0;t<Tile;t++) sum[t]=fmaf(load_f16_align2(b+108),part[t],sum[t]);
        }
    } else {
        const int g=lane&7;
        for(int block=lane/8;block<nb/8;block+=4) {
            const auto* b=w+(size_t(row)*(nb/8)+block)*(fmt==23?136:110);
            const float d=load_f16_align2(b);
            int scale;
            uint32_t v[8];
            if(fmt==23) {
                scale=((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32;
                #pragma unroll
                for(int j=0;j<4;j++) {
                    const uint32_t q=load_u32_unaligned(b+8+16*g+4*j);
                    v[j]=iq4_lookup(q);
                    v[j+4]=iq4_lookup(q>>4);
                }
            } else {
                scale=1+2*((b[106+g/2]>>(4*(g&1)))&15);
                #pragma unroll
                for(int j=0;j<8;j++) {
                    const uint32_t q=iq3s_grid[b[2+8*g+j]+256*((b[66+g]>>j)&1)];
                    const int signs=b[74+4*g+j/2]>>(4*(j&1));
                    v[j]=0;
                    #pragma unroll
                    for(int i=0;i<4;i++) {
                        int c=(q>>(8*i))&255;
                        v[j]|=uint32_t(uint8_t(signs&(1<<i)?-c:c))<<(8*i);
                    }
                }
            }
            #pragma unroll
            for(int t=0;t<Tile;t++) {
                const auto& a=x[t*nb+8*block+g];
                int dot=0;
                #pragma unroll
                for(int j=0;j<8;j++) dot=__builtin_amdgcn_sudot4(true,v[j],true,a.qs[j],dot,false);
                sum[t]=fmaf(d*a.d,float(dot*scale),sum[t]);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++) {
        const float value=wave_reduce_sum(sum[t]);
        if(!lane && first+t>=start) dense_store(out,(first+t)*rows+row,value,residual,op);
    }
}

#define DENSE_ORDERED(T) \
extern "C" __global__ void dense_ordered_##T(const uint8_t* w,int fmt, \
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op) { \
    dense_ordered<T>(w,fmt,x,out,cols,rows,residual,op); \
}
DENSE_ORDERED(1)
DENSE_ORDERED(2)
DENSE_ORDERED(4)
#undef DENSE_ORDERED

// One Wave32 per output row. The four accumulators of dot_k_rows are
// distributed over lanes, retaining XOR 16,8,4,2,1 reduction order.
// Tile is the number of token rows sharing a decoded weight fragment.
template<int Tile, int Format>
__device__ static __forceinline__ void dense_batch(const uint8_t* weights,
        const Q8ActBlock* x, float* out, int cols, int rows, const float* residual, int op, int m) {
    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int start = blockIdx.y*Tile;
    // An incomplete tile reads a full in-bounds window but owns only its tail.
    const int first = min(start,m-Tile);
    const int nb=cols/32, blocks=cols/256;
    x+=size_t(first)*nb;
    float sum[Tile]={};
    if (Format==12 || Format==13) {
        const bool five=Format==13;
        const int pair=(lane>>2)&3, col=lane&3;
        for(int b=lane/16;b<blocks;b+=2) {
            const auto* w=weights+(size_t(row)*blocks+b)*(five?176:144);
            const auto* sc=w+4;
            float weighted[Tile]={}, correction[Tile]={};
            #pragma unroll
            for(int parity=0;parity<2;parity++) {
                const int g=2*pair+parity;
                const int scale=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                const int minimum=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                uint32_t v[2];
                #pragma unroll
                for(int i=0;i<2;i++) {
                    const auto* q=w+16+4*col+16*i;
                    v[i]=(load_u32_unaligned(q+(five?32:0)+pair*32)>>(parity*4))&0x0f0f0f0fu;
                    if(five) v[i]|=((load_u32_unaligned(q)>>g)&0x01010101u)<<4;
                }
                #pragma unroll
                for(int t=0;t<Tile;t++) {
                    const auto& a=x[t*nb+8*b+g];
                    int dot=0,sx=0;
                    #pragma unroll
                    for(int i=0;i<2;i++) {
                        const uint32_t u=a.qs[col+i*4];
                        dot=__builtin_amdgcn_sudot4(true,v[i],true,u,dot,false);
                        sx=__builtin_amdgcn_sudot4(true,0x01010101,true,u,sx,false);
                    }
                    weighted[t]+=a.d*float(dot*scale);
                    correction[t]+=a.d*float(sx*minimum);
                }
            }
            #pragma unroll
            for(int t=0;t<Tile;t++)
                sum[t]+=fmaf(load_f16_align2(w),weighted[t],-load_f16_align2(w+2)*correction[t]);
        }
    } else if (Format==14) {
        const int off=2*(lane&3), group=(lane>>2)&1, half_idx=(lane>>3)&1;
        for(int wave=0;wave<2;wave++) {
            float local[Tile]={};
            for(int b=2*wave+lane/16;b<blocks;b+=4) {
                const auto* w=weights+(size_t(row)*blocks+b)*210;
                float pair[Tile]={};
                #pragma unroll
                for(int i=0;i<2;i++) {
                    const int g=4*half_idx+group+2*i;
                    const int scale=int(int8_t(w[192+2*g+off/4]));
                    uint32_t v[2];
                    #pragma unroll
                    for(int j=0;j<2;j++) {
                        const uint32_t lo=load_u32_align2(w+64*half_idx+32*group+4*(off+j));
                        const uint32_t hi=load_u32_align2(w+128+32*half_idx+4*(off+j));
                        const uint32_t q=((lo>>(4*i))&0x0f0f0f0fu)|(((hi>>(2*group+4*i))&0x03030303u)<<4);
                        v[j]=u6x4_to_s8x4(q);
                    }
                    #pragma unroll
                    for(int t=0;t<Tile;t++) {
                        const auto& a=x[t*nb+8*b+g];
                        int dot=__builtin_amdgcn_sudot4(true,v[0],true,a.qs[off],0,false);
                        dot=__builtin_amdgcn_sudot4(true,v[1],true,a.qs[off+1],dot,false);
                        pair[t]+=a.d*float(dot*scale);
                    }
                }
                #pragma unroll
                for(int t=0;t<Tile;t++) local[t]+=load_f16_align2(w+208)*pair[t];
            }
            #pragma unroll
            for(int t=0;t<Tile;t++) sum[t]+=local[t];
        }
    } else {
        const int j=2*(lane&3);
        for(int wave=0;wave<8;wave++) {
            float local[Tile]={};
            for(int b=wave*8+lane/4;b<nb;b+=64) {
                const auto* w=weights+(size_t(row)*nb+b)*34;
                const uint32_t lo=load_u32_align2(w+2+4*j);
                const uint32_t hi=load_u32_align2(w+6+4*j);
                #pragma unroll
                for(int t=0;t<Tile;t++) {
                    const auto& a=x[t*nb+b];
                    int dot=__builtin_amdgcn_sudot4(true,lo,true,a.qs[j],0,false);
                    dot=__builtin_amdgcn_sudot4(true,hi,true,a.qs[j+1],dot,false);
                    local[t]+=(load_f16_align2(w)*a.d)*float(dot);
                }
            }
            #pragma unroll
            for(int t=0;t<Tile;t++) sum[t]+=local[t];
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++) {
        const float value=wave_reduce_sum(sum[t]);
        if(!lane && first+t>=start) dense_store(out,(first+t)*rows+row,value,residual,op);
    }
}

#define BATCH_PROJ(T,F) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_batch_##T##_##F(const uint8_t* w,int fmt, \
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op,int m) { \
    dense_batch<T,F>(w,x,out,cols,rows,residual,op,m); \
}
#define BATCH_IQ(T,F) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_batch_##T##_##F(const uint8_t* w,int fmt, \
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op,int m) { \
    dense_ordered<T>(w,F,x,out,cols,rows,residual,op,m); \
}
#define BATCH_SET(T) \
    BATCH_PROJ(T,8) BATCH_PROJ(T,12) BATCH_PROJ(T,13) BATCH_PROJ(T,14) \
    BATCH_IQ(T,11) BATCH_IQ(T,20) BATCH_IQ(T,21) BATCH_IQ(T,23)
BATCH_SET(4)
BATCH_SET(8)
BATCH_SET(16)
#undef BATCH_SET
#undef BATCH_IQ
#undef BATCH_PROJ

// Process two IQ4_XS weight rows against a shared tile of activations.
// Gate/Up share the same output index. Down and unpaired projections
// consume consecutive output indices and preserve the two independent sums.
template<int T, bool Fuse>
__device__ static __forceinline__ void iq4_pair(const uint8_t* w0,const uint8_t* w1,
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op,int m) {
    const int lane=threadIdx.x&31;
    const int r=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*(Fuse?1:2);
    if(r>=rows) return;
    const int start=blockIdx.y*T, first=min(start,m-T);
    const int nb=cols/32, g=lane&7;
    x+=size_t(first)*nb;
    float acc[2][T]={};
    for(int b=lane/8;b<nb/8;b+=4) {
        uint32_t v[2][8];
        float d[2];
        int scale[2];
        #pragma unroll
        for(int j=0;j<2;j++) {
            const auto* p=(j?w1:w0)+(size_t(r+(Fuse?0:j))*(nb/8)+b)*136;
            d[j]=load_f16_align2(p);
            scale[j]=((p[4+g/2]>>(4*(g&1)))&15)+16*((p[2+g/4]>>(2*(g&3)))&3)-32;
            #pragma unroll
            for(int l=0;l<4;l++){
                const uint32_t q=load_u32_unaligned(p+8+16*g+4*l);
                v[j][l]=iq4_lookup(q);
                v[j][l+4]=iq4_lookup(q>>4);
            }
        }
        #pragma unroll
        for(int t=0;t<T;t++){
            const auto& a=x[t*nb+b*8+g];
            int dot[2]={};
            #pragma unroll
            for(int l=0;l<8;l++){
                int u=a.qs[l];
                #pragma unroll
                for(int j=0;j<2;j++)
                    dot[j]=__builtin_amdgcn_sudot4(true,v[j][l],true,u,dot[j],false);
            }
            #pragma unroll
            for(int j=0;j<2;j++)
                acc[j][t]=fmaf(d[j]*a.d,float(dot[j]*scale[j]),acc[j][t]);
        }
    }
    #pragma unroll
    for(int t=0;t<T;t++){
        float gate=wave_reduce_sum(acc[0][t]);
        float up=wave_reduce_sum(acc[1][t]);
        if(!lane && first+t>=start){
            const int idx=(first+t)*rows+r;
            if(Fuse) out[idx]=silu_f32(gate)*up;
            else {
                dense_store(out,idx,gate,residual,op);
                dense_store(out,idx+1,up,residual,op);
            }
        }
    }
}

#define FFN_PAIR(T,F) \
extern "C" __global__ void dense_pair_##T##_##F(const uint8_t* w0,const uint8_t* w1, \
        const Q8ActBlock* x,float* out,int cols,int rows,const float* residual,int op,int m){ \
    iq4_pair<T,F>(w0,w1,x,out,cols,rows,residual,op,m); \
}
FFN_PAIR(4,0)
FFN_PAIR(4,1)
FFN_PAIR(8,0)
FFN_PAIR(8,1)
#undef FFN_PAIR

// Pack the two four-byte fragments needed by one K-quant lane together.
// Compute activation sums once per input instead of once per output row.
struct alignas(16) KLane { uint32_t lo,hi; float d; int sx; };
extern "C" __global__ void dense_k_lanes(const Q8ActBlock* x,KLane* dst,int cols) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int n=cols/8;
    if(i>=n) return;
    const int col=i&3;
    const int g=(i/32)*8+2*((i/4)&3)+(i/16)%2;
    const auto& a=x[size_t(blockIdx.y)*(cols/32)+g];
    const uint32_t lo=a.qs[col],hi=a.qs[col+4];
    int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,lo,0,false);
    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,hi,sx,false);
    dst[size_t(blockIdx.y)*n+i]={lo,hi,a.d,sx};
}

// One wave computes a token tile. A second matrix, when present, shares
// the same input loads. Preserve the two parity FMAs and the XOR tree.
template<int Tile,int A,int B>
__device__ static __forceinline__ void dense_k_shared(const uint8_t* wa,const uint8_t* wb,
        const KLane* x,float* out,int cols,int rows,const float* residual,int op,int m) {
    constexpr int N=B?2:1;
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows) return;
    const int lane=threadIdx.x&31, pair=(lane>>2)&3, col=lane&3;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const int blocks=cols/256;
    float sum[N][Tile]={};
    for(int b=lane/16;b<blocks;b+=2) {
        const auto* w0=wa+(size_t(row)*blocks+b)*(A==13?176:144);
        const auto* w1=wb+(size_t(row)*blocks+b)*(B==13?176:144);
        float weighted[N][Tile]={},correction[N][Tile]={};
        #pragma unroll
        for(int parity=0;parity<2;parity++) {
            const int g=2*pair+parity;
            uint32_t v[N][2];
            int sc[N],mn[N];
            #pragma unroll
            for(int j=0;j<N;j++){
                const bool five=(j?B:A)==13;
                const auto* w=j?w1:w0;
                const auto* s=w+4;
                sc[j]=g<4 ? s[g]&63 : (s[4+g]&15)|((s[g-4]>>6)<<4);
                mn[j]=g<4 ? s[g+4]&63 : (s[4+g]>>4)|((s[g]>>6)<<4);
                #pragma unroll
                for(int i=0;i<2;i++){
                    const auto* q=w+16+4*col+16*i;
                    v[j][i]=(load_u32_unaligned(q+(five?32:0)+pair*32)>>(parity*4))&0x0f0f0f0fu;
                    if(five) v[j][i]|=((load_u32_unaligned(q)>>g)&0x01010101u)<<4;
                }
            }
            #pragma unroll
            for(int t=0;t<Tile;t++){
                const auto a=x[((first+t)*blocks+b)*32+16*parity+(lane&15)];
                #pragma unroll
                for(int j=0;j<N;j++){
                    int dot=__builtin_amdgcn_sudot4(true,v[j][0],true,a.lo,0,false);
                    dot=__builtin_amdgcn_sudot4(true,v[j][1],true,a.hi,dot,false);
                    weighted[j][t]+=a.d*float(dot*sc[j]);
                    correction[j][t]+=a.d*float(a.sx*mn[j]);
                }
            }
        }
        #pragma unroll
        for(int j=0;j<N;j++){
            const auto* w=j?w1:w0;
            #pragma unroll
            for(int t=0;t<Tile;t++)
                sum[j][t]+=fmaf(load_f16_align2(w),weighted[j][t],-load_f16_align2(w+2)*correction[j][t]);
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float a=wave_reduce_sum(sum[0][t]);
        const float b=B?wave_reduce_sum(sum[N-1][t]):0;
        if(!lane && first+t>=start){
            const int idx=(first+t)*rows+row;
            if(B) out[idx]=silu_f32(a)*b;
            else dense_store(out,idx,a,residual,op);
        }
    }
}
#define SHARED_K(T,A,B) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_k_##T##_##A##_##B(const uint8_t* wa,const uint8_t* wb, \
        const KLane* x,float* out,int cols,int rows,const float* residual,int op,int m) { \
    dense_k_shared<T,A,B>(wa,wb,x,out,cols,rows,residual,op,m); \
}
#define SHARED_SET(T) SHARED_K(T,12,12) SHARED_K(T,12,13) SHARED_K(T,13,12) SHARED_K(T,13,13) SHARED_K(T,12,0) SHARED_K(T,13,0)
SHARED_SET(4)
SHARED_SET(8)
SHARED_SET(16)
#undef SHARED_SET
#undef SHARED_K


// Share a KV row across consecutive queries, retaining the original wave
// reductions. Only full query tiles are dispatched by the host.
extern "C" __global__ void dense_group_scores(
    const float* q,const __half* k,const int* pos,float* scores,
    int kv_heads,int dim,int capacity,float scale) {
    constexpr int T=4;
    __shared__ float partial[T][32];
    const int d=threadIdx.x, lane=d&31, heads=gridDim.y;
    const int kv=blockIdx.y/(heads/kv_heads), first=T*blockIdx.z;
    const int h=first*heads+blockIdx.y, n=*pos+first+T;
    float2 query[T];
    #pragma unroll
    for(int i=0;i<T;i++) query[i]=reinterpret_cast<const float2*>(q+(h+i*heads)*dim)[d];
    for(int t=blockIdx.x;t<n;t+=gridDim.x){
        const auto key=__half22float2(reinterpret_cast<const __half2*>(k+(t*kv_heads+kv)*dim)[d]);
        #pragma unroll
        for(int i=0;i<T;i++){
            const float dot=wave_reduce_sum(fmaf(query[i].y,key.y,query[i].x*key.x));
            if(!lane) partial[i][d/32]=dot;
        }
        __syncthreads();
        const int i=d/32;
        // When dim < 256 a wave completes multiple rows.
        for(int j=i;j<T;j+=blockDim.x/32){
            const float total=wave_reduce_sum(lane<blockDim.x/32?partial[j][lane]:0.f);
            if(!lane && t<n-T+j+1) scores[(h+j*heads)*capacity+t]=total*scale;
        }
        __syncthreads();
    }
}

extern "C" __global__ void dense_group_values(
    const float* probs,const float* gate,const __half* v,const int* pos,
    Q8ActBlock* output,int kv_heads,int dim,int capacity) {
    constexpr int T=4;
    __shared__ float row[T][32];
    const int heads=gridDim.y, first=T*blockIdx.z, h=first*heads+blockIdx.y;
    const int kv=blockIdx.y/(heads/kv_heads), n=*pos+first+1;
    const int d=threadIdx.x, lane=d&31, j=4*(d/32), col=32*blockIdx.x+j;
    const int stride=kv_heads*dim;
    float sums[T][4]={};
    for(int t=2*lane;t<n+T-1;t+=64) {
        const int off=t*stride+kv*dim+col;
        const auto a=*reinterpret_cast<const uint2*>(v+off);
        const auto b=t+1<n+T-1?*reinterpret_cast<const uint2*>(v+off+stride):make_uint2(0,0);
        #pragma unroll
        for(int i=0;i<T;i++) {
            const auto* p=probs+(h+i*heads)*capacity;
            const __half2 x=__float2half2_rn(t<n+i?p[t]:0.f);
            const __half2 y=__float2half2_rn(t+1<n+i?p[t+1]:0.f);
            #pragma unroll
            for(int r=0;r<2;r++) {
                const float2 u=__half22float2(__hmul2(reinterpret_cast<const __half2*>(&a)[r],x));
                const float2 w=__half22float2(__hmul2(reinterpret_cast<const __half2*>(&b)[r],y));
                sums[i][2*r]+=u.x+w.x;
                sums[i][2*r+1]+=u.y+w.y;
            }
        }
    }
    #pragma unroll
    for(int i=0;i<T;i++) for(int r=0;r<4;r++) {
        const float acc=wave_reduce_sum(sums[i][r]);
        if(!lane) row[i][j+r]=acc*sigmoid_f32(gate[(h+i*heads)*dim+col+r]);
    }
    __syncthreads();
    for(int i=0;i<T;i++) pack_gqa_head(row[i],output,(h+i*heads)*gridDim.x+blockIdx.x,d,32);
}

#ifndef QWEN4_FORWARD

// Phase 3-A. One wave per key, four causal queries sharing the key.
// Preserve the four 64-channel partials and the original XOR reduction.
// Shift the final group back inside the query buffer; only its suffix owns stores.
extern "C" __global__ void dense_wave_scores(
    const float* q,const __half* k,const int* pos,float* scores,
    int kv_heads,int capacity,float scale,int m){
    const int lane=threadIdx.x&31, heads=gridDim.y;
    const int start=4*blockIdx.z, first=min(start,m-4);
    const int h=first*heads+blockIdx.y, kv=blockIdx.y/(heads/kv_heads);
    float2 query[4][4];
    #pragma unroll
    for(int i=0;i<4;i++)
        for(int j=0;j<4;j++)
            query[i][j]=reinterpret_cast<const float2*>(q)[(h+i*heads)*128+j*32+lane];
    int end=*pos+first+4;
    for(int t=blockIdx.x*4+threadIdx.x/32;t<end;t+=gridDim.x*4){
        float2 key[4];
        #pragma unroll
        for(int j=0;j<4;j++)
            key[j]=__half22float2(reinterpret_cast<const __half2*>(k)[(t*kv_heads+kv)*128+j*32+lane]);
        #pragma unroll
        for(int i=0;i<4;i++){
            float v[4];
            #pragma unroll
            for(int j=0;j<4;j++)
                v[j]=wave_reduce_sum(fmaf(query[i][j].y,key[j].y,query[i][j].x*key[j].x));
            if(!lane && first+i>=start && t<end-3+i)
                scores[(h+i*heads)*capacity+t]=((v[0]+v[2])+(v[1]+v[3]))*scale;
        }
    }
}

// The grouped prefix uses the existing entry points. A single overlapping
// group covers the last 1..3 rows without changing the device position.
extern "C" __global__ void dense_tail_scores(
    const float* q,const __half* k,const int* pos,float* scores,
    int kv_heads,int dim,int capacity,float scale,int m) {
    constexpr int T=4;
    __shared__ float partial[T][32];
    const int d=threadIdx.x, lane=d&31, heads=gridDim.y;
    const int kv=blockIdx.y/(heads/kv_heads), first=m-T;
    const int h=first*heads+blockIdx.y, n=*pos+first+T;
    float2 query[T];
    #pragma unroll
    for(int i=0;i<T;i++) query[i]=reinterpret_cast<const float2*>(q+(h+i*heads)*dim)[d];
    for(int t=blockIdx.x;t<n;t+=gridDim.x){
        const auto key=__half22float2(reinterpret_cast<const __half2*>(k+(t*kv_heads+kv)*dim)[d]);
        #pragma unroll
        for(int i=0;i<T;i++){
            const float dot=wave_reduce_sum(fmaf(query[i].y,key.y,query[i].x*key.x));
            if(!lane) partial[i][d/32]=dot;
        }
        __syncthreads();
        const int i=d/32;
        // When dim < 256 a wave completes multiple rows.
        for(int j=i;j<T;j+=blockDim.x/32){
            const float total=wave_reduce_sum(lane<blockDim.x/32?partial[j][lane]:0.f);
            if(!lane && j>=T-m%T && t<n-T+j+1) scores[(h+j*heads)*capacity+t]=total*scale;
        }
        __syncthreads();
    }
}

extern "C" __global__ void dense_tail_values(
    const float* probs,const float* gate,const __half* v,const int* pos,
    Q8ActBlock* output,int kv_heads,int dim,int capacity,int m) {
    constexpr int T=4;
    __shared__ float row[T][32];
    const int heads=gridDim.y, first=m-T, h=first*heads+blockIdx.y;
    const int kv=blockIdx.y/(heads/kv_heads), n=*pos+first+1;
    const int d=threadIdx.x, lane=d&31, j=4*(d/32), col=32*blockIdx.x+j;
    const int stride=kv_heads*dim;
    float sums[T][4]={};
    for(int t=2*lane;t<n+T-1;t+=64) {
        const int off=t*stride+kv*dim+col;
        const auto a=*reinterpret_cast<const uint2*>(v+off);
        const auto b=t+1<n+T-1?*reinterpret_cast<const uint2*>(v+off+stride):make_uint2(0,0);
        #pragma unroll
        for(int i=0;i<T;i++) {
            const auto* p=probs+(h+i*heads)*capacity;
            const __half2 x=__float2half2_rn(t<n+i?p[t]:0.f);
            const __half2 y=__float2half2_rn(t+1<n+i?p[t+1]:0.f);
            #pragma unroll
            for(int r=0;r<2;r++) {
                const float2 u=__half22float2(__hmul2(reinterpret_cast<const __half2*>(&a)[r],x));
                const float2 w=__half22float2(__hmul2(reinterpret_cast<const __half2*>(&b)[r],y));
                sums[i][2*r]+=u.x+w.x;
                sums[i][2*r+1]+=u.y+w.y;
            }
        }
    }
    #pragma unroll
    for(int i=0;i<T;i++) for(int r=0;r<4;r++) {
        const float acc=wave_reduce_sum(sums[i][r]);
        if(!lane) row[i][j+r]=acc*sigmoid_f32(gate[(h+i*heads)*dim+col+r]);
    }
    __syncthreads();
    for(int i=T-m%T;i<T;i++) pack_gqa_head(row[i],output,(h+i*heads)*gridDim.x+blockIdx.x,d,32);
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#include "qwen38_wmma.h"
#endif
#endif

// Decode only, 27B DeltaNet. Each wave computes one of the eight local
// sums in dot_row_q8_0. Merge in wave order BEFORE the fold32 XOR tree.
#ifndef QWEN4_FORWARD
extern "C" __global__ __launch_bounds__(256) void dense_decode_controls(
        const uint8_t* alpha, const uint8_t* beta, const Q8ActBlock* x,
        const float* a, const float* dt, float* g, float* prob) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int j = 2*(lane & 3);
    const uint8_t* row = (blockIdx.y ? beta : alpha) + h*160*34;
    float local = 0;
    #pragma unroll
    for (int b = wave*8 + lane/4; b < 160; b += 64) {
        const auto* blk = row + b*34;
        int dot = 0;
        #pragma unroll
        for (int i=j; i<j+2; ++i)
            dot = __builtin_amdgcn_sudot4(true,load_u32_align2(blk+2+4*i),true,x[b].qs[i],dot,false);
        local += (load_f16_align2(blk)*x[b].d)*float(dot);
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = local;
    __syncthreads();
    if (!wave) {
        float sum = 0;
        #pragma unroll
        for (int i=0; i<8; ++i) sum += partial[i*32+lane];
        const float val = wave_reduce_sum(sum);
        if (!lane) {
            if (blockIdx.y) prob[h] = sigmoid_f32(val);
            else g[h] = a[h]*softplus_f32(val+dt[h]);
        }
    }
}
#endif

#ifndef QWEN4_FORWARD

// One wave per key. Preserve the four original partial sums and XOR tree.
extern "C" __global__ void dense_decode_scores(
    const float* q, const __half* k, const int* pos, float* scores,
    int kv_heads, int dim, int capacity, float scale) {
    const int h=blockIdx.y, kv=h/(gridDim.y/kv_heads), lane=threadIdx.x&31;
    const int n=*pos+1;
    if(blockIdx.x*4+(threadIdx.x>>5)>=n) return;
    float2 query[4];
    #pragma unroll
    for(int j=0;j<4;++j) query[j]=reinterpret_cast<const float2*>(q)[h*128+j*32+lane];
    for(int t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4) {
        float v[4];
        #pragma unroll
        for(int j=0;j<4;++j) {
            const float2 key=__half22float2(reinterpret_cast<const __half2*>(k)[(t*kv_heads+kv)*128+j*32+lane]);
            v[j]=wave_reduce_sum(fmaf(query[j].y,key.y,query[j].x*key.x));
        }
        if(!lane) scores[h*capacity+t]=((v[0]+v[2])+(v[1]+v[3]))*scale;
    }
}
#endif
