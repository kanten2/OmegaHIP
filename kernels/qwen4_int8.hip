// Qwen4 Prefill only. Wave32 A and B fragments duplicate lanes 0..15.
#include <hip/hip_runtime.h>
#if defined(__gfx1100__)
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ I8 dot16(I4 a, I4 b, I8 c={}) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,c,false);
}
extern "C" __global__ void q4_abi(const I4* a,const I4* b,int* c){
    int l=threadIdx.x;
    I8 r=dot16(a[l%16],b[l%16]);
    for(int i=0;i<8;i++)c[(2*i+l/16)*16+l%16]=r[i];
}

// A row is a token, B a weight row. activations are Q8_1 with FP32 d and i32 sum.
struct Act { float d; int sum; int q[8]; };
using F8 = float __attribute__((ext_vector_type(8)));
using U = unsigned;
using B = unsigned char;
__device__ inline float scale(const B* p){
    _Float16 h;
    __builtin_memcpy(&h,p,2);
    return float(h);
}
__device__ inline U word(const B* p){
    U v;
    __builtin_memcpy(&v,p,4);
    return v;
}
__device__ inline U unpack(const B* p,int g,int j){
    int half=g/4, hi=g%4/2;
    U lo=word(p+64*half+32*(g&1)+4*j);
    U bits=word(p+128+32*half+4*j);
    U q=((lo>>(4*hi))&0x0f0f0f0fu)|(((bits>>(2*(g%4)))&0x03030303u)<<4);
    return (q&0x1f1f1f1fu)|((~(q>>5)&0x01010101u)*0xe0u);
}
__device__ inline void store(float* y,int m,int n,int t,int r,float v){
    if(t>=m || r>=n)return;
    if(n==260){
        v/=4;
        if(r<256)y[t*256+r]=v/(1.f+expf(-v));
        else y[m*256+4*t+r-256]=2.f*(1.f/(1.f+expf(-v)));
    }else y[t*n+r]=v;
}
// Reproduce B3a's logical 32 lanes: physical waves select lane % 4.
// Mask high 8 products before WMMA. This preserves the FP32 rounding
// point after each 8-byte dot, including Q6_K's two-term scaled pair.
template<bool Q6,int K=0>
__device__ __forceinline__ void exact(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ float partial[4][8][32];
    int l=threadIdx.x%32, f=threadIdx.x/32;
    int r=blockIdx.x*16+l%16, t=blockIdx.y*16;
    int nb=K?K/32:k/32;
    w+=min(r,n-1)*nb*(Q6?210:272)/8;
    x+=min(t+l%16,m-1)*nb;
    F8 tree0={}, tree1={}, tree2={}, sum={};
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        F8 total={};
        #pragma unroll 2
        for(int wave=0;wave<(Q6?2:(K==256?1:8));wave++){
            F8 local={};
            #pragma unroll 2
            for(int b=Q6?2*wave+u/4:8*wave+u;b<(Q6?nb/8:nb);b+=Q6?4:64){
                const B* p=w+b*(Q6?210:34);
                float dw=scale(p+(Q6?208:0));
                F8 pair={};
                #pragma unroll
                for(int i=0;i<(Q6?2:1);i++){
                    int g=4*((u/2)&1)+(u&1)+2*i;
                    const Act& a=x[Q6?8*b+g:b];
                    I4 av={a.q[2*f],a.q[2*f+1],0,0}, bv={};
                    #pragma unroll
                    for(int j=0;j<2;j++)bv[j]=Q6?unpack(p,g,2*f+j):word(p+2+8*f+4*j);
                    I8 v=dot16(av,bv);
                    int sc=Q6?int((signed char)p[192+2*g+f/2]):1;
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        float dx=__shfl(a.d,2*j+l/16);
                        if(Q6)pair[j]+=dx*float(v[j]*sc);
                        else local[j]+=(dw*dx)*float(v[j]);
                    }
                }
                if(Q6)local+=pair*dw;
            }
            total+=local;
        }
        if(!(step&1))tree0=total;
        else if(!(step&2))tree1=tree0+total;
        else if(!(step&4))tree2=tree1+(tree0+total);
        else sum=tree2+(tree1+(tree0+total));
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        partial[f][j][l]=sum[j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<2;j++){
        int u=2*f+j;
        store(y,m,n,t+2*u+l/16,r,(partial[0][u][l]+partial[2][u][l])+
            (partial[1][u][l]+partial[3][u][l]));
    }
}

// Throughput probe: four waves share 32 tokens x 32 rows, K stripe 128.
// One 32-term dot for Q8_0, two separately scaled 16-term dots for Q6_K.
struct Block { I4 q[2]; float d; int sc[2]; };
template<bool Q6>
__device__ __forceinline__ void full(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block weights[4][33];
    __shared__ Act inputs[4][33];
    int id=threadIdx.x,l=id%32,f=id/32,nb=k/32;
    int r0=blockIdx.x*32,t0=blockIdx.y*32;
    int r=min(r0+l,n-1),t=min(t0+l,m-1);
    F8 total={};
    for(int base=0;base<nb;base+=4){
        int b=base+f, g=b%8;
        const B* p=w+(Q6?(r*(nb/8)+b/8)*210:(r*nb+b)*34);
        Block v;
        #pragma unroll
        for(int j=0;j<8;j++)v.q[j/4][j%4]=Q6?unpack(p,g,j):word(p+2+4*j);
        v.d=scale(p+(Q6?208:0));
        v.sc[0]=Q6?int((signed char)p[192+2*g]):1;
        v.sc[1]=Q6?int((signed char)p[193+2*g]):1;
        __syncthreads();
        weights[f][l]=v;
        inputs[f][l]=x[t*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<4;z++){
            const auto& a=inputs[z][(f/2)*16+l%16];
            const auto& h=weights[z][(f%2)*16+l%16];
            I8 acc={};
            #pragma unroll
            for(int s=0;s<2;s++){
                I4 av;
                #pragma unroll
                for(int j=0;j<4;j++)av[j]=a.q[4*s+j];
                I8 part=dot16(av,h.q[s],Q6?I8{}:acc);
                if(Q6)acc+=part*h.sc[s];else acc=part;
            }
            #pragma unroll
            for(int j=0;j<8;j++) total[j]+=(h.d*__shfl(a.d,2*j+l/16))*float(acc[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)store(y,m,n,t0+(f/2)*16+2*j+l/16,r0+(f%2)*16+l%16,total[j]);
}
#define PROJECT(name,impl,fmt) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){impl<fmt>(w,x,y,k,n,m);}
#define FIXED(name,fmt,K) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){exact<fmt,K>(w,x,y,k,n,m);}
FIXED(i8_fixed_q6,true,2048)
FIXED(i8_fixed_hc,false,256)
FIXED(i8_fixed_q8,false,2048)
FIXED(i8_fixed_out,false,4096)
PROJECT(i8_exact_q6,exact,true)
PROJECT(i8_exact_q8,exact,false)
PROJECT(i8_full_q6,full,true)
PROJECT(i8_full_q8,full,false)

struct Block5 { I4 q[2]; float d; float m; };
extern "C" __global__ void i8_full_q5k(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block5 weights[4][33];
    __shared__ Act inputs[4][33];
    int id=threadIdx.x,l=id%32,f=id/32,nb=k/32;
    int r0=blockIdx.x*32,t0=blockIdx.y*32;
    int r=min(r0+l,n-1),t=min(t0+l,m-1);
    F8 total={};
    for(int base=0;base<nb;base+=4){
        int b=base+f, g=b%8, pair=g/2, parity=g&1;
        const B* p=w+(size_t(r)*(nb/8)+b/8)*176;
        const B* sc=p+4;
        int sv=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
        int mv=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
        Block5 v;
        #pragma unroll
        for(int j=0;j<8;j++){
            U ql=(word(p+48+pair*32+4*j)>>(parity*4))&0x0f0f0f0fu;
            U qh=((word(p+16+4*j)>>g)&0x01010101u)<<4;
            v.q[j/4][j%4]=int(ql|qh);
        }
        v.d=scale(p)*float(sv);
        v.m=scale(p+2)*float(mv);
        __syncthreads();
        weights[f][l]=v;
        inputs[f][l]=x[t*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<4;z++){
            const auto& a=inputs[z][(f/2)*16+l%16];
            const auto& h=weights[z][(f%2)*16+l%16];
            I8 acc={};
            #pragma unroll
            for(int s=0;s<2;s++){
                I4 av;
                #pragma unroll
                for(int j=0;j<4;j++)av[j]=a.q[4*s+j];
                acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,h.q[s],acc,false);
            }
            #pragma unroll
            for(int j=0;j<8;j++){
                int tl=2*j+l/16;
                float ad=__shfl(a.d,tl);
                int asum=__shfl(a.sum,tl);
                total[j]+=ad*(h.d*float(acc[j])-h.m*float(asum));
            }
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)store(y,m,n,t0+(f/2)*16+2*j+l/16,r0+(f%2)*16+l%16,total[j]);
}

// B-4b: preserve four independent 8-byte dots. The scale is applied
// BEFORE reducing these four lanes. A full 32-byte dot changes rounding.
// Each wave owns one residue throughout K. Only the final tree uses LDS.
template<int K,bool Q6,int Tiles>
__device__ __forceinline__ void ordered(const B* w,const Act* x,float* y,int n,int m){
    constexpr int nb=K/32;
    constexpr int waves=Q6?2:(nb<64?nb/8:8);
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=min(r,n-1)*(Q6?210*nb/8:34*nb);
    F8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]={};
        #pragma unroll 1
        for(int wave=0;wave<waves;wave++){
            F8 local[Tiles]={};
            #pragma unroll
            for(int b=Q6?2*wave+u/4:8*wave+u;b<(Q6?nb/8:nb);b+=Q6?4:64){
                const B* p=w+b*(Q6?210:34);
                float dw=scale(p+(Q6?208:0));
                F8 pair[Tiles]={};
                #pragma unroll
                for(int i=0;i<(Q6?2:1);i++){
                    int g=4*((u/2)&1)+(u&1)+2*i;
                    I4 bv={};
                    #pragma unroll
                    for(int j=0;j<2;j++)bv[j]=Q6?unpack(p,g,2*f+j):word(p+2+8*f+4*j);
                    int sc=Q6?int((signed char)p[192+2*g+f/2]):1;
                    #pragma unroll
                    for(int a=0;a<Tiles;a++){
                        const Act& act=x[min(t+16*a+l%16,m-1)*nb+(Q6?8*b+g:b)];
                        I4 av={act.q[2*f],act.q[2*f+1],0,0};
                        I8 v=dot16(av,bv);
                        #pragma unroll
                        for(int j=0;j<8;j++){
                            float dx=__shfl(act.d,2*j+l/16);
                            if(Q6)pair[a][j]+=dx*float(v[j]*sc);
                            else local[a][j]+=(dw*dx)*float(v[j]);
                        }
                    }
                }
                if(Q6){
                    #pragma unroll
                    for(int a=0;a<Tiles;a++)local[a]+=pair[a]*dw;
                }
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++)total[a]+=local[a];
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            if(!(step&1))tree[0][a]=total[a];
            else if(!(step&2))tree[1][a]=tree[0][a]+total[a];
            else if(!(step&4))tree[2][a]=tree[1][a]+(tree[0][a]+total[a]);
            else total[a]=tree[2][a]+(tree[1][a]+(tree[0][a]+total[a]));
        }
    }
    __shared__ float partial[Tiles][4][8][32];
    #pragma unroll
    for(int a=0;a<Tiles;a++)
        for(int j=0;j<8;j++)partial[a][f][j][l]=total[a][j];
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int u=2*f+j;
            store(y,m,n,t+16*a+2*u+l/16,r,(partial[a][0][u][l]+partial[a][2][u][l])+
                (partial[a][1][u][l]+partial[a][3][u][l]));
        }
    }
}
#define ORDERED(name,K,Q,T) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){ordered<K,Q,T>(w,x,y,n,m);}
ORDERED(i8_v2_qz,2048,true,2)
ORDERED(i8_v2_qz16,2048,true,1)
ORDERED(i8_v2_256,256,false,2)
ORDERED(i8_v2_512,512,false,1)
ORDERED(i8_v2_2048,2048,false,2)
ORDERED(i8_v2_4096,4096,false,2)
ORDERED(i8_v2_8192,8192,false,1)

// B-4c. Leave K serial inside each logical lane. Limit live fragments
// across the eight steps and reuse the low/high words for both nibbles.
__device__ inline U signed6(U lo,U hi,int g){
    U q=((lo>>(4*((g>>1)&1)))&0x0f0f0f0fu)|(((hi>>(2*(g&3)))&0x03030303u)<<4);
    return (q+0x60606060u)^0x80808080u;
}
template<bool Decode>
__device__ inline void probe6(const B* w,U* out){
    // One thread per residue and duplicated WMMA lane. Same traffic
    // as the 32-token kernel. A checksum keeps every word live.
    int id=blockIdx.x*128+threadIdx.x, f=threadIdx.x/32;
    w+=(blockIdx.x%768*16+threadIdx.x%16)*1680;
    U acc=0;
    #pragma unroll 1
    for(int b=0;b<8;b++){
        const B* p=w+210*b;
        #pragma unroll
        for(int g=0;g<8;g++){
            acc+=p[192+2*g+f/2];
            for(int j=0;j<2;j++){
                U a=word(p+64*(g/4)+32*(g&1)+8*f+4*j),h=word(p+128+32*(g/4)+8*f+4*j);
                acc+=Decode?signed6(a,h,g):a^h;
            }
        }
        acc+=p[208]+p[209];
    }
    out[id]=acc;
}
extern "C" __global__ void i8_read6(const B* w,U* out){probe6<false>(w,out);}
extern "C" __global__ void i8_unpack6(const B* w,U* out){probe6<true>(w,out);}
template<int K,bool Q6,int Tiles>
__device__ __forceinline__ void streamed(const B* w,const Act* x,float* y,int n,int m){
    constexpr int nb=K/32;
    constexpr int waves=Q6?2:(nb<64?nb/8:8);
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=min(r,n-1)*(Q6?210*nb/8:34*nb);
    F8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]={};
        #pragma unroll 1
        for(int wave=0;wave<waves;wave++){
            F8 local[Tiles]={};
            #pragma unroll 1
            for(int b=Q6?2*wave+u/4:8*wave+u;b<(Q6?nb/8:nb);b+=Q6?4:64){
                const B* p=w+b*(Q6?210:34);
                float dw=scale(p+(Q6?208:0));
                F8 pair[Tiles]={};
                #pragma unroll
                for(int i=0;i<(Q6?2:1);i++){
                    int g=4*((u/2)&1)+(u&1)+2*i;
                    I4 bv={};
                    #pragma unroll
                    for(int j=0;j<2;j++)bv[j]=Q6?signed6(word(p+64*(g/4)+32*(g&1)+8*f+4*j),word(p+128+32*(g/4)+8*f+4*j),g):word(p+2+8*f+4*j);
                    int sc=Q6?int((signed char)p[192+2*g+f/2]):1;
                    #pragma unroll
                    for(int a=0;a<Tiles;a++){
                        const Act& act=x[min(t+16*a+l%16,m-1)*nb+(Q6?8*b+g:b)];
                        I4 av={act.q[2*f],act.q[2*f+1],0,0};
                        I8 v=dot16(av,bv);
                        #pragma unroll
                        for(int j=0;j<8;j++){
                            float dx=__shfl(act.d,2*j+l/16);
                            if(Q6)pair[a][j]+=dx*float(v[j]*sc);
                            else local[a][j]+=(dw*dx)*float(v[j]);
                        }
                    }
                }
                if(Q6){
                    #pragma unroll
                    for(int a=0;a<Tiles;a++)local[a]+=pair[a]*dw;
                }
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++)total[a]+=local[a];
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            if(!(step&1))tree[0][a]=total[a];
            else if(!(step&2))tree[1][a]=tree[0][a]+total[a];
            else if(!(step&4))tree[2][a]=tree[1][a]+(tree[0][a]+total[a]);
            else total[a]=tree[2][a]+(tree[1][a]+(tree[0][a]+total[a]));
        }
    }
    __shared__ float partial[Tiles][4][8][32];
    #pragma unroll
    for(int a=0;a<Tiles;a++)
        for(int j=0;j<8;j++)partial[a][f][j][l]=total[a][j];
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int u=2*f+j;
            store(y,m,n,t+16*a+2*u+l/16,r,(partial[a][0][u][l]+partial[a][2][u][l])+
                (partial[a][1][u][l]+partial[a][3][u][l]));
        }
    }
}
#define STREAMED(name,K,Q,T) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){streamed<K,Q,T>(w,x,y,n,m);}
STREAMED(i8_qz2,2048,true,2)

STREAMED(i8_out1,4096,false,1)
STREAMED(i8_out2,4096,false,2)
STREAMED(i8_hc1,8192,false,1)

// Two output rows consume each activation load. Keep the eight logical
// partial sums in order; wave shuffles reduce exactly as in dense_batch.
template<int NB,int T,int R>
__device__ inline void long_dot(const B* w,const Act* x,float* y,int n,int m){
    int l=threadIdx.x%32,r=blockIdx.x*4*R+threadIdx.x/32*R,j=(l%4)*2;
    if(r>=n)return;
    int start=blockIdx.y*T,t=min(start,m-T);
    float sum[T][R]={};
    #pragma unroll 1
    for(int wave=0;wave<8;wave++){
        float local[T][R]={};
        #pragma unroll 1
        for(int b=wave*8+l/4;b<NB;b+=64){
            U lo[R],hi[R];float d[R];
            #pragma unroll
            for(int h=0;h<R;h++){
                const B* p=w+((r+h)*NB+b)*34;
                lo[h]=word(p+2+4*j);hi[h]=word(p+6+4*j);d[h]=scale(p);
            }
            #pragma unroll
            for(int a=0;a<T;a++){
                const Act& v=x[(t+a)*NB+b];
                #pragma unroll
                for(int h=0;h<R;h++){
                    int q=__builtin_amdgcn_sudot4(true,lo[h],true,v.q[j],0,false);
                    q=__builtin_amdgcn_sudot4(true,hi[h],true,v.q[j+1],q,false);
                    local[a][h]+=(d[h]*v.d)*float(q);
                }
            }
        }
        #pragma unroll
        for(int a=0;a<T;a++)for(int h=0;h<R;h++)sum[a][h]+=local[a][h];
    }
    #pragma unroll
    for(int a=0;a<T;a++)for(int h=0;h<R;h++){
        float v=sum[a][h];
        for(int s=16;s;s>>=1)v+=__shfl_xor(v,s);
        if(!l && t+a>=start)store(y,m,n,t+a,r+h,v);
    }
}
#define LONG_DOT(name,K,T,R) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){long_dot<K/32,T,R>(w,x,y,n,m);}
LONG_DOT(i8_out8x2,4096,8,2)
LONG_DOT(i8_out16x2,4096,16,2)
LONG_DOT(i8_hc8x2,8192,8,2)
LONG_DOT(i8_hc16x2,8192,16,2)
LONG_DOT(i8_out32,4096,32,1)
LONG_DOT(i8_hc32,8192,32,1)
#else
extern "C" __global__ void q4_int8_unavailable(){}
#endif
