// Qwen4 QSA, single sequence. Each completed group of four owns a
// separate pooled key. Keep raw F16 keys so a prefix can end mid-group.
extern "C" __global__ void qsa_store(const float *k, __half *raw, int start) {
    int i=128*blockIdx.x+threadIdx.x;
    raw[start*128+i]=__float2half(k[i]);
}

extern "C" __global__ void qsa_norm(float *q, const __half *raw, __half *pool,
        const float *qw, const float *kw, int start, float eps, float base) {
    __shared__ float v[128];
    int p=start+blockIdx.y, h=blockIdx.x, d=threadIdx.x;
    bool key=gridDim.x==1 || h==4;
    if(key && (p&3)!=3) return;
    float *query=q+(blockIdx.y*4+h)*128;
    float a;
    if(key){
        p-=3;
        a=0;
        for(int j=0;j<4;j++) a+=__half2float(raw[(p+j)*128+d]);
        a*=0.25f;
    }else a=query[d];
    v[d]=a;
    __syncthreads();
    __shared__ float inv;
    if(d<32){
        const float *r=v+4*d;
        float s=fmaf(r[0],r[0],r[1]*r[1]);
        s=fmaf(r[2],r[2],s);
        s=wave_reduce_sum(fmaf(r[3],r[3],s));
        if(!d) inv=rsqrtf(s/128.f+eps);
    }
    __syncthreads();
    v[d]=(a*inv)*(key?kw:qw)[d];
    __syncthreads();
    float out=v[d];
    if(d<64){
        int j=d&31;
        float angle=float(p)*powf(base,float(j));
        float c=cosf(angle),s=sinf(angle);
        out=d<32?v[j]*c-v[j+32]*s:v[j]*s+v[j+32]*c;
    }
    if(key) pool[(p/4)*128+d]=__float2half(out);
    else query[d]=out;
}

extern "C" __global__ void qsa_score(const float *q,const __half *pool,float *score,int start){
    int t=blockIdx.y,b=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x&31;
    if(b>=(start+t+1)/4) return;
    float total=0;
    for(int h=0;h<4;h++){
        float dot=0;
        for(int j=4*l;j<4*l+4;j++)
            dot=fmaf(q[(4*t+h)*128+j],__half2float(pool[b*128+j]),dot);
        total=fmaf(fmaxf(wave_reduce_sum(dot),0.f),1.f/sqrtf(128.f),total);
    }
    if(!l) score[t*1024+b]=total;
}

// HIP ggml top-k uses a bitonic network through 1024 padded columns.
// Equal scores do not swap. At 1024 real pools the extra sentinel
// forces the radix path, whose ties prefer the lower column.
extern "C" __global__ void qsa_select(const float *scores,int *keep,int start){
    __shared__ float s[1024];
    __shared__ int order[1024];
    int t=blockIdx.x,i=threadIdx.x,n=(start+t+1)/4;
    if(n<=512) return;
    int cols=((n+64)/64)*64;
    s[i]=i<n?scores[t*1024+i]:-INFINITY;
    order[i]=i;
    keep+=t*1024;
    keep[i]=0;
    __syncthreads();
    for(int k=2;k<=1024;k*=2){
        for(int j=k/2;j;j/=2){
            int r=i^j;
            if(i<r){
                int a=order[i],b=order[r];
                bool swap=a>=cols || (b<cols && s[a]<s[b]);
                if(n==1024 && s[a]==s[b]) swap=a>b;
                if((i&k)?(b>=cols || (a<cols && s[a]>s[b]) || (n==1024 && s[a]==s[b] && a<b)):swap){
                    order[i]=b; order[r]=a;
                }
            }
            __syncthreads();
        }
    }
    if(i<512) keep[order[i]]=1;
}

extern "C" __global__ void qsa_mask(float *buf,const int *keep,int start,int capacity){
    int t=blockIdx.z,n=(start+t+1)/4,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>512 && i<4*n && !keep[t*1024+i/4])
        buf[(t*gridDim.y+blockIdx.y)*capacity+i]=-INFINITY;
}
