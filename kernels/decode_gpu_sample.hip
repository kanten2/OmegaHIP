#include <hip/hip_runtime.h>
#include <math.h>

struct Choice {
    float value;
    int id;
};

struct GpuSampleParams {
    double u;
    double temperature;
    double top_p;
};

__device__ static inline bool choice_better(Choice a, Choice b) {
    if (isnan(a.value)) return true;
    if (isnan(b.value)) return false;
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

__device__ static inline Choice best_choice(Choice a, Choice b) {
    return choice_better(b, a) ? b : a;
}

// Dense Qwen4 projects logits without fused group maxima. Reduce into
// the same Choice layout as the Qwen3.8 and Inkling vocabulary heads.
extern "C" __global__ __launch_bounds__(256) void qwen_sample_groups(
    const float* scores, int vocab, Choice* groups
) {
    __shared__ Choice buf[256];
    const int t = threadIdx.x;
    Choice best = {-INFINITY, 0x7fffffff};
    for (int i = blockIdx.x * 256 + t; i < vocab; i += gridDim.x * 256)
        best = best_choice(best, Choice{scores[i], i});
    buf[t] = best;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (t < d) buf[t] = best_choice(buf[t], buf[t+d]);
        __syncthreads();
    }
    if (!t) groups[blockIdx.x] = buf[0];
}

// Pass 1: find global max from vocab_rows groups, compute block exp-mass in FP64,
// and extract exact top-8 candidates per block (128 * 8 = 1024 total).
// Grid: (128, 1), Block: (256, 1)
extern "C" __global__ __launch_bounds__(256) void d2_gpu_sample_pass1(
    const Choice* __restrict__ groups,
    int group_count,
    const float* __restrict__ scores,
    int vocab,
    const GpuSampleParams* __restrict__ params,
    double* __restrict__ block_mass,
    Choice* __restrict__ top_out,
    float* __restrict__ max_out
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    __shared__ Choice sh_choice[256];
    __shared__ double sh_mass[8];

    // 1. Global max across vocab_rows groups (~6252 entries -> 25 iterations/thread)
    Choice gm = {-INFINITY, 0x7fffffff};
    for (int i = tid; i < group_count; i += 256) {
        gm = best_choice(gm, groups[i]);
    }
    sh_choice[tid] = gm;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (tid < d) sh_choice[tid] = best_choice(sh_choice[tid], sh_choice[tid + d]);
        __syncthreads();
    }
    const float max_f = sh_choice[0].value;
    if (bid == 0 && tid == 0) *max_out = max_f;
    if (!isfinite(max_f)) {
        if (tid == 0) block_mass[bid] = NAN;
        return;
    }

    // 2. Scan block's slice of scores (<= 8 elements/thread for vocab <= 262144)
    const double max_d = double(max_f);
    const double temp = params->temperature;
    float my_s[8];
    int my_id[8];
    int my_n = 0;
    double local_sum = 0.0;
    for (int idx = bid * 256 + tid; idx < vocab; idx += 128 * 256) {
        const float sc = scores[idx];
        local_sum += exp((double(sc) - max_d) / temp);
        if (my_n < 8) {
            my_s[my_n] = sc;
            my_id[my_n] = idx;
            ++my_n;
        }
    }

    // Reduce block exp-mass in FP64
    for (int d = 16; d; d >>= 1) local_sum += __shfl_down(local_sum, d, 32);
    if ((tid & 31) == 0) sh_mass[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += sh_mass[w];
        block_mass[bid] = sum;
    }

    // 3. Extract exact top-8 candidates for this block
    for (int r = 0; r < 8; ++r) {
        Choice mine = {-INFINITY, 0x7fffffff};
        for (int k = 0; k < my_n; ++k) {
            mine = best_choice(mine, Choice{my_s[k], my_id[k]});
        }
        sh_choice[tid] = mine;
        __syncthreads();
        for (int d = 128; d; d >>= 1) {
            if (tid < d) sh_choice[tid] = best_choice(sh_choice[tid], sh_choice[tid + d]);
            __syncthreads();
        }
        const Choice win = sh_choice[0];
        if (tid == 0) top_out[bid * 8 + r] = win;
        for (int k = 0; k < my_n; ++k) {
            if (my_id[k] == win.id) {
                my_s[k] = -INFINITY;
                my_id[k] = 0x7fffffff;
            }
        }
        __syncthreads();
    }
}

// Pass 2: bitonic-sort all 1024 top candidates in exact descending (score, -id) order,
// apply exact FP64 Top-P nucleus cutoff, and sample with params->u.
// Writes sampled token ID, -1 on NaN, or -2 when the prefix cannot be certified (CPU fallback).
// Grid: (1, 1), Block: (256, 1)
extern "C" __global__ __launch_bounds__(256) void d2_gpu_sample_pass2(
    const double* __restrict__ block_mass,
    const Choice* __restrict__ top_in,
    const float* __restrict__ max_in,
    const GpuSampleParams* __restrict__ params,
    int* __restrict__ out_id
) {
    const int tid = threadIdx.x;
    const float max_f = *max_in;
    if (!isfinite(max_f)) {
        if (tid == 0) *out_id = -1;
        return;
    }

    __shared__ Choice arr[1024];
    __shared__ double w_arr[1024];
    __shared__ double total_mass_sh;

    for (int i = tid; i < 1024; i += 256) {
        arr[i] = top_in[i];
    }
    if (tid == 0) {
        double sum = 0.0;
        for (int b = 0; b < 128; ++b) sum += block_mass[b];
        total_mass_sh = sum;
    }
    __syncthreads();

    // Exact 1024-element bitonic sort in descending (value, -id) order
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int p = tid; p < 512; p += 256) {
                const int blk = p / j;
                const int off = p % j;
                const int idx = blk * (2 * j) + off;
                const int ixj = idx + j;
                const bool want_first_better = ((idx & k) == 0);
                const Choice a = arr[idx];
                const Choice b = arr[ixj];
                const bool a_better = choice_better(a, b);
                if (want_first_better != a_better) {
                    arr[idx] = b;
                    arr[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    const double max_d = double(max_f);
    const double temp = params->temperature;
    for (int i = tid; i < 1024; i += 256) {
        w_arr[i] = (arr[i].id == 0x7fffffff) ? 0.0 : exp((double(arr[i].value) - max_d) / temp);
    }
    __syncthreads();

    if (tid == 0) {
        const double total_mass = total_mass_sh;
        if (!isfinite(total_mass) || total_mass <= 0.0) {
            *out_id = -1;
            return;
        }
        const double top_p = params->top_p;
        const double u = params->u;
        if (top_p < 1.0) {
            const double cutoff = total_mass * top_p;
            double mass = 0.0;
            int cut = 0;
            for (int i = 0; i < 1024; ++i) {
                if (arr[i].id == 0x7fffffff) break;
                mass += w_arr[i];
                if (mass >= cutoff) {
                    cut = i + 1;
                    break;
                }
            }
            // A block's ninth choice may outrank another block's first.
            // The best eighth choice bounds every unreported candidate.
            Choice bound = {-INFINITY, 0x7fffffff};
            for (int b = 0; b < 128; ++b)
                bound = best_choice(bound, top_in[b * 8 + 7]);
            // CPU sums serially in ID order. Defer ambiguous FP64 cutoffs.
            const double eps = total_mass * 1.e-10;
            if (!cut || choice_better(bound, arr[cut-1]) ||
                mass - cutoff <= eps || cutoff - (mass - w_arr[cut-1]) <= eps) {
                *out_id = -2; // fallback to exact CPU Sampler::select
                return;
            }
            double draw = u * mass;
            for (int i = 0; i < cut; ++i) {
                if (fabs(draw - w_arr[i]) <= eps) {
                    *out_id = -2;
                    return;
                }
                if (draw < w_arr[i]) {
                    *out_id = arr[i].id;
                    return;
                }
                draw -= w_arr[i];
            }
            *out_id = arr[0].id;
        } else {
            double draw = u * total_mass;
            for (int i = 0; i < 1024; ++i) {
                if (arr[i].id == 0x7fffffff) break;
                if (draw < w_arr[i]) {
                    *out_id = arr[i].id;
                    return;
                }
                draw -= w_arr[i];
            }
            *out_id = -2; // fallback to exact CPU Sampler::select
        }
    }
}

// Full-distribution Qwen sampling. Contiguous slices preserve vocabulary order.
// Reuse the 128 mass slots and the first 128 Choice slots from nucleus sampling.
extern "C" __global__ __launch_bounds__(256) void qwen_full_pass1(
    const float *scores, int vocab, const GpuSampleParams *params,
    double *mass, float *peaks) {
    __shared__ float mx[256];
    __shared__ double sums[256];
    int t=threadIdx.x, b=blockIdx.x, first=b*2048+8*t;
    float peak=-INFINITY;
    for(int i=first;i<first+8 && i<vocab;i++) peak=fmaxf(peak,scores[i]);
    mx[t]=peak;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(t<d) mx[t]=fmaxf(mx[t],mx[t+d]);
        __syncthreads();
    }
    double sum=0;
    for(int i=first;i<first+8 && i<vocab;i++)
        sum+=exp((double(scores[i])-mx[0])/params->temperature);
    sums[t]=sum;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(t<d) sums[t]+=sums[t+d];
        __syncthreads();
    }
    if(!t){ mass[b]=sums[0]; peaks[b]=mx[0]; }
}

extern "C" __global__ __launch_bounds__(256) void qwen_full_pass2(
    const float *scores, int vocab, const GpuSampleParams *params,
    const double *mass, const float *peaks, int *out) {
    __shared__ double sums[256],draw,eps;
    __shared__ float peak;
    __shared__ int block,lane;
    int t=threadIdx.x;
    if(!t){
        *out=-2;
        peak=-INFINITY;
        for(int i=0;i<128;i++) peak=fmaxf(peak,peaks[i]);
        block=lane=-1;
    }
    __syncthreads();
    if(t<128) sums[t]=mass[t]*exp((double(peaks[t])-peak)/params->temperature);
    __syncthreads();
    if(!t){
        double total=0;
        for(int i=0;i<128;i++) total+=sums[i];
        // Bound CPU sequential sum and subtraction error over <=262144 IDs.
        eps=total*2e-10;
        draw=params->u*total;
        for(int i=0;i<128;i++){
            if(draw<sums[i]){block=i;break;}
            draw-=sums[i];
        }
    }
    __syncthreads();
    if(block<0 || vocab>128*2048) return;
    int first=2048*block+8*t;
    double weights[8],sum=0;
    for(int i=0;i<8;i++){
        weights[i]=first+i<vocab?exp((double(scores[first+i])-peak)/params->temperature):0.;
        sum+=weights[i];
    }
    sums[t]=sum;
    __syncthreads();
    if(!t){
        for(int i=0;i<256;i++){
            if(draw<sums[i]){lane=i;break;}
            draw-=sums[i];
        }
    }
    __syncthreads();
    if(t==lane){
        double r=draw;
        for(int i=0;i<8;i++){
            if(r<weights[i]){
                if(r>eps && weights[i]-r>eps) *out=first+i;
                return;
            }
            r-=weights[i];
        }
    }
}

// System-scope completion signal for low-latency Windows WDDM host polling.
// Grid: (1, 1), Block: (32, 1)
extern "C" __global__ __launch_bounds__(32) void omega_signal_seq(
    unsigned int* __restrict__ host_flag,
    unsigned int seq
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile unsigned int*>(host_flag) = seq;
    }
}

// Copy small device u32 payload (<= 16 words) directly into mapped pinned host memory
// on the compute queue, avoiding SDMA engine switches, then publish completion seq.
// Grid: (1, 1), Block: (32, 1)
extern "C" __global__ __launch_bounds__(32) void omega_copy_u32_and_signal(
    const unsigned int* __restrict__ src,
    unsigned int* __restrict__ host_dst,
    int count,
    unsigned int* __restrict__ host_flag,
    unsigned int seq
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int n = count < 16 ? count : 16;
        for (int i = 0; i < n; ++i) {
            host_dst[i] = src[i];
        }
        __threadfence_system();
        *reinterpret_cast<volatile unsigned int*>(host_flag) = seq;
    }
}

