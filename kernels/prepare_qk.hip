#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Match Rust's left-to-right norm and convolution before the cached K is rounded.
extern "C" __global__ void inkling_prepare_qk(const float* gate_query, const float* raw_keys,
    const float* q_scale, const float* conv, const float* dynamic, float* query, float* keys,
    int first, int q_width, int k_width, int gate_width) {
    const int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x, pos = first + t;
    const bool key = h >= q_width / 128;
    const int head = key ? h - q_width / 128 : h;
    const int c = head * 128 + lane;
    float x;
    if (key) {
        const float* row = raw_keys + pos * k_width + c;
        float sum = 0;
        for (int lag = 0; lag <= min(pos,3); ++lag)
            sum = __fadd_rn(sum,__fmul_rn(row[-lag*k_width],conv[4*c+3-lag]));
        if (dynamic) {
            const float* d = dynamic + (t * (k_width/128) + head)*4;
            for (int lag = 0; lag <= min(pos,3); ++lag)
                sum = __fadd_rn(sum,__fmul_rn(row[-lag*k_width],d[lag]));
        }
        x = __fmul_rn(__fadd_rn(*row,sum),dynamic ? (1.f/3.f) : 0.4472135901451111f);
    } else x = __fmul_rn(gate_query[t*(q_width+gate_width)+gate_width+c],q_scale[c]);
    __shared__ float squares[128];
    __shared__ float scale;
    squares[lane] = __fmul_rn(x,x);
    __syncthreads();
    if (!lane) {
        float sum = 0;
        for (int i=0;i<128;++i) sum = __fadd_rn(sum,squares[i]);
        const float denominator = float(sqrt(double(sum))) + 1.e-6f;
        scale = fminf(1.f,float(double(22.627417f) / double(denominator)));
    }
    __syncthreads();
    x = __fmul_rn(x,scale);
    if (key) keys[pos*k_width+c] = __half2float(__float2half_rn(x));
    else query[t*q_width+c] = x;
}
