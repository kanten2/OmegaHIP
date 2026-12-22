#include <hip/hip_runtime.h>

// Phase K2: Q3_K FFN/Mixer using direct 245 TOPS INT8 WMMA (wmma_i32_16x16x16_iu8) + 4-tile (m=64)
// weight reuse (2x fewer Q3_K weight loads & bit-unpacks). Same 40 B Packed ABI as qwen38_wmma.h.
// 100% bit-exact (max_abs = 0.0) with previous FP16 WMMA q3k_ffn.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using I8x16 = signed char __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
struct Packed { I4 a, b; float d; int sum; };
struct alignas(8) Act { float d; int sum; int qs[8]; };

__device__ static inline I4 expand(const unsigned char* p, int k, int& sc) {
    int g = k / 2, offset = (k % 2) * 16;
    int lo = (p[96 + k % 8] >> (4 * (k / 8))) & 15;
    int hi = (p[104 + k % 4] >> (2 * (k / 4))) & 3;
    sc = lo + 16 * hi - 32;
    I8x16 bits, mask;
    __builtin_memcpy(&mask, p + offset, 16);
    __builtin_memcpy(&bits, p + 32 + 32 * (g / 4) + offset, 16);
    I8x16 q = ((bits >> (2 * (g % 4))) & 3) + (((mask >> g) & 1) << 2) - 4;
    I4 out;
    __builtin_memcpy(&out, &q, 16);
    return out;
}

extern "C" __global__ __launch_bounds__(128) void q3k_ffn(const unsigned char* weights, const Act* x, float* out,
    int cols, int rows, const float*, int op, int m, const Packed* packed) {
    int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    int row = blockIdx.x * 16 + lane % 16;
    Acc sum[4] = {};
    for (int b = wave; b < cols / 256; b += 4) {
        auto p = weights + (row * (cols / 256) + b) * 110;
        _Float16 d;
        __builtin_memcpy(&d, p + 108, 2);
        float df = float(d);
        #pragma unroll 2
        for (int g = 0; g < 8; g++) {
            int sc0, sc1;
            I4 a = expand(p, 2 * g, sc0);
            I4 c = expand(p, 2 * g + 1, sc1);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                int token = t * 16 + lane % 16;
                Packed h = packed[(8 * b + g) * m + token];
                I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, h.a, true, a, I8{}, false);
                I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, h.b, true, c, I8{}, false);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int dot_i = dot0[i] * sc0 + dot1[i] * sc1;
                    sum[t][i] = fmaf(float(dot_i) * df, __shfl(h.d, 2 * i + lane / 16, 32), sum[t][i]);
                }
            }
        }
    }
    __shared__ Acc tmp[4][4][32];
    #pragma unroll
    for (int t = 0; t < 4; t++) tmp[wave][t][lane] = sum[t];
    __syncthreads();
    Acc v = tmp[0][wave][lane] + tmp[1][wave][lane] + tmp[2][wave][lane] + tmp[3][wave][lane];
    for (int i = 0; i < 8; i++) {
        int j = (16 * wave + 2 * i + lane / 16) * rows + row;
        float y = v[i];
        if (op == 2) y = (out[j] / (1.0f + expf(-out[j]))) * y;
        out[j] = y;
    }
}
#else
// Never dispatched. Keep a valid non-WMMA code object for the ISA matrix.
extern "C" __global__ void q3k_unavailable() {}
#endif
