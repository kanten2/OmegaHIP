#pragma once
// 2^(j/64), rounded to double; use the same reduced cubic as Windows x64 expf.
#include "exp2_64.inc"
static __device__ float softmax_exp(float x) {
    if (isnan(x)) return x;
    if (x <= -104.f) return 0.f;
    double v = x;
    int k = __double2int_rn(v * 0x1.71547652b82fep+6);
    double r = fma(-double(k), 0x1.62e42fefa39efp-7, v);
    double p = fma(r*r, fma(r, 1.0/6.0, 0.5), r);
    double a = exp2_64[k & 63];
    return float(ldexp(fma(a, p, a), (k - (k & 63)) / 64));
}

