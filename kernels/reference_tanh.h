#pragma once
// Match the Windows x64 FMA math path used by the Rust CPU reference.
// exp2(j/32) split into a leading part and a remainder for tanh range reduction.
__device__ static const float power_hi[] = {
    0x1.0000000000000p+0f, 0x1.0580000000000p+0f, 0x1.0b00000000000p+0f, 0x1.1100000000000p+0f,
    0x1.1700000000000p+0f, 0x1.1d00000000000p+0f, 0x1.2380000000000p+0f, 0x1.2980000000000p+0f,
    0x1.3000000000000p+0f, 0x1.3700000000000p+0f, 0x1.3d80000000000p+0f, 0x1.4480000000000p+0f,
    0x1.4b80000000000p+0f, 0x1.5300000000000p+0f, 0x1.5a80000000000p+0f, 0x1.6200000000000p+0f,
    0x1.6a00000000000p+0f, 0x1.7180000000000p+0f, 0x1.7a00000000000p+0f, 0x1.8200000000000p+0f,
    0x1.8a80000000000p+0f, 0x1.9300000000000p+0f, 0x1.9c00000000000p+0f, 0x1.a500000000000p+0f,
    0x1.ae80000000000p+0f, 0x1.b780000000000p+0f, 0x1.c180000000000p+0f, 0x1.cb00000000000p+0f,
    0x1.d580000000000p+0f, 0x1.df80000000000p+0f, 0x1.ea00000000000p+0f, 0x1.f500000000000p+0f,
};
__device__ static const float power_lo[] = {
    0x0.0p+0f, 0x1.b0d3100000000p-12f, 0x1.561b3e0000000p-10f, 0x1.80e8080000000p-11f,
    0x1.5c1e3c0000000p-11f, 0x1.21cc5a0000000p-10f, 0x1.e9b9c00000000p-14f, 0x1.a77d460000000p-10f,
    0x1.bf828c0000000p-10f, 0x1.a737380000000p-12f, 0x1.a993040000000p-10f, 0x1.8218180000000p-10f,
    0x1.f6b54c0000000p-10f, 0x1.0ad5a60000000p-10f, 0x1.83eea40000000p-11f, 0x1.1fac0e0000000p-10f,
    0x1.3cccf00000000p-13f, 0x1.dd7a3a0000000p-10f, 0x1.1473e80000000p-12f, 0x1.6266520000000p-10f,
    0x1.39508a0000000p-10f, 0x1.cdec320000000p-10f, 0x1.2460a80000000p-10f, 0x1.40ec8e0000000p-10f,
    0x1.3f32b00000000p-13f, 0x1.ddbcbe0000000p-10f, 0x1.9bdd800000000p-12f, 0x1.c8373a0000000p-10f,
    0x1.8dcf800000000p-16f, 0x1.25ccde0000000p-10f, 0x1.2be8a80000000p-10f, 0x1.d96da00000000p-14f,
};

__device__ static float reference_tanh(float x) {
    const float a = fabsf(x);
    if (a < 0x1p-13f || isnan(x)) return x;
    if (a > 10.f) return copysignf(1.f, x);
    float result;
    if (a <= 1.f) {
        const bool small = a < 0.9f;
        const float z = a * a;
        float num = fmaf(z, small ? 4.89163103339e-5f : 3.82753496524e-5f,
                          small ? -0.00146283558570f : -0.00123256444931f);
        num = fmaf(z, num, small ? -0.281928062439f : -0.240698590875f);
        const float den = fmaf(z, small ? 0.342701792717f : 0.292529076338f,
                               small ? 0.845784187317f : 0.722097396851f);
        result = a + __fdiv_rn((z*a)*num, den);
    } else {
        const float twice = a+a;
        const int n = (int)fmaf(twice, 46.16624069213867f, 0.5f);
        const float r1 = fmaf(-(float)n, 0.02165985107421875f, twice);
        const float tail = -(float)n * 9.983182280848268e-7f;
        const float r = fmaf(-(float)n, 9.983182280848268e-7f, r1);
        const float poly = r1 + fmaf(r*r, fmaf(r, 1.f/6.f, 0.5f), tail);
        const int j = n & 31;
        const float hi = power_hi[j], lo = power_lo[j];
        const float e = hi + fmaf(hi+lo, poly, lo);
        result = 1.f - __fdiv_rn(2.f, ldexpf(e, n >> 5) + 1.f);
    }
    return copysignf(result, x);
}
