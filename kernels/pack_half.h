#pragma once
// Integer rounding preserves FP16 subnormals regardless of the device denormal mode.
__device__ static unsigned short pack_half(float value) {
    unsigned bits = __float_as_uint(value);
    unsigned sign = (bits >> 16) & 0x8000;
    unsigned exp = (bits >> 23) & 255;
    unsigned frac = bits & 0x7fffff;
    if (exp == 255) return sign | (frac ? 0x7e00 : 0x7c00);
    if (exp > 142) return sign | 0x7c00;
    if (exp < 102) return sign;
    unsigned shift = exp < 113 ? 126 - exp : 13;
    unsigned mant = exp < 113 ? frac | 0x800000 : frac;
    unsigned rounded = (mant + ((1u << (shift-1))-1) + ((mant >> shift)&1)) >> shift;
    return sign | ((exp < 113 ? 0 : (exp-112)<<10) + rounded);
}

