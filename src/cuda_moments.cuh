#pragma once
#include <cuda_runtime.h>

namespace lgcr {
namespace {
// Consumer GPUs have limited FP64 throughput. Keep the affine window
// sums in registers and reserve full precision for the model selector.
// See fit.h for the moment layout.

// Every finite moment is either zero or a multiple of 2^-298 and
// is below 2^263 in magnitude. Both parts of 1/25 are positive,
// so this also preserves infinities and signed zero. Rounding the
// low coefficient and its product contributes < 2^-103 relative.
// A binary64 numerator divided by 25 is at least 1/50 ulp from a
// rounding midpoint. The final FMA therefore rounds as native /25.
struct FitMoment {
    double value;
    __host__ __device__ __forceinline__ FitMoment operator+(FitMoment b) const { return {value + b.value}; }
    __host__ __device__ __forceinline__ double operator/(int count) const {
#ifdef __CUDA_ARCH__
        if (count == 25)
            return __fma_rn(value, 0x1.47ae147ae147ap-5, __dmul_rn(value, 0x1.c28f5c28f5c29p-58));
#endif
        return value / count;
    }
};

// fitPatch selects one of three cross terms and one of two soft guides
// at run time. Keep every load statically indexed so those selections do
// not force all 27 column sums into per-thread local memory.
struct RegisterMoments {
    const double (&values)[27];
    __host__ __device__ __forceinline__ FitMoment operator[](int i) const {
        if (i >= 24) return {i == 24 ? values[24] : (i == 25 ? values[25] : values[26])};
        double v = 0;
#pragma unroll
        for (int k = 0; k < 24; ++k)
            if (i == k) v = values[k];
        return {v};
    }
};

// The hardware seed uses the high word of a normal binary64 input.
// Refine it with 1 + r + r^2, r = 1 - x * seed. A relative seed error
// below 2^-18 contributes less than 2^-54 after the cubic correction.
// Callers either bound the denominator or handle exceptional cases.
__device__ __forceinline__ double fitReciprocal(double x) {
    double seed;
    asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(seed) : "d"(x));
    const double r = __fma_rn(-x, seed, 1.);
    return __fma_rn(seed, __fma_rn(r, r, r), seed);
}

// Recheck the slope near binary32 midpoints and in the binary32
// subnormal range. Eight double ulps cover the cubic refinement,
// the final product and the rounding of the reference division.
__device__ __forceinline__ float2 slopePair(double u, double v, double s, double power, double chroma,
                                            double invC, double &q) {
    auto needsDivision = [](double p) {
        const unsigned e = (unsigned(__double2hiint(p)) >> 20) & 2047u;
        const unsigned lo = unsigned(__double2loint(p));
        return e - 872u < 25u || ((lo - 0x10000000u + 8u) & 0x1fffffffu) <= 16u;
    };
    const unsigned e = unsigned(__double2hiint(s)) >> 20;
    const double inv = fitReciprocal(s);
    const double a = __dmul_rn(u, inv), b = __dmul_rn(v, inv);
    // Share the reciprocal across both slopes and the confidence.
    // Only q may round differently. Its sole cutoff uses the original
    // division throughout a wide neighborhood of 1e-9.
    q = fmin(1., power * inv * invC);
    const unsigned ec = unsigned(__double2hiint(chroma)) >> 20;
    const bool nearCut = unsigned(__double2hiint(q)) - unsigned(__double2hiint(1e-9)) + 1u <= 2u;
    if (e - 723u >= 600u || ec - 723u >= 600u || nearCut || needsDivision(a) || needsDivision(b)) {
        q = fmin(1., power / (s * chroma));
        return make_float2(float(u / s), float(v / s));
    }
    return make_float2(float(a), float(b));
}

// Sum U, V and the three sharp guides in two integer parts. Zero
// and floats with 2^-21 <= |x| < 2 are exact multiples of 2^-44.
// Adding 6 rounds to a multiple of 2^-21. The residual is at most
// 2^-22 in magnitude, so adding 1.5 * 2^-21 preserves every bit.
// Subtracting the bias bit patterns gives signed counts of 2^-21
// and 2^-44. Each sum fits in 28 signed bits. Unsigned arithmetic
// also permits wraparound in lanes that need the binary64 fallback.
struct SplitSum {
    unsigned coarse, fine;

    __device__ __forceinline__ bool add(float x) {
        const unsigned mag = __float_as_uint(x) & 0x7fffffffu;
        const float t = __fadd_rn(x, 6.f);
        const float e = __fsub_rn(x, __fsub_rn(t, 6.f));
        coarse += __float_as_uint(t) - __float_as_uint(6.f);
        fine += __float_as_uint(__fadd_rn(e, 0x1.8p-21f)) - __float_as_uint(0x1.8p-21f);
        return mag == 0u || (mag >> 23) - 106u <= 21u;
    }
};

// Accumulate products in two FP32 registers. FastTwoSum recovers the
// subtraction error in sum - next. Adding it to the FMA residual recovers
// the rounding error of the dot product, even when the signs differ.
// The SplitSum range keeps every term on a 2^-88 grid, above underflow.
// For u = 2^-24, each residual costs at most 4 u^2 times the absolute
// product sum. Five rows and three pair merges, including accumulation
// of their residuals, fit inside the 256 u^2 guard used by regress.
struct ProductSum {
    float sum, error;

    __device__ __forceinline__ void add(float x, float y) {
        const float next = __fmaf_rn(x, y, sum);
        const float d = __fsub_rn(sum, next);
        const float correction = fabsf(sum) <= fabsf(next)
                                     ? __fsub_rn(sum, __fadd_rn(next, d))
                                     : __fsub_rn(__fsub_rn(sum, d), next);
        error += __fadd_rn(correction, __fmaf_rn(x, y, d));
        sum = next;
    }

    // Merge the left and right pairs with the center column. Every lane
    // participates, including the two lanes of halo at each end.
    __device__ __forceinline__ double acrossFive() const {
        constexpr unsigned warp = 0xffffffffu;
        ProductSum result = *this, pair = *this;
        pair.add(__shfl_down_sync(warp, sum, 1), 1.f);
        pair.error += __shfl_down_sync(warp, error, 1);
        result.add(__shfl_up_sync(warp, pair.sum, 2), 1.f);
        result.error += __shfl_up_sync(warp, pair.error, 2);
        result.add(__shfl_down_sync(warp, pair.sum, 1), 1.f);
        result.error += __shfl_down_sync(warp, pair.error, 1);
        return double(result.sum) + double(result.error);
    }
};

} // namespace
} // namespace lgcr
