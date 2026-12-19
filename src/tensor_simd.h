#pragma once

#include "backend.h"
#include <cstring>

// These kernels use AVX2 and follow GCC's FMA contraction order in
// the scalar tensor and affine expressions. Retain scalar sampling on
// targets with other rounding behavior.
#if LGCR_SIMD && HWY_ARCH_X86 && HWY_NATIVE_FMA && defined(__GNUC__) && !defined(__clang__)
#define LGCR_TENSOR_GATHER 1
namespace lgcr {

// Two adjacent samples per lane. Group lanes (0,1) and (2,3)
// separately in each 128-bit block, matching InterleaveLower/Upper.
template <class D, class Index>
inline hn::VFromD<D> loadTensorPairs(D d, const float *src, const Index *indices) {
    const hn::CappedTag<float, 4> d4;
    const hn::CappedTag<uint64_t, 2> d64;
    // Bit copies allow unaligned pairs without aliasing a float array.
    auto load = [&](int i) {
        uint64_t bits;
        std::memcpy(&bits, src + indices[i], sizeof(bits));
        return bits;
    };
    auto pair = [&](int i) {
        return hn::BitCast(d4, hn::Dup128VecFromValues(d64, load(i), load(i + 1)));
    };
    if constexpr (hn::MaxLanes(D{}) == 8)
        return hn::Combine(d, pair(4), pair(0));
    else
        return pair(0);
}

// ConcatEven/Odd concatenate whole halves. Restore block-local order
// by swapping the middle two pairs when the vector spans two blocks.
inline FloatVec tensorPairOrder(FloatVec v) {
    if constexpr (kLanes == 8) {
        const hn::Repartition<uint64_t, decltype(df)> d64;
        return hn::BitCast(df, hn::Per4LaneBlockShuffle<3, 1, 2, 0>(hn::BitCast(d64, v)));
    }
    return v;
}

// Common AVX2 math for the two filters that gather samples along the
// tensor axes. The scalar implementation reuses the rounded cross term
// in both squared lengths, including when the dominant axis changes.
struct TensorNormalVec {
    FloatVec nx, ny, coherence;
};

inline TensorNormalVec tensorNormalVec(FloatVec jxx, FloatVec jxy, FloatVec jyy) {
    // Match principalTensorDirection, leaving all ordinary lanes untouched.
    const auto large = hn::Gt(hn::Add(jxx, jyy), hn::Set(df, 0x1p62f));
    if (HWY_UNLIKELY(!hn::AllFalse(df, large))) {
        const auto scale = hn::IfThenElse(large, hn::Set(df, 0x1p-68f), hn::Set(df, 1.f));
        jxx = hn::Mul(jxx, scale);
        jxy = hn::Mul(jxy, scale);
        jyy = hn::Mul(jyy, scale);
    }
    const auto diff = hn::Sub(jxx, jyy);
    const auto cross = hn::Add(jxy, jxy);
    const auto cross2 = hn::Mul(cross, cross);
    const auto disc = hn::Sqrt(hn::MulAdd(diff, diff, cross2));
    const auto one = hn::Set(df, 1.f);
    const auto primary = hn::Add(disc, hn::Abs(diff));
    const auto valid = hn::Gt(disc, hn::Set(df, 1e-20f));
    const auto length2 = hn::MulAdd(primary, primary, cross2);
    const auto inv = hn::Div(one, hn::Sqrt(hn::IfThenElse(valid, length2, one)));
    const auto negative = hn::Lt(diff, hn::Zero(df));
    const auto nx = hn::IfThenElse(valid, hn::Mul(inv, hn::IfThenElse(negative, cross, primary)), one);
    const auto ny = hn::IfThenElseZero(valid, hn::Mul(inv, hn::IfThenElse(negative, primary, cross)));
    const auto trace = hn::Add(jxx, jyy);
    return {nx, ny, hn::Div(disc, hn::Add(trace, hn::Set(df, 1e-12f)))};
}

// Match bilinearFast's polynomial and intermediate rounding.
inline FloatVec bilinearVec(FloatVec a, FloatVec b, FloatVec c, FloatVec d, FloatVec fx, FloatVec fy) {
    const auto top = hn::MulAdd(hn::Sub(b, a), fx, a);
    const auto linear = hn::MulAdd(hn::Sub(c, a), fy, top);
    const auto mixed = hn::Add(hn::Sub(hn::Sub(a, b), c), d);
    return hn::MulAdd(hn::Mul(mixed, fx), fy, linear);
}

} // namespace lgcr
#else
#define LGCR_TENSOR_GATHER 0
#endif
