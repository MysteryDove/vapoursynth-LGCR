// Compile-time SIMD vocabulary shared by CPU pipeline stages.
#pragma once

#include <algorithm>
#include <cmath>

#if LGCR_SIMD
#define HWY_HEADER_ONLY
#define HWY_COMPILE_ONLY_STATIC
#include <hwy/highway.h>
#endif

namespace lgcr {

struct ScalarBackend {
    using Vec = float;
    using Mask = bool;
    static constexpr int lanes = 1;

    static Vec load(const float *p) { return *p; }
    static void store(float *p, Vec value) { *p = value; }
    static Vec set1(float value) { return value; }
    static Vec zero() { return 0.0f; }
    static Vec add(Vec a, Vec b) { return a + b; }
    static Vec sub(Vec a, Vec b) { return a - b; }
    static Vec mul(Vec a, Vec b) { return a * b; }
    static Vec fmadd(Vec a, Vec b, Vec c) { return a * b + c; }
    static Vec abs(Vec value) { return std::fabs(value); }
    static Vec min(Vec a, Vec b) { return std::min(a, b); }
    static Vec max(Vec a, Vec b) { return std::max(a, b); }
    static Vec sqrt(Vec value) { return std::sqrt(value); }
    static Vec rcp(Vec value) { return 1.0f / value; }
    static Mask greater(Vec a, Vec b) { return a > b; }
    static Vec select(Mask mask, Vec yes, Vec no) { return mask ? yes : no; }
    static float horizontalSum(Vec value) { return value; }
    static float horizontalMin(Vec value) { return value; }
    static float horizontalMax(Vec value) { return value; }
};

#if LGCR_SIMD
// One static Highway target per binary. Keep the same scalar tail and
// boundary semantics for four-lane NEON and eight-lane AVX2.
namespace hn = hwy::HWY_NAMESPACE;
inline constexpr hn::CappedTag<float, 8> df;
inline constexpr hn::CappedTag<double, 4> dd;
inline constexpr hn::Rebind<int32_t, decltype(df)> di;
inline constexpr hn::Rebind<float, decltype(dd)> dh;
using FloatVec = hn::Vec<decltype(df)>;
using DoubleVec = hn::Vec<decltype(dd)>;
using IndexVec = hn::Vec<decltype(di)>;
inline constexpr int kLanes = hn::MaxLanes(df);
inline constexpr int kDoubles = hn::MaxLanes(dd);
static_assert(kLanes == 4 || kLanes == 8);
static_assert(kDoubles * 2 == kLanes);

inline FloatVec permute(FloatVec v, IndexVec indices) {
    return hn::TableLookupLanes(v, hn::IndicesFromVec(df, indices));
}

struct HighwayBackend {
    using Vec = FloatVec;
    using Mask = hn::Mask<decltype(df)>;
    static constexpr int lanes = kLanes;

    static Vec load(const float *p) { return hn::LoadU(df, p); }
    static void store(float *p, Vec value) { hn::StoreU(value, df, p); }
    static Vec set1(float value) { return hn::Set(df, value); }
    static Vec zero() { return hn::Zero(df); }
    static Vec add(Vec a, Vec b) { return hn::Add(a, b); }
    static Vec sub(Vec a, Vec b) { return hn::Sub(a, b); }
    static Vec mul(Vec a, Vec b) { return hn::Mul(a, b); }
    static Vec fmadd(Vec a, Vec b, Vec c) { return hn::MulAdd(a, b, c); }
    static Vec abs(Vec v) { return hn::Abs(v); }
    static Vec min(Vec a, Vec b) { return hn::Min(a, b); }
    static Vec max(Vec a, Vec b) { return hn::Max(a, b); }
    static Vec sqrt(Vec a) { return hn::Sqrt(a); }
    static Vec rcp(Vec x) {
        Vec r = hn::ApproximateReciprocal(x);
        r = hn::Mul(r, hn::NegMulAdd(x, r, set1(2)));
#if HWY_ARCH_ARM
        // NEON starts with fewer significant bits than x86.
        r = hn::Mul(r, hn::NegMulAdd(x, r, set1(2)));
#endif
        return r;
    }
    static Mask greater(Vec a, Vec b) { return hn::Gt(a, b); }
    static Vec select(Mask mask, Vec yes, Vec no) { return hn::IfThenElse(mask, yes, no); }
    static float horizontalSum(Vec v) {
        // Keep the original pairwise reduction order before quantizing to 16 bits.
        const auto s = hn::Add(hn::LowerHalf(dh, v), hn::UpperHalf(dh, v));
        float p[kDoubles];
        hn::StoreU(s, dh, p);
        if constexpr (kDoubles == 4) return (p[0] + p[1]) + (p[2] + p[3]);
        return p[0] + p[1];
    }
    static float horizontalMin(Vec v) { return hn::ReduceMin(df, v); }
    static float horizontalMax(Vec v) { return hn::ReduceMax(df, v); }
};
using NativeBackend = HighwayBackend;
#else
using NativeBackend = ScalarBackend;
#endif
} // namespace lgcr
