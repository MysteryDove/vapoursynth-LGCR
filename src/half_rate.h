#pragma once
#include "lgcr.h"

namespace lgcr {
#if LGCR_SIMD
// Several 2:1 candidates use 4, 8, 12, 13 or 18 taps with a constant interior
// phase. Work across outputs but retain resampleHFixed's exact per-lane
// float reduction tree and its double-precision tail. HalfRateRange rounds
// count down to full SIMD groups before calling this function.
template <int Taps, bool Left = false>
void horizontalHalfRate(const float *src, float *dst, int count, const float *weights) {
    constexpr int block = 128;
    static_assert(!Left || Taps == 4 || Taps == 8);
    static_assert(block % kLanes == 0 && (kLanes == 4 || kLanes == 8));
    constexpr int full = Taps / kLanes * kLanes;
    constexpr int lastPair = (Taps - 1) / 2;
    float even[block + lastPair], odd[block + lastPair];
    for (int left = 0; left < count; left += block) {
        const int width = std::min(block, count - left);
        const float *in = src + 2 * left;
        for (int j = 0; j < width; j += kLanes) {
            FloatVec a, b;
            hn::LoadInterleaved2(df, in + 2 * j, a, b);
            hn::StoreU(a, df, even + j);
            hn::StoreU(b, df, odd + j);
        }
        // With an odd tap count the last window ends on an even sample.
        // Its odd partner may lie beyond the source row.
        for (int j = width; j < width + lastPair; ++j) {
            even[j] = in[2 * j];
            if (Taps % 2 == 0 || j + 1 < width + lastPair) odd[j] = in[2 * j + 1];
        }
        // On AVX2 the entire bilinear kernel is a double-precision
        // tail. Load four floats at a time to avoid splitting vectors.
        if constexpr (Left && Taps == 4 && kLanes == 8) {
            for (int j = 0; j < width; j += kDoubles) {
                auto tap = [&](const float *p) { return hn::PromoteTo(dd, hn::LoadU(dh, p + j)); };
                auto sum = hn::Mul(hn::Set(dd, weights[1]), tap(odd));
                sum = hn::MulAdd(hn::Set(dd, weights[2]), tap(even + 1), sum);
                sum = hn::MulAdd(hn::Set(dd, weights[3]), tap(odd + 1), sum);
                hn::StoreU(hn::DemoteTo(dh, sum), dh, dst + left + j);
            }
            continue;
        }
        for (int j = 0; j < width; j += kLanes) {
            auto tap = [&](int k) { return hn::LoadU(df, (k % 2 ? odd : even) + j + k / 2); };
            FloatVec lane[kLanes];
            for (auto &value : lane)
                value = hn::Zero(df);
            auto zeroTap = [](int k) { return Left && k % 2 == 0 && k != Taps / 2; };
            for (int k = 0; k < full; ++k)
                if (!zeroTap(k))
                    lane[k % kLanes] = hn::MulAdd(hn::Set(df, weights[k]), tap(k), lane[k % kLanes]);
            for (int k = 0; k < kDoubles; ++k)
                lane[k] = hn::Add(lane[k], lane[k + kDoubles]);
            auto sum = hn::Add(lane[0], lane[1]);
            if constexpr (kDoubles == 4) sum = hn::Add(sum, hn::Add(lane[2], lane[3]));
            if constexpr (full < Taps) {
                auto lo = hn::PromoteTo(dd, hn::LowerHalf(dh, sum));
                auto hi = hn::PromoteTo(dd, hn::UpperHalf(dh, sum));
                for (int k = full; k < Taps; ++k) {
                    if (zeroTap(k)) continue;
                    const auto w = hn::Set(dd, double(weights[k]));
                    const auto value = tap(k);
                    lo = hn::MulAdd(w, hn::PromoteTo(dd, hn::LowerHalf(dh, value)), lo);
                    hi = hn::MulAdd(w, hn::PromoteTo(dd, hn::UpperHalf(dh, value)), hi);
                }
                sum = hn::Combine(df, hn::DemoteTo(dh, hi), hn::DemoteTo(dh, lo));
            }
            hn::StoreU(sum, df, dst + left + j);
        }
    }
}
// Only combine positions with exactly matching kernels and a two-pixel
// step. Clamped edges and any leftover columns retain the regular path.
struct HalfRateRange {
    int begin, end;

    HalfRateRange(const WeightTable &t, int width, int left, int right) : begin(left), end(left) {
        while (begin < right && t.start[begin] < 0)
            ++begin;
        for (end = begin; end < right; ++end) {
            if (t.start[end] + t.sup > width || t.start[end] != t.start[begin] + 2 * (end - begin) ||
                std::memcmp(t.w.data() + size_t(begin) * t.sup, t.w.data() + size_t(end) * t.sup,
                            size_t(t.sup) * sizeof(float)) != 0)
                break;
        }
        end -= (end - begin) % kLanes;
    }
};
#endif
} // namespace lgcr
