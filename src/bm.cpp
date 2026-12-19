#include "lgcr.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace lgcr {

namespace {

constexpr int patchSize = 8;
constexpr int blockStep = 8;
constexpr int searchRadius = 8;
constexpr int searchStep = 4;
constexpr int maxGroup = 4;
constexpr float invSqrt2 = 0.7071067811865475f;

struct PatchMatch {
    float cost = std::numeric_limits<float>::infinity();
    int x = 0;
    int y = 0;
};

void insertMatch(std::array<PatchMatch, maxGroup> &matches, int &count,
                 const PatchMatch &candidate) {
    int position = std::min(count, maxGroup - 1);
    if (count == maxGroup && candidate.cost >= matches[maxGroup - 1].cost) return;
    if (count < maxGroup)
        ++count;
    while (position > 0 && candidate.cost < matches[position - 1].cost) {
        matches[position] = matches[position - 1];
        --position;
    }
    matches[position] = candidate;
}

#if LGCR_SIMD
// Transpose four rows within each 128-bit block. On AVX2 the final
// exchange joins the upper and lower halves of each eight-pixel column.
inline void transpose4(FloatVec *v) {
    const auto a = hn::InterleaveLower(v[0], v[1]);
    const auto b = hn::InterleaveUpper(df, v[0], v[1]);
    const auto c = hn::InterleaveLower(v[2], v[3]);
    const auto d = hn::InterleaveUpper(df, v[2], v[3]);
    v[0] = hn::BitCast(df, hn::InterleaveLower(hn::BitCast(dd, a), hn::BitCast(dd, c)));
    v[1] = hn::BitCast(df, hn::InterleaveUpper(dd, hn::BitCast(dd, a), hn::BitCast(dd, c)));
    v[2] = hn::BitCast(df, hn::InterleaveLower(hn::BitCast(dd, b), hn::BitCast(dd, d)));
    v[3] = hn::BitCast(df, hn::InterleaveUpper(dd, hn::BitCast(dd, b), hn::BitCast(dd, d)));
}

inline void transpose(FloatVec *v) {
    transpose4(v);
    transpose4(v + 4);
    if constexpr (kLanes == 8) {
        for (int i = 0; i < 4; ++i) {
            const auto lo = v[i], hi = v[i + 4];
            v[i] = hn::ConcatLowerLower(df, hi, lo);
            v[i + 4] = hn::ConcatUpperUpper(df, hi, lo);
        }
    }
}
#endif

using B = NativeBackend;
using Vec = B::Vec;

// Detail coefficients stay in their odd slots. All coefficients except
// DC have the same threshold, so the permutation cancels in the inverse.
// Keep each Haar level rounded before the next butterfly. Fusing a
// multiply across levels can change decisions near the hard threshold.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
template <int N, bool Inverse, int Step = 1>
inline void haar(Vec *values) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // Static pair indices keep the working set in registers.
    if constexpr (Step < N) {
        const Vec scale = B::set1(invSqrt2);
        constexpr int gap = Inverse ? N / (2 * Step) : Step;
        for (int i = 0; i < N; i += 2 * gap) {
            const Vec a = values[i], b = values[i + gap];
            values[i] = B::mul(B::add(a, b), scale);
            values[i + gap] = B::mul(B::sub(a, b), scale);
        }
        haar<N, Inverse, 2 * Step>(values);
    }
}

constexpr int area = patchSize * patchSize;
using Matches = std::array<PatchMatch, maxGroup>;
template <int Count> using Patches = std::array<float, Count * area>;

// On four-lane targets transpose the left and right halves separately.
// Each lane then holds one independent row for the horizontal pass.
template <bool Inverse>
inline void horizontal(const float *src, int stride, float *dst) {
    for (int y = 0; y < patchSize; y += B::lanes) {
        Vec v[patchSize];
        for (int x = 0; x < patchSize; x += B::lanes)
            for (int i = 0; i < B::lanes; ++i)
                v[x + i] = B::load(src + (y + i) * stride + x);
#if LGCR_SIMD
        transpose(v);
#endif
        haar<patchSize, Inverse>(v);
#if LGCR_SIMD
        transpose(v);
#endif
        for (int x = 0; x < patchSize; x += B::lanes)
            for (int i = 0; i < B::lanes; ++i)
                B::store(dst + (y + i) * patchSize + x, v[x + i]);
    }
}

template <bool Inverse>
inline void vertical(float *patch) {
    for (int x = 0; x < patchSize; x += B::lanes) {
        Vec v[patchSize];
        for (int y = 0; y < patchSize; ++y)
            v[y] = B::load(patch + y * patchSize + x);
        haar<patchSize, Inverse>(v);
        for (int y = 0; y < patchSize; ++y)
            B::store(patch + y * patchSize + x, v[y]);
    }
}

template <int Count>
int filterPlane(const Plane &src, const Matches &matches, float threshold, Patches<Count> &patches) {
    for (int k = 0; k < Count; ++k) {
        float *patch = patches.data() + k * area;
        horizontal<false>(src.row(matches[k].y) + matches[k].x, src.stride, patch);
        vertical<false>(patch);
    }

    // Process the same spatial coefficients in two or four patches at once.
    // The retained count determines a single weight shared by U and V.
    int retained = 0;
    for (int i = 0; i < area; i += B::lanes) {
        Vec v[Count];
        for (int k = 0; k < Count; ++k)
            v[k] = B::load(patches.data() + k * area + i);
        haar<Count, false>(v);
        for (int k = 0; k < Count; ++k) {
#if LGCR_SIMD
            auto drop = hn::Lt(hn::Abs(v[k]), hn::Set(df, threshold));
            if (i == 0 && k == 0) drop = hn::AndNot(hn::FirstN(df, 1), drop);
            retained += kLanes - int(hn::CountTrue(df, drop));
            v[k] = hn::IfThenZeroElse(drop, v[k]);
#else
            if ((i || k) && std::fabs(v[k]) < threshold)
                v[k] = 0.0f;
            else
                ++retained;
#endif
        }
        haar<Count, true>(v);
        for (int k = 0; k < Count; ++k)
            B::store(patches.data() + k * area + i, v[k]);
    }

    for (int k = 0; k < Count; ++k) {
        float *patch = patches.data() + k * area;
        vertical<true>(patch);
        horizontal<true>(patch, patchSize, patch);
    }
    return retained;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

template <int Count>
void clampPatches(const Plane &src, const Matches &matches, Patches<Count> &patches) {
    // Recompute one row of extrema at a time from the immutable input.
    // No arrays of minima or maxima need to survive the transform.
    for (int y = 0; y < patchSize; ++y) {
        for (int x = 0; x < patchSize; x += B::lanes) {
            auto sample = [&](int k) { return B::load(src.row(matches[k].y + y) + matches[k].x + x); };
            Vec lo = sample(0), hi = lo;
            for (int k = 1; k < Count; ++k) {
                const Vec value = sample(k);
                lo = B::min(lo, value);
                hi = B::max(hi, value);
            }
            for (int k = 0; k < Count; ++k) {
                float *p = patches.data() + k * area + y * patchSize + x;
                B::store(p, B::min(hi, B::max(lo, B::load(p))));
            }
        }
    }
}

template <int Count>
void filterGroup(const Plane &sourceU, const Plane &sourceV, const Matches &matches, float threshold,
                 Plane &u, Plane &v, Plane &weights) {
    Patches<Count> filteredU, filteredV;
    int retained = filterPlane<Count>(sourceU, matches, threshold, filteredU);
    retained += filterPlane<Count>(sourceV, matches, threshold, filteredV);
    constexpr float window[patchSize] = {0.25f, 0.50f, 0.75f, 1.0f, 1.0f, 0.75f, 0.50f, 0.25f};
    const float scale = 1.0f / (1.0f + retained);
    clampPatches<Count>(sourceU, matches, filteredU);
    clampPatches<Count>(sourceV, matches, filteredV);
    // Shifted patches can overlap. Accumulate in match order on both axes.
    for (int k = 0; k < Count; ++k) {
        for (int y = 0; y < patchSize; ++y) {
            const int left = matches[k].x, top = matches[k].y + y;
            float *a = u.row(top) + left, *b = v.row(top) + left, *w = weights.row(top) + left;
            for (int x = 0; x < patchSize; x += B::lanes) {
                const int i = k * area + y * patchSize + x;
                const Vec weight = B::mul(B::mul(B::set1(scale), B::load(window + x)), B::set1(window[y]));
                B::store(a + x, B::fmadd(weight, B::load(filteredU.data() + i), B::load(a + x)));
                B::store(b + x, B::fmadd(weight, B::load(filteredV.data() + i), B::load(b + x)));
                B::store(w + x, B::add(B::load(w + x), weight));
            }
        }
    }
}

std::vector<int> blockStarts(int extent) {
    std::vector<int> starts;
    if (extent < patchSize)
        return starts;
    const int last = extent - patchSize;
    for (int position = 0; position <= last; position += blockStep)
        starts.push_back(position);
    if (starts.empty() || starts.back() != last)
        starts.push_back(last);
    return starts;
}

float patchCost(const Plane &guide, const Plane &u, const Plane &v,
                int ax, int ay, int bx, int by, float limit) {
    float cost = 0.0f;
    constexpr int samples = (patchSize / 2) * (patchSize / 2);
    for (int py = 0; py < patchSize; py += 2) {
        const float *ga = guide.row(ay + py) + ax;
        const float *gb = guide.row(by + py) + bx;
        const float *ua = u.row(ay + py) + ax;
        const float *ub = u.row(by + py) + bx;
        const float *va = v.row(ay + py) + ax;
        const float *vb = v.row(by + py) + bx;
        for (int px = 0; px < patchSize; px += 2) {
            const float dg = ga[px] - gb[px];
            const float du = ua[px] - ub[px];
            const float dv = va[px] - vb[px];
            cost += dg * dg + 0.25f * (du * du + dv * dv);
        }
        // Each term is nonnegative. Reject only strict overshoots so a
        // candidate exactly at the threshold is still eligible.
        if (cost > limit * samples) return std::numeric_limits<float>::infinity();
    }
    return cost / samples;
}

} // namespace

void collaborativeChromaFilter(const Plane &guide, Plane &u, Plane &v,
                               float guideSigma, PipelineMetrics *metrics) {
    if (u.w != v.w || u.h != v.h || u.w < patchSize || u.h < patchSize)
        return;

    Plane resizedGuide;
    const Plane *matchGuide = &guide;
    if (guide.w != u.w || guide.h != u.h) {
        resizedGuide = Plane(u.w, u.h);
        const double sx = double(guide.w) / u.w;
        const double sy = double(guide.h) / u.h;
        for (int y = 0; y < u.h; ++y) {
            float *row = resizedGuide.row(y);
            const double gy = (y + 0.5) * sy - 0.5;
            for (int x = 0; x < u.w; ++x)
                row[x] = bilinear(guide, (x + 0.5) * sx - 0.5, gy);
        }
        matchGuide = &resizedGuide;
    }

    Plane sourceU = std::move(u);
    Plane sourceV = std::move(v);
    u = Plane(sourceU.w, sourceU.h);
    v = Plane(sourceV.w, sourceV.h);
    Plane weights(sourceU.w, sourceU.h);
    u.fill(0.0f);
    v.fill(0.0f);
    weights.fill(0.0f);

    const std::vector<int> startsX = blockStarts(sourceU.w);
    const std::vector<int> startsY = blockStarts(sourceU.h);
    const float sigma = std::clamp(0.6f * guideSigma, 0.002f, 0.012f);
    const float hardThreshold = 2.7f * sigma;
    const float matchLimit = std::max(4e-5f, 4.0f * guideSigma * guideSigma);
    constexpr float blend = 0.65f;
    uint64_t groups = 0;
    uint64_t comparedPatches = 0;

    for (const int ay : startsY) {
        for (const int ax : startsX) {
            Matches matches{};
            int matchCount = 0;
            // Clamping is monotone in each axis. Skip repeated edge coordinates
            // without changing the scan order used to break ties.
            int previousY = -1;
            for (int dy = -searchRadius; dy <= searchRadius; dy += searchStep) {
                const int by = std::clamp(ay + dy, 0, sourceU.h - patchSize);
                if (by == previousY) continue;
                previousY = by;
                int previousX = -1;
                for (int dx = -searchRadius; dx <= searchRadius; dx += searchStep) {
                    const int bx = std::clamp(ax + dx, 0, sourceU.w - patchSize);
                    if (bx == previousX) continue;
                    previousX = bx;
                    const float cost = bx == ax && by == ay
                        ? 0.0f
                        : patchCost(*matchGuide, sourceU, sourceV, ax, ay, bx, by, matchLimit);
                    if (cost <= matchLimit)
                        insertMatch(matches, matchCount, { cost, bx, by });
                    ++comparedPatches;
                }
            }

            if (matchCount >= 4)
                filterGroup<4>(sourceU, sourceV, matches, hardThreshold, u, v, weights);
            else if (matchCount >= 2)
                filterGroup<2>(sourceU, sourceV, matches, hardThreshold, u, v, weights);
            else
                continue;
            ++groups;
        }
    }

    for (int y = 0; y < u.h; ++y) {
        float *outU = u.row(y);
        float *outV = v.row(y);
        const float *srcU = sourceU.row(y);
        const float *srcV = sourceV.row(y);
        const float *weight = weights.row(y);
        for (int x = 0; x < u.w; ++x) {
            if (weight[x] > 0.0f) {
                const float filteredU = outU[x] / weight[x];
                const float filteredV = outV[x] / weight[x];
                outU[x] = srcU[x] + blend * (filteredU - srcU[x]);
                outV[x] = srcV[x] + blend * (filteredV - srcV[x]);
            } else {
                outU[x] = srcU[x];
                outV[x] = srcV[x];
            }
        }
    }

    if (metrics)
        metrics->addWork(Stage::ApplyCollaborativeFilter,
                         uint64_t(u.w) * u.h, comparedPatches + groups);
}

} // namespace lgcr
