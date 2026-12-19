#pragma once

#include "fringe_direction.h"
#include "fringe_field.h"
#include "fringe_residual.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lgcr {
constexpr int fringeRadius = 4;
constexpr float fringeHighlight = .76f;
constexpr float fringeContrast = .14f;

#ifdef __CUDACC__
#define LGCR_FRINGE_INLINE __host__ __device__ __forceinline__
#else
#define LGCR_FRINGE_INLINE inline
#endif

// Chroma along the magenta/green axis is (U+V)/2. Removing the same
// delta from both channels leaves luminance and U-V unchanged.
LGCR_FRINGE_INLINE float fringeDelta(float before, float after, float weight, bool guard, bool suppress) {
    float target = after;
    // Limit only the increase in tint magnitude, including an overshoot
    // across neutral. A sign test here makes a tiny rounding difference
    // around zero switch the entire BP guard on or off.
    if (guard && fabsf(after) > fabsf(before))
        target -= weight * copysignf(fabsf(after) - fabsf(before), after);
    if (suppress) target *= 1.f - weight;
    return after - target;
}

// All strides are in samples. Source chroma is still available in the
// input bank while the full-resolution planes hold the pre-BP estimate.
struct FringeView {
    int width, height;
    const float *y, *u, *v, *cb, *cr;
    int py, pu, pv, pcb, pcr;
    float sx, sy;
};

// Inspect one candidate across the horizontal or vertical axis.
template <class Emit>
LGCR_FRINGE_INLINE void inspectFringe(const FringeView &f, int x, int row, bool vertical, Emit emit) {
    const auto *y = f.y + row * f.py + x;
    const auto *u = f.u + row * f.pu + x;
    const auto *v = f.v + row * f.pv + x;
    const int ys = vertical ? f.py : 1, us = vertical ? f.pu : 1, vs = vertical ? f.pv : 1;
    constexpr int radius = fringeRadius;
    const float peak = y[0];
    if (peak <= fringeHighlight) return;
    const float contrast = peak - std::max(y[-radius * ys], y[radius * ys]);
    if (contrast <= fringeContrast || peak < std::max(y[-ys], y[ys])) return;
    const float sat = std::max(fabsf(*u), fabsf(*v));
    if (sat >= .075f) return;

    auto axis = [&](int i) { return .5f * (u[i * us] + v[i * vs]); };
    const float outer = std::max(fabsf(axis(-radius)), fabsf(axis(radius)));
    if (outer >= .045f) return;
    auto shoulder = [&](int dir) {
        const float a = axis(dir), b = axis(2 * dir), c = axis(3 * dir);
        return fabsf(a + b) >= fabsf(b + c) ? a + b : b + c;
    };
    const float a = shoulder(-1), b = shoulder(1);
    if (a * b >= 0) return;
    const float weak = std::min(fabsf(a), fabsf(b));
    const float strong = std::max(fabsf(a), fabsf(b));
    auto ramp = [](float x) { return std::min(1.f, std::max(0.f, x)); };
    // Intentional two-tone outlines often carry a central tint or
    // extend beyond the ridge. Require a neutral center and weak tails.
    const float neutral = ramp(2.f - 10.f * fabsf(axis(0)) / (weak + strong));
    const float evidence = neutral * ramp((weak - .015f) * 50) * ramp((.16f - strong) * 20)
        * ramp((.075f - sat) * 40) * ramp((contrast - fringeContrast) * 8)
        * ramp((peak - fringeHighlight) * 10) * ramp((.045f - outer) * 60);
    // A wider transition reduces changes across the two 4:2:0 phases.
    const float confidence = ramp((evidence - .125f) / .875f);
    if (confidence <= 0) return;
    // A short two-tone stroke can end before the tangent probes. If
    // its two flanks share the same underlying color (U-V),
    // the stroke may be intentional even on a saturated background.
    auto base = [&](int i) { return .5f * (u[i * us] - v[i * vs]); };
    const float left = base(-radius), right = base(radius), center = base(0);
    // A monotone U-V transition is consistent with two painted regions.
    // Require a second, independent ridge in U-V before removing U+V.
    const float depth = std::max(std::min(left, right) - center, center - std::max(left, right));
    const float support = ramp((fabsf(left - right) - .012f) * 32.f) * ramp(depth * 32.f);
    if (support <= 0.f) return;
    // Protect a coherent stroke before either BP rollback or desaturation.
    const int mx = std::min(x, f.width - 1 - x), my = std::min(row, f.height - 1 - row);
    const float coherence = fringeCoherence(y, u, v, ys, us, vs, vertical ? 1 : f.py,
                                             vertical ? 1 : f.pu, vertical ? 1 : f.pv,
                                             vertical ? my : mx, vertical ? mx : my);
    if (coherence >= 1.f) return;
    const float field = fringeField(f, x, row, vertical, a);
    if (field <= 0.f) return;
    auto high = [&](int px, int py) { return .5f * (f.u[py * f.pu + px] + f.v[py * f.pv + px]); };
    auto low = [&](int px, int py) { return .5f * (f.cb[py * f.pcb + px] + f.cr[py * f.pcr + px]); };
    for (int i = 1 - radius; i < radius; ++i) {
        const float level = ramp((y[i * ys] - .45f) * 5);
        const float hue = axis(i);
        const float opposed = ramp(-hue * axis(-i) / (hue * hue + 1e-6f));
        const float taper = i == 1 - radius || i == radius - 1 ? .55f : 1.f;
        const float weight = confidence * level * taper * (.6f + .4f * opposed);
        if (weight <= 0) continue;
        const int px = vertical ? x : x + i, py = vertical ? row + i : row;
        const float proposed = field * weight * (1.f - coherence) * support;
        const float scale = fringeResidualScale(px, py, f.width, f.height, f.sx, f.sy, proposed * hue, high, low);
        if (scale > 0) emit(px, py, proposed * scale);
    }
}

#undef LGCR_FRINGE_INLINE
} // namespace lgcr
