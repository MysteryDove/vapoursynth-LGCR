#pragma once

#include <algorithm>
#include <cmath>

namespace lgcr {

#ifdef __CUDACC__
#define LGCR_FIELD_INLINE __host__ __device__ __forceinline__
#else
#define LGCR_FIELD_INLINE inline
#endif

// Four-point derivative [-1, 8, 0, -8, 1] / 12 in convolution order,
// combined with the 2:1 area aperture. Centered samples use [1,1]/2,
// integer-aligned samples [1,2,1]/4. The perpendicular axis only averages.
LGCR_FIELD_INLINE float fringeGradient(const float *p, int s, int t, bool centered, bool crossCentered) {
    auto derivative = [&](const float *r) {
        if (centered)
            return (8.f * (r[s] - r[0]) + 7.f * (r[2*s] - r[-s]) - (r[3*s] - r[-2*s])) / 24.f;
        return (15.f * (r[s] - r[-s]) + 6.f * (r[2*s] - r[-2*s]) - (r[3*s] - r[-3*s])) / 48.f;
    };
    if (crossCentered) return .5f * (derivative(p) + derivative(p + t));
    return .25f * (2.f * derivative(p) + derivative(p - t) + derivative(p + t));
}

// Estimate a locally constant chromatic displacement only at surviving
// ridge candidates. Fit q = bias + dx * Yx + dy * Yy on the original
// chroma grid. This can veto an edit but cannot create a new detection.
template <class View>
LGCR_FIELD_INLINE float fringeField(const View &f, int x, int y, bool vertical, float shoulder) {
    constexpr int radius = 3, side = 2 * radius + 1;
    const int cx = x / 2, cy = y / 2;
    // Leave two extra chroma cells for the derivative and aperture.
    if (cx < radius + 2 || cy < radius + 2 ||
        cx + radius + 2 >= f.width / 2 || cy + radius + 2 >= f.height / 2) return 1.f;

    auto ramp = [](float v) { return std::min(1.f, std::max(0.f, v)); };
    // Sample outside the fit. A compact stroke on a uniform background
    // provides no independent edges to corroborate a displacement.
    float sum = 0, energy = 0;
    // Return the index by value so unrolling the perimeter walk does
    // not materialize std::clamp references in CUDA local memory.
    auto bound = [](int i, int size) { return i < 0 ? 0 : (i >= size ? size - 1 : i); };
    auto sample = [&](int dx, int dy) {
        const int i = bound(x + dx, f.width);
        const int j = bound(y + dy, f.height);
        const float v = f.y[j * f.py + i];
        sum += v;
        energy += v * v;
    };
    for (int i = -16; i < 16; i += 8) {
        sample(i, -16);
        sample(16, i);
        sample(-i, 16);
        sample(-16, -i);
    }
    const float context = ramp((energy - sum * sum / 16.f - .004f) * 20.f);

    const bool midX = f.sx == 0.f, midY = f.sy == 0.f;
    auto tint = [&](int i, int j) { return .5f * (f.cb[j * f.pcb + i] + f.cr[j * f.pcr + i]); };
    float xx = 0, xy = 0, yy = 0, ax = 0, ay = 0;
    struct Moments { float sum, qq, xq, yq; };
    Moments area{}, sharp{}, triangle{};
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int j = cy - radius; j <= cy + radius; ++j) {
#ifdef __CUDACC__
#pragma unroll 1
#endif
        for (int i = cx - radius; i <= cx + radius; ++i) {
            const float *p = f.y + (2 * j + (f.sy > 0)) * f.py + 2 * i + (f.sx > 0);
            const float gx = fringeGradient(p, 1, f.py, midX, midY);
            const float gy = fringeGradient(p, f.py, 1, midY, midX);
            ax += gx;
            ay += gy;
            xx += gx * gx;
            xy += gx * gy;
            yy += gy * gy;
            auto add = [&](Moments &m, float q) {
                m.sum += q;
                m.qq += q * q;
                m.xq += gx * q;
                m.yq += gy * q;
            };
            const float q = tint(i, j);
            add(area, q);
            // Match the area aperture to first order for two other input
            // filters. On the 2:1 grid a second difference with weight w
            // adds 8w to the variance in luma pixels. Area adds 1/4 or 1/2
            // to a sharp sample. Triangle exceeds area by 1/2 only on
            // centered axes. All three fits share one gradient tensor.
            const float h = tint(i - 1, j) + tint(i + 1, j) - 2.f * q;
            const float v = tint(i, j - 1) + tint(i, j + 1) - 2.f * q;
            add(sharp, q + ((midX ? h : 2.f*h) + (midY ? v : 2.f*v)) / 32.f);
            add(triangle, q - ((midX ? h : 0.f) + (midY ? v : 0.f)) / 16.f);
        }
    }
    // Eliminate the bias and regularize poorly constrained directions.
    // Keep the common determinant in the denominator of the fit score.
    constexpr float n = 1.f / (side * side);
    xx += 1e-5f - n * ax * ax;
    yy += 1e-5f - n * ay * ay;
    xy -= n * ax * ay;
    const float det = xx * yy - xy * xy;
    auto score = [&](Moments m) {
        m.xq -= n * m.sum * ax;
        m.yq -= n * m.sum * ay;
        m.qq -= n * m.sum * m.sum;
        if ((vertical ? m.yq : m.xq) * shoulder <= 0.f) return 0.f;
        const float dx = yy * m.xq - xy * m.yq;
        const float dy = xx * m.yq - xy * m.xq;
        return (dx * m.xq + dy * m.yq) / std::max(1e-12f, det * m.qq);
    };
    const float fit = std::max(std::max(score(area), score(sharp)), score(triangle));
    // On a flat surround require a near-complete explanation of the
    // color pair (4–6% relative RMS error). Texture can contain unrelated
    // colors, so there we only require 10–25% explained variance.
    const float isolated = ramp((fit - .9964f) / .002f);
    const float textured = ramp((fit - .10f) / .15f);
    return isolated + context * (textured - isolated);
}

#undef LGCR_FIELD_INLINE
} // namespace lgcr
