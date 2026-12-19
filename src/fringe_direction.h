#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace lgcr {

// A painted outline can have the same cross section as a fringe. Protect
// it when both the ridge and its ordered pair of tints persist along a
// common tangent. The caller has already checked the four-pixel border.
// Strides s and t run across and along the candidate ridge, respectively.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
float fringeCoherence(const float *y, const float *u, const float *v,
                      std::ptrdiff_t ys, std::ptrdiff_t us, std::ptrdiff_t vs,
                      std::ptrdiff_t yt, std::ptrdiff_t ut, std::ptrdiff_t vt, int normalMargin, int tangentMargin) {
    auto tint = [&](int across, int along) {
        return .5f * (u[across * us + along * ut] + v[across * vs + along * vt]);
    };
    const float left = tint(-2, 0), right = tint(2, 0);
    const float scale = std::max(.01f, std::max(fabsf(left), fabsf(right)));
    // A short highlight can match the nearby cross section. Check that
    // both colors continue farther along the stroke, allowing curvature.
    const int reach = std::min(std::min(tangentMargin, normalMargin - 2), 8);

    float confidence = 1.f;
    for (int sign = -1; sign <= 1; sign += 2) {
        float best = 0.f;
        for (int i = 0; i < 4 * reach - 1; ++i) {
            // Walk the square perimeter. The detector can also fire on
            // the less favorable axis of an oblique stroke.
            const int distance = (i + 1) / 2;
            const int shift = ((i & 1) ? -1 : 1) * std::min(reach, distance);
            const int along = sign * std::min(reach, 2 * reach - distance);
            const auto step = shift * ys + along * yt;
            const float error = fabsf(y[step] - y[0]);
            if (error >= .20f) continue;
            if (y[(along / 2) * yt + (shift / 2) * ys] < .55f) continue;
            const float tintError = std::max(fabsf(tint(shift - 2, along) - left),
                                             fabsf(tint(shift + 2, along) - right));
            best = std::max(best, std::min((.20f - error) * 20.f, (1.f - tintError / scale) * 4.f));
            if (best >= 1.f) break;
        }
        confidence = std::min(confidence, best);
        if (confidence <= 0.f) break;
    }
    return confidence;
}

} // namespace lgcr
