#pragma once

#include <algorithm>
#include <cmath>

namespace lgcr {

#ifdef __CUDACC__
#define LGCR_RESIDUAL_INLINE __host__ __device__ __forceinline__
#else
#define LGCR_RESIDUAL_INLINE inline
#endif

// A 2-pixel area aperture covers two pixels at centered siting or three
// at integer siting. In the latter case a pixel can feed two LR cells.
struct FringeAperture {
    int first, last, offset, taps;

    LGCR_RESIDUAL_INLINE FringeAperture(int p, int size, float shift)
        : first(p / 2), last(first), offset(shift < 0.f ? -1 : 0), taps(shift == 0.f ? 2 : 3) {
        if (shift < 0.f && (p & 1) && last + 1 < size / 2) ++last;
        if (shift > 0.f && !(p & 1) && first > 0) --first;
    }

    LGCR_RESIDUAL_INLINE float weight(int i) const {
        return taps == 2 || i == 1 ? .5f : .25f;
    }
};

// High and low read (U+V)/2 at absolute coordinates before BP. Test one
// proposed subtraction at a time, using area as a cheap local proxy for
// the unknown input filter. This does not bound the combined change from
// adjacent proposals. The resulting confidence also gates BP rollback.
template <class High, class Low>
LGCR_RESIDUAL_INLINE float fringeResidualScale(int x, int y, int width, int height, float sx, float sy,
                                              float delta, High high, Low low) {
    // Existing fringes may already be encoded in the source. Allow small
    // changes even when the reconstruction fits the input exactly.
    constexpr float budget = 2.f / 255.f;
    if (fabsf(delta) * .25f <= budget) return 1.f;

    const FringeAperture ax(x, width, sx), ay(y, height, sy);
    float scale = 1.f;
    for (int j = ay.first; j <= ay.last; ++j) {
        const int top = 2 * j + ay.offset;
        for (int i = ax.first; i <= ax.last; ++i) {
            const int left = 2 * i + ax.offset;
            const float change = delta * ax.weight(x - left) * ay.weight(y - top);
            if (fabsf(change) <= budget) continue;
            float prediction = 0.f;
            for (int r = 0; r < ay.taps; ++r) {
                const int yy = std::max(0, std::min(top + r, height - 1));
                float row = 0.f;
                for (int c = 0; c < ax.taps; ++c) {
                    const int xx = std::max(0, std::min(left + c, width - 1));
                    row += ax.weight(c) * high(xx, yy);
                }
                prediction += ay.weight(r) * row;
            }
            // Solve |error - scale * change| <= |error| + budget.
            const float error = prediction - low(i, j);
            const float room = budget + 2.f * std::max(0.f, change > 0.f ? error : -error);
            scale = std::min(scale, room / fabsf(change));
        }
    }
    return scale;
}

#undef LGCR_RESIDUAL_INLINE
} // namespace lgcr
