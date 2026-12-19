#pragma once

#include "lgcr.h"
#include "fringe_common.h"

namespace lgcr {

// Detection emits samples in row order. Resume at the next untouched
// sample when BP finishes the following pair of rows.
inline size_t applyFringe(const FringeMask &mask, Plane &u, Plane &v, bool guard, bool suppress,
                          int firstRow = 0, size_t next = 0) {
    for (; next < mask.size() && mask[next].y < firstRow + u.h; ++next) {
        const auto &sample = mask[next];
        const int row = sample.y - firstRow;
        float &a = u.row(row)[sample.x], &b = v.row(row)[sample.x];
        const float after = .5f * (a + b);
        const float delta = fringeDelta(sample.before, after, sample.weight, guard, suppress);
        a -= delta;
        b -= delta;
    }
    return next;
}

// A narrow highlight can carry a magenta lobe on one side and a green
// lobe on the other. Attenuate only that axis, preserving U-V and Y.
inline void detectFringe(const Plane &y, const Plane &u, const Plane &v,
                         const Plane &cb, const Plane &cr, float sx, float sy, FringeMask &mask) {
    constexpr int radius = fringeRadius;
    constexpr int rows = 2 * radius + 1;
    if (y.w < rows || y.h < rows ||
        y.w != u.w || y.h != u.h || y.w != v.w || y.h != v.h)
        return;

    const FringeView view{y.w, y.h, y.row(0), u.row(0), v.row(0), cb.row(0), cr.row(0),
                          y.stride, u.stride, v.stride, cb.stride, cr.stride, sx, sy};
    // Emit a row only after the last orientation that can affect it.
    // Combine overlapping detections by maximum to avoid repeated desaturation.
    Plane weights(y.w, rows);
    weights.fill(0.f);
    bool dirty[rows]{};
    auto flush = [&](int r) {
        const int slot = r % rows;
        if (!dirty[slot]) return;
        float *w = weights.row(slot);
        const float *a = u.row(r), *b = v.row(r);
        for (int x = 0; x < y.w; ++x) {
            if (w[x] <= 0) continue;
            mask.push_back({x, r, .5f * (a[x] + b[x]), w[x]});
            w[x] = 0;
        }
        dirty[slot] = false;
    };
    for (int r = radius; r < y.h - radius; ++r) {
        auto inspect = [&](int x) {
            auto record = [&](int sx, int sy, float weight) {
                float &dst = weights.row(sy % rows)[sx];
                dst = std::max(dst, weight);
                dirty[sy % rows] = true;
            };
            inspectFringe(view, x, r, false, record);
            inspectFringe(view, x, r, true, record);
        };
        int x = radius;
#if LGCR_SIMD
        const float *luma = y.row(r);
        // The sparse pass only needs local peaks with two darker flanks.
        // Skip an entire vector when neither orientation can qualify.
        const auto step = std::ptrdiff_t(radius) * y.stride;
        for (; x + kLanes <= y.w - radius; x += kLanes) {
            const auto center = hn::LoadU(df, luma + x);
            const auto bright = hn::Gt(center, hn::Set(df, fringeHighlight));
            if (hn::AllFalse(df, bright)) continue;
            auto contrast = [&](std::ptrdiff_t d) {
                const auto a = hn::LoadU(df, luma + x - d), b = hn::LoadU(df, luma + x + d);
                return hn::Sub(center, hn::Max(a, b));
            };
            const auto delta = hn::Max(contrast(radius), contrast(step));
            const auto active = hn::And(bright, hn::Gt(delta, hn::Set(df, fringeContrast)));
            if (hn::AllFalse(df, active)) continue;
            uint8_t bits[8]{};
            hn::StoreMaskBits(df, active, bits);
            for (int i = 0; i < kLanes; ++i)
                if (bits[0] & (1u << i)) inspect(x + i);
        }
#endif
        for (; x < y.w - radius; ++x) inspect(x);
        flush(r - radius);
    }
    for (int r = y.h - 2 * radius; r < y.h; ++r) flush(r);
}

} // namespace lgcr
