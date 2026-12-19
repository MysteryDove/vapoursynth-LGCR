#pragma once
#include <array>
namespace lgcr::estimator {
// Fit the high-frequency part of each patch. Orthogonal projection removes
// DC, slopes and quadratic shading, which can differ considerably between Y and UV.
using Patch = std::array<float, 25>;
#ifdef __CUDACC__
__host__ __device__
#endif
inline float detrend(Patch &p) {
    // Orthogonal basis on [-2,2]^2. The squared norms are 25, 50,
    // 50, 70, 70 and 100 for 1, x, y, x^2-2, y^2-2 and xy.
    double dc = 0, dx = 0, dy = 0, xx = 0, yy = 0, xy = 0;
    for (int i = 0; i < 25; ++i) {
        const int x = i % 5 - 2, y = i / 5 - 2;
        dc += p[i];
        dx += p[i] * x;
        dy += p[i] * y;
        xx += p[i] * (x * x - 2);
        yy += p[i] * (y * y - 2);
        xy += p[i] * x * y;
    }
    float energy = 0;
    for (int i = 0; i < 25; ++i) {
        const int x = i % 5 - 2, y = i / 5 - 2;
        p[i] -= float(dc / 25 + (dx * x + dy * y) / 50 + (xx * (x * x - 2) + yy * (y * y - 2)) / 70 +
                      xy * x * y / 100);
        energy += p[i] * p[i];
    }
    return energy;
}

constexpr int levels = 7;
constexpr int radius = 15;
constexpr int filterWidth = 2 * radius + 1;
struct BlurFilter {
    float w[filterWidth]{};
    int first = filterWidth, last = 0;
};

void makeFilters(BlurFilter *dst, double sx, double sy);
} // namespace lgcr::estimator
