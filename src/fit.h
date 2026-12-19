#pragma once
#include <algorithm>
namespace lgcr {
struct Fit {
    double error;
    double variance;
    double au, av;
    double mean;
};

// Predict U and V from each sharp guide in a 5x5 patch with replicated edges.
// The sums are U, V, U^2, V^2, then Z, Z^2, ZU, ZV for each guide Z.
// With five guides, the last two are softened versions of guides 0 and 2.
// Fallback also needs the sums of Z0*Z3, Z1*Z3 and Z2*Z4.
// On success, write confidence followed by the U and V slopes and intercepts,
// all four weighted by confidence. On failure, leave the output unchanged.
template <int N, bool Fallback, class Moments>
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool fitPatch(const Moments &a, float *out) {
    const double mu = a[0] / 25, mv = a[1] / 25;
    const double vc = (a[2] + a[3]) / 25 - mu * mu - mv * mv;
    if (vc <= 1e-10) return false;
    auto fit = [&](int k) {
        const int i = 4 + 4 * k;
        const double z = a[i] / 25;
        const double vz = std::max(0.0, a[i + 1] / 25 - z * z);
        const double cu = a[i + 2] / 25 - mu * z;
        const double cv = a[i + 3] / 25 - mv * z;
        const double inv = 1.0 / (vz + 1e-6);
        const double e = std::max(0.0, vc - (cu * cu + cv * cv) * inv);
        return Fit{e / (vc + 1e-9), vz, cu * inv, cv * inv, z};
    };
    int index = 0;
    Fit best = fit(0);
    for (int k = 1; k < 3; ++k) {
        const Fit next = fit(k);
        // At integer siting, area and triangle can sample identical luma.
        // Keep area on numerical ties so roundoff in the rolling sums
        // cannot trigger the much tighter triangle tolerance below.
        const double tie = Fallback && k == 1 ? 1e-12 : 0.;
        if (next.error + tie < best.error) {
            best = next;
            index = k;
        }
    }
    if (best.error >= 0.04) return false;
    // Select by value. With MSVC headers, nvcc can lower std::clamp's
    // reference result to a stack lookup for each of the three gates.
    auto unit = [](double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); };
    double g = (1 - best.error / 0.04) * std::min(1.0, vc / 0.001) * std::min(1.0, best.variance / 0.0008);
    if constexpr (N == 5) {
        const double alternative = std::min(fit(3).error, fit(4).error);
        g *= unit((alternative - best.error - 0.002) / 0.012);
    }
    if constexpr (Fallback) {
        if (g <= 0) return false;
        // Check for partial blur even when the sharp guide fits best.
        // A positive blur estimate means the soft guide explains some
        // of the residual in the direction of the fitted UV slopes.
        const int i = index == 2 ? 20 : 16;
        const double ms = a[i] / 25;
        const double hs = a[24 + index] / 25 - best.mean * ms;
        const double orth = std::max(0., a[i + 1] / 25 - ms * ms - hs * hs / (best.variance + 1e-6));
        const double norm = best.au * best.au + best.av * best.av;
        const double dot =
            (a[i + 2] / 25 - mu * ms) * best.au + (a[i + 3] / 25 - mv * ms) * best.av - hs * norm;
        const double blur = dot / (orth * norm + 1e-8);
        g *= unit((0.23 - blur) / 0.16);
        // Guide 1 uses a triangle filter that can also match soft chroma,
        // so require a closer fit before trusting it.
        const double tol = index == 1 ? 0.002 : 0.035;
        g *= unit((tol - best.error) / (0.8 * tol));
    }
    if (g <= 0) return false;
    out[0] = float(g);
    out[1] = float(g * best.au);
    out[2] = float(g * best.av);
    out[3] = float(g * (mu - best.mean * best.au));
    out[4] = float(g * (mv - best.mean * best.av));
    return true;
}
} // namespace lgcr
