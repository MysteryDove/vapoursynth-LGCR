#pragma once
#include <algorithm>
#include <type_traits>

namespace lgcr {
// Shared by the scalar, Highway and CUDA projection paths.
template <bool Local, bool Bleed>
#ifdef __CUDACC__
__device__ __forceinline__
#elif defined(__GNUC__)
__attribute__((always_inline)) inline
#else
inline
#endif
float residualGain(float lanczos, float prior, float du, float dv, float uc, float ul, float ur, float ut,
                   float ub, float vc, float vl, float vr, float vt, float vb) {
    const auto sq = [](float z) { return z * z; };
    const float edge = sq(ur - ul) + sq(vr - vl) + sq(ub - ut) + sq(vb - vt);
    const float error = sq(du) + sq(dv);
    float gain;
    if constexpr (!Local)
        gain = edge / (edge + 32.f * error + 0.000064f) * (0.0016f / (0.0016f + error + 16.f * prior));
    if constexpr (Local || Bleed) {
        // Negative Laplacian in the UV plane. A large curvature
        // with weak through-gradient suggests an isolated impulse.
        const float cu = (uc - ul) + (uc - ur) + (uc - ut) + (uc - ub);
        const float cv = (vc - vl) + (vc - vr) + (vc - vt) + (vc - vb);
        const float bend = sq(cu) + sq(cv);
        if constexpr (Local) {
            const float reliable = edge + .000064f;
            const float impulse = std::min(1.f, 3.f * reliable / (reliable + .5f * bend));
            gain =
                edge / (edge + 8.f * error + .000064f) * (.0049f / (.0049f + error + 12.f * prior)) * impulse;
        }
        if constexpr (Bleed) {
            // Limit diffusion across a color boundary. Negative
            // lobes can require a correction in the other direction.
            const float dot = du * cu + dv * cv;
            const float opposite = std::min(0.f, dot) * std::max(0.f, 1 - 2 * lanczos);
            const float leakage = sq(du * cv - dv * cu);
            gain *= 1.f - std::min(1.f, (.35f * sq(opposite) + .18f * leakage) / (error * bend + 1e-10f));
        }
    }
    return gain;
}
} // namespace lgcr
