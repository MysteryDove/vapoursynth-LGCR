#pragma once

#include "lgcr.h"
#include "gpu_tables.h"

namespace lgcr {

// The CPU computes siting, edge extension and normalized transposes once.
// Both GPU backends consume the same coefficients and row order.
struct GpuSamplingPlan {
    std::vector<ReduceRow> down;
    std::vector<ExpandRow> up;
    std::array<WeightTable, 12> tables;
    estimator::BlurFilter bank[42];
    size_t count = 0;

    bool prepare(const LGCRData &d, int w, int h) {
        down.resize(5 * (w + h));
        up.resize(2 * (w + h));
        auto axis = [&](int n, int off, double shift) {
            WeightTable t[5];
            t[0] = areaWeights(2 * n, n, shift);
            t[1] = buildWeights(2 * n, n, Kernel::Bilinear, 0, 0, 1, shift);
            t[2] = buildWeights(2 * n, n, Kernel::Bicubic, 0, .6, 2, shift);
            t[3] = softened(t[0]);
            t[4] = softened(t[2]);
            for (int k = 0; k < 5; ++k) {
                if (t[k].sup > 18) return false;
                for (int i = 0; i < n; ++i) {
                    auto &r = down[k * (w + h) + off + i];
                    r.start = t[k].start[i];
                    r.taps = t[k].sup;
                    std::copy_n(t[k].w.data() + i * r.taps, r.taps, r.weight);
                }
            }
            auto a = cachedChromaAxis(&d, 2 * n, 2 * n, 2, shift);
            if (a->sup != 6) return false;
            for (int i = 0; i < 2 * n; ++i) {
                auto &r = up[2 * off + i];
                r.start = a->start[i];
                r.sum = a->weightSum[i];
                r.i = a->chromaBilin.i0[i];
                r.fraction = a->chromaBilin.f[i];
                for (int k = 0; k < 6; ++k) {
                    if (a->am[i * 6 + k]) r.active |= 1 << k;
                    r.weight[k] = a->w[i * 6 + k];
                }
            }
            return true;
        };
        if (!axis(w, 0, d.shiftX) || !axis(h, w, d.shiftY)) return false;
        count = 0;
        for (int k = 0; k < 3; ++k) {
            auto *t = tables.data() + 4 * k;
            auto kernel = k == 0 ? BPKernel::Area : k == 1 ? BPKernel::Lanczos : BPKernel::Triangle;
            t[0] = bpWeights(2 * w, d.shiftX, kernel);
            t[1] = bpWeights(2 * h, d.shiftY, kernel);
            t[2] = bpTranspose(t[0]);
            t[3] = bpTranspose(t[1]);
            for (int i = 0; i < 4; ++i)
                count += t[i].w.size();
        }
        estimator::makeFilters(bank, d.shiftX, d.shiftY);
        return true;
    }
};

} // namespace lgcr
