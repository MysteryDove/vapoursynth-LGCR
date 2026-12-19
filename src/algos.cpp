#include "lgcr.h"
#include "tensor_simd.h"
#include "window.h"
#include "bp_gain.h"
#include "fringe.h"

#include <array>
#include <cassert>
#include <deque>
#include <type_traits>

namespace lgcr {

// LGF-backed selector / sharpen / temporal support / detail transfer

namespace {

template <class Backend>
void minMax5(const Plane &src, Plane &minimum, Plane &maximum) {
    Plane horizontalMin(src.w, src.h), horizontalMax(src.w, src.h);
    for (int y = 0; y < src.h; ++y) {
        const float *source = src.row(y);
        float *rowMin = horizontalMin.row(y);
        float *rowMax = horizontalMax.row(y);
        int x = 0;
        for (; x < std::min(2, src.w); ++x) {
            float lo = source[std::max(0, x - 2)];
            float hi = lo;
            for (int dx = -1; dx <= 2; ++dx) {
                const float value = source[std::clamp(x + dx, 0, src.w - 1)];
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            rowMin[x] = lo;
            rowMax[x] = hi;
        }
        for (; x + Backend::lanes <= src.w - 2; x += Backend::lanes) {
            auto lo = Backend::load(source + x - 2);
            auto hi = lo;
            for (int dx = -1; dx <= 2; ++dx) {
                const auto value = Backend::load(source + x + dx);
                lo = Backend::min(lo, value);
                hi = Backend::max(hi, value);
            }
            Backend::store(rowMin + x, lo);
            Backend::store(rowMax + x, hi);
        }
        for (; x < src.w; ++x) {
            float lo = source[std::max(0, x - 2)];
            float hi = lo;
            for (int dx = -1; dx <= 2; ++dx) {
                const float value = source[std::clamp(x + dx, 0, src.w - 1)];
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            rowMin[x] = lo;
            rowMax[x] = hi;
        }
    }

    for (int y = 0; y < src.h; ++y) {
        float *rowMin = minimum.row(y);
        float *rowMax = maximum.row(y);
        int x = 0;
        for (; x + Backend::lanes <= src.w; x += Backend::lanes) {
            auto lo = Backend::load(horizontalMin.row(std::max(0, y - 2)) + x);
            auto hi = Backend::load(horizontalMax.row(std::max(0, y - 2)) + x);
            for (int dy = -1; dy <= 2; ++dy) {
                const int sourceY = std::clamp(y + dy, 0, src.h - 1);
                lo = Backend::min(lo, Backend::load(horizontalMin.row(sourceY) + x));
                hi = Backend::max(hi, Backend::load(horizontalMax.row(sourceY) + x));
            }
            Backend::store(rowMin + x, lo);
            Backend::store(rowMax + x, hi);
        }
        for (; x < src.w; ++x) {
            float lo = horizontalMin.at(x, y - 2);
            float hi = horizontalMax.at(x, y - 2);
            for (int dy = -1; dy <= 2; ++dy) {
                lo = std::min(lo, horizontalMin.at(x, y + dy));
                hi = std::max(hi, horizontalMax.at(x, y + dy));
            }
            rowMin[x] = lo;
            rowMax[x] = hi;
        }
    }
}

#if LGCR_SIMD
template <class Backend>
void minMax5Pair(const Plane &u, const Plane &v,
                 Plane &minimumU, Plane &maximumU,
                 Plane &minimumV, Plane &maximumV) {
    const int width = u.w, height = u.h;
    constexpr int ringRows = 5;
    std::array<std::vector<float>, 4> ring;
    for (auto &buffer : ring)
        buffer.resize(size_t(ringRows) * width);
    std::array<int, ringRows> rowIds{{-1, -1, -1, -1, -1}};

    auto horizontalRow = [&](int sourceY) {
        const int slot = sourceY % ringRows;
        if (rowIds[slot] == sourceY)
            return slot;
        const float *sourceU = u.row(sourceY), *sourceV = v.row(sourceY);
        float *loU = ring[0].data() + size_t(slot) * width;
        float *hiU = ring[1].data() + size_t(slot) * width;
        float *loV = ring[2].data() + size_t(slot) * width;
        float *hiV = ring[3].data() + size_t(slot) * width;
        int x = 0;
        for (; x < std::min(2, width); ++x) {
            float ulo = sourceU[std::max(0, x - 2)], uhi = ulo;
            float vlo = sourceV[std::max(0, x - 2)], vhi = vlo;
            for (int dx = -1; dx <= 2; ++dx) {
                const int sx = std::clamp(x + dx, 0, width - 1);
                ulo = std::min(ulo, sourceU[sx]); uhi = std::max(uhi, sourceU[sx]);
                vlo = std::min(vlo, sourceV[sx]); vhi = std::max(vhi, sourceV[sx]);
            }
            loU[x] = ulo; hiU[x] = uhi; loV[x] = vlo; hiV[x] = vhi;
        }
        for (; x + Backend::lanes <= width - 2; x += Backend::lanes) {
            auto ulo = Backend::load(sourceU + x - 2), uhi = ulo;
            auto vlo = Backend::load(sourceV + x - 2), vhi = vlo;
            for (int dx = -1; dx <= 2; ++dx) {
                const auto uv = Backend::load(sourceU + x + dx);
                const auto vv = Backend::load(sourceV + x + dx);
                ulo = Backend::min(ulo, uv); uhi = Backend::max(uhi, uv);
                vlo = Backend::min(vlo, vv); vhi = Backend::max(vhi, vv);
            }
            Backend::store(loU + x, ulo); Backend::store(hiU + x, uhi);
            Backend::store(loV + x, vlo); Backend::store(hiV + x, vhi);
        }
        for (; x < width; ++x) {
            float ulo = sourceU[std::max(0, x - 2)], uhi = ulo;
            float vlo = sourceV[std::max(0, x - 2)], vhi = vlo;
            for (int dx = -1; dx <= 2; ++dx) {
                const int sx = std::clamp(x + dx, 0, width - 1);
                ulo = std::min(ulo, sourceU[sx]); uhi = std::max(uhi, sourceU[sx]);
                vlo = std::min(vlo, sourceV[sx]); vhi = std::max(vhi, sourceV[sx]);
            }
            loU[x] = ulo; hiU[x] = uhi; loV[x] = vlo; hiV[x] = vhi;
        }
        rowIds[slot] = sourceY;
        return slot;
    };

    for (int y = 0; y < height; ++y) {
        std::array<int, 5> slots;
        for (int dy = -2; dy <= 2; ++dy)
            slots[dy + 2] = horizontalRow(std::clamp(y + dy, 0, height - 1));
        float *outLoU = minimumU.row(y), *outHiU = maximumU.row(y);
        float *outLoV = minimumV.row(y), *outHiV = maximumV.row(y);
        int x = 0;
        for (; x + Backend::lanes <= width; x += Backend::lanes) {
            auto ulo = Backend::load(ring[0].data() + size_t(slots[0]) * width + x);
            auto uhi = Backend::load(ring[1].data() + size_t(slots[0]) * width + x);
            auto vlo = Backend::load(ring[2].data() + size_t(slots[0]) * width + x);
            auto vhi = Backend::load(ring[3].data() + size_t(slots[0]) * width + x);
            for (int row = 1; row < 5; ++row) {
                ulo = Backend::min(ulo, Backend::load(
                    ring[0].data() + size_t(slots[row]) * width + x));
                uhi = Backend::max(uhi, Backend::load(
                    ring[1].data() + size_t(slots[row]) * width + x));
                vlo = Backend::min(vlo, Backend::load(
                    ring[2].data() + size_t(slots[row]) * width + x));
                vhi = Backend::max(vhi, Backend::load(
                    ring[3].data() + size_t(slots[row]) * width + x));
            }
            Backend::store(outLoU + x, ulo); Backend::store(outHiU + x, uhi);
            Backend::store(outLoV + x, vlo); Backend::store(outHiV + x, vhi);
        }
        for (; x < width; ++x) {
            float ulo = ring[0][size_t(slots[0]) * width + x];
            float uhi = ring[1][size_t(slots[0]) * width + x];
            float vlo = ring[2][size_t(slots[0]) * width + x];
            float vhi = ring[3][size_t(slots[0]) * width + x];
            for (int row = 1; row < 5; ++row) {
                ulo = std::min(ulo, ring[0][size_t(slots[row]) * width + x]);
                uhi = std::max(uhi, ring[1][size_t(slots[row]) * width + x]);
                vlo = std::min(vlo, ring[2][size_t(slots[row]) * width + x]);
                vhi = std::max(vhi, ring[3][size_t(slots[row]) * width + x]);
            }
            outLoU[x] = ulo; outHiU[x] = uhi; outLoV[x] = vlo; outHiV[x] = vhi;
        }
    }
}
#endif

void slidingMinMax(const Plane &src, int radius, Plane &minimum, Plane &maximum) {
    if (radius == 2) {
        minMax5<NativeBackend>(src, minimum, maximum);
        return;
    }

    Plane horizontalMin(src.w, src.h), horizontalMax(src.w, src.h);
    for (int y = 0; y < src.h; ++y) {
        std::deque<int> minQueue, maxQueue;
        int next = 0;
        const float *row = src.row(y);
        for (int x = 0; x < src.w; ++x) {
            const int wantedRight = std::min(src.w - 1, x + radius);
            while (next <= wantedRight) {
                while (!minQueue.empty() && row[minQueue.back()] >= row[next])
                    minQueue.pop_back();
                while (!maxQueue.empty() && row[maxQueue.back()] <= row[next])
                    maxQueue.pop_back();
                minQueue.push_back(next);
                maxQueue.push_back(next);
                ++next;
            }
            const int wantedLeft = x - radius;
            while (!minQueue.empty() && minQueue.front() < wantedLeft)
                minQueue.pop_front();
            while (!maxQueue.empty() && maxQueue.front() < wantedLeft)
                maxQueue.pop_front();
            horizontalMin.row(y)[x] = row[minQueue.front()];
            horizontalMax.row(y)[x] = row[maxQueue.front()];
        }
    }

    for (int x = 0; x < src.w; ++x) {
        std::deque<int> minQueue, maxQueue;
        int next = 0;
        for (int y = 0; y < src.h; ++y) {
            const int wantedBottom = std::min(src.h - 1, y + radius);
            while (next <= wantedBottom) {
                while (!minQueue.empty() &&
                       horizontalMin.row(minQueue.back())[x] >= horizontalMin.row(next)[x])
                    minQueue.pop_back();
                while (!maxQueue.empty() &&
                       horizontalMax.row(maxQueue.back())[x] <= horizontalMax.row(next)[x])
                    maxQueue.pop_back();
                minQueue.push_back(next);
                maxQueue.push_back(next);
                ++next;
            }
            const int wantedTop = y - radius;
            while (!minQueue.empty() && minQueue.front() < wantedTop)
                minQueue.pop_front();
            while (!maxQueue.empty() && maxQueue.front() < wantedTop)
                maxQueue.pop_front();
            minimum.row(y)[x] = horizontalMin.row(minQueue.front())[x];
            maximum.row(y)[x] = horizontalMax.row(maxQueue.front())[x];
        }
    }
}

Plane pointSampledLuma(const Plane &Y, int cw, int ch, double rw, double rh,
                       double shiftX, double shiftY) {
    Plane result(cw, ch);
    std::vector<float> xPosition(cw), yPosition(ch);
    for (int x = 0; x < cw; ++x)
        xPosition[x] = float((x + 0.5) * rw - 0.5 + shiftX);
    for (int y = 0; y < ch; ++y)
        yPosition[y] = float((y + 0.5) * rh - 0.5 + shiftY);
    const BilinAxis xAxis = buildBilinAxis(xPosition, Y.w);
    const BilinAxis yAxis = buildBilinAxis(yPosition, Y.h);
    for (int y = 0; y < ch; ++y)
        for (int x = 0; x < cw; ++x)
            result.row(y)[x] = bilinearFast(
                Y, xAxis.i0[x], xAxis.f[x], yAxis.i0[y], yAxis.f[y]);
    return result;
}

} // namespace

void buildLGF(const Plane &Y, int cw, int ch, double rw, double rh,
                     double shiftX, double shiftY, const Plane &C, int radius, double eps,
                     Plane &a, Plane &b, Plane &conf, bool cedge) {
    // Luma level per chroma sample = POINT SAMPLE at the sited position (not
    // the footprint average used by the sim path). The regression needs Y at
    // exactly the position C refers to; a misaligned aperture biases the
    // slope by a * offset * slope, which dominates on gradients.
    Plane ls = pointSampledLuma(Y, cw, ch, rw, rh, shiftX, shiftY);
    Plane cmin, cmax;
    if (cedge) {
        cmin = Plane(cw, ch);
        cmax = Plane(cw, ch);
        slidingMinMax(C, radius, cmin, cmax);
    }

    forEachWindowSum<4>(cw, ch, radius,
        [&](int x, int y, std::array<double, 4> &values) {
            const double ly = ls.row(y)[x];
            const double cc = C.row(y)[x];
            values = { ly, ly * ly, cc, ly * cc };
        },
        [&](int x, int y, int n, const std::array<double, 4> &sum) {
            const double meanY = sum[0] / n;
            const double meanC = sum[2] / n;
            const double cov = sum[3] / n - meanY * meanC;
            const double var = sum[1] / n - meanY * meanY;
            const double av = cov / (var + eps);
            a.row(y)[x] = static_cast<float>(av);
            b.row(y)[x] = static_cast<float>(meanC - av * meanY);
            float cf = static_cast<float>(var / (var + eps));
            if (cedge) {
                const float lgx = (ls.at(x + 1, y) - ls.at(x - 1, y)) * 0.5f;
                const float lgy = (ls.at(x, y + 1) - ls.at(x, y - 1)) * 0.5f;
                const float gl = std::hypot(lgx, lgy);
                const float range = cmax.row(y)[x] - cmin.row(y)[x];
                if (gl > 1e-9f && range > 1e-6f) {
                    const float cgx = (C.at(x + 1, y) - C.at(x - 1, y)) * 0.5f;
                    const float cgy = (C.at(x, y + 1) - C.at(x, y - 1)) * 0.5f;
                    const float gradN = std::fabs(cgx * lgx / gl + cgy * lgy / gl);
                    const float wc = range / (gradN + 1e-6f);
                    cf *= std::clamp((2.2f - wc) / 0.7f, 0.0f, 1.0f);
                }
            }
            conf.row(y)[x] = cf;
        });
}

void buildLGFPair(const Plane &Y, int cw, int ch, double rw, double rh,
                  double shiftX, double shiftY, const Plane &U, const Plane &V,
                  int radius, double eps,
                  Plane &aU, Plane &bU, Plane &confU,
                  Plane &aV, Plane &bV, Plane &confV, bool cedge,
                  const uint8_t *roiMask, int roiStride) {
    Plane ls = pointSampledLuma(Y, cw, ch, rw, rh, shiftX, shiftY);
    Plane minU, maxU, minV, maxV;
    if (cedge) {
        minU = Plane(cw, ch); maxU = Plane(cw, ch);
        minV = Plane(cw, ch); maxV = Plane(cw, ch);
        slidingMinMax(U, radius, minU, maxU);
        slidingMinMax(V, radius, minV, maxV);
    }

    auto consume = [&](int x, int y, int n, const std::array<double, 6> &sum) {
            const double meanY = sum[0] / n;
            const double var = sum[1] / n - meanY * meanY;
            const double meanU = sum[2] / n, meanV = sum[4] / n;
            const double slopeU = (sum[3] / n - meanY * meanU) / (var + eps);
            const double slopeV = (sum[5] / n - meanY * meanV) / (var + eps);
            aU.row(y)[x] = static_cast<float>(slopeU);
            bU.row(y)[x] = static_cast<float>(meanU - slopeU * meanY);
            aV.row(y)[x] = static_cast<float>(slopeV);
            bV.row(y)[x] = static_cast<float>(meanV - slopeV * meanY);
            float baseConfidence = static_cast<float>(var / (var + eps));
            float confidenceU = baseConfidence, confidenceV = baseConfidence;

            if (cedge) {
                const float lgx = (ls.at(x + 1, y) - ls.at(x - 1, y)) * 0.5f;
                const float lgy = (ls.at(x, y + 1) - ls.at(x, y - 1)) * 0.5f;
                const float gl = std::hypot(lgx, lgy);
                auto fade = [&](const Plane &C, const Plane &minimum,
                                const Plane &maximum) {
                    const float range = maximum.row(y)[x] - minimum.row(y)[x];
                    if (gl <= 1e-9f || range <= 1e-6f)
                        return 1.0f;
                    const float cgx = (C.at(x + 1, y) - C.at(x - 1, y)) * 0.5f;
                    const float cgy = (C.at(x, y + 1) - C.at(x, y - 1)) * 0.5f;
                    const float gradN = std::fabs(cgx * lgx / gl + cgy * lgy / gl);
                    const float width = range / (gradN + 1e-6f);
                    return std::clamp((2.2f - width) / 0.7f, 0.0f, 1.0f);
                };
                confidenceU *= fade(U, minU, maxU);
                confidenceV *= fade(V, minV, maxV);
            }
            confU.row(y)[x] = confidenceU;
            confV.row(y)[x] = confidenceV;
    };

    bool denseRoi = !roiMask;
    if (roiMask) {
        size_t active = 0;
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x)
                active += roiMask[size_t(y) * roiStride + x] != 0;
        denseRoi = active * 2 >= size_t(cw) * ch;
    }
    if (!roiMask || denseRoi) {
        forEachWindowSum<6>(cw, ch, radius,
            [&](int x, int y, std::array<double, 6> &values) {
                const double ly = ls.row(y)[x];
                const double u = U.row(y)[x], v = V.row(y)[x];
                values = { ly, ly * ly, u, ly * u, v, ly * v };
            }, consume);
        return;
    }

    // Keep the rolling accumulation order used by the dense/reference path.
    // Even a few ulps of reordering can cross an integer-output quantization
    // boundary. The expensive regression finalize and all stores remain ROI
    // only; the rolling moment state itself is O(width).
    forEachWindowSum<6>(cw, ch, radius,
        [&](int x, int y, std::array<double, 6> &values) {
            const double ly = ls.row(y)[x];
            const double u = U.row(y)[x], v = V.row(y)[x];
            values = { ly, ly * ly, u, ly * u, v, ly * v };
        },
        [&](int x, int y, int n, const std::array<double, 6> &sum) {
            if (roiMask[size_t(y) * roiStride + x] != 0)
                consume(x, y, n, sum);
        });
}

// algo=4: per-pixel mechanism selector.
//   out = plain + lam * (w2 * (guided - plain) + w3 * conf * (lgf - plain))
// w2/w3 come from the guided pass (hard-edge-ness x axis/diagonal split).
template <class Backend>
void blendSelectorImpl(Plane &outU, Plane &outV,
                          const Plane &gU, const Plane &gV,
                          const Plane &aU, const Plane &bU, const Plane &aV, const Plane &bV,
                          const Plane &confU, const Plane &confV, const Plane &Y,
                          const ChromaAxis &ax, const ChromaAxis &ay,
                          const Plane &w2, const Plane &w3,
                          int cw, int ch, float lam) {
    [[maybe_unused]] constexpr int lanes = Backend::lanes;
    (void)cw;
    (void)ch;
    const BilinAxis &bcx = ax.chromaBilin;
    const BilinAxis &bcy = ay.chromaBilin;
    const BilinAxis &blx = ax.lumaBilin;
    const BilinAxis &bly = ay.lumaBilin;
    for (int oy = 0; oy < outU.h; ++oy) {
        float *ru = outU.row(oy);
        float *rv = outV.row(oy);
        const float *gur = gU.row(oy);
        const float *gvr = gV.row(oy);
        const float *w2r = w2.row(oy);
        const float *w3r = w3.row(oy);
        const int cyi = bcy.i0[oy], lyi = bly.i0[oy];
        const float cyf = bcy.f[oy], lyf = bly.f[oy];
        for (int ox = 0; ox < outU.w; ++ox) {
            const float L0 = bilinearFast(Y, blx.i0[ox], blx.f[ox], lyi, lyf);
            const int cxi = bcx.i0[ox];
            const float cxf = bcx.f[ox];
            const float w2v = w2r[ox] * lam;
            const float w3v = w3r[ox] * lam;
            if (w2v < 1e-4f && w3v < 1e-4f)
                continue;
            const float au = bilinearFast(aU, cxi, cxf, cyi, cyf);
            const float bu = bilinearFast(bU, cxi, cxf, cyi, cyf);
            const float av = bilinearFast(aV, cxi, cxf, cyi, cyf);
            const float bv = bilinearFast(bV, cxi, cxf, cyi, cyf);
            const float cu = bilinearFast(confU, cxi, cxf, cyi, cyf);
            const float cv = bilinearFast(confV, cxi, cxf, cyi, cyf);
            ru[ox] += w2v * (gur[ox] - ru[ox]) + w3v * cu * (au * L0 + bu - ru[ox]);
            rv[ox] += w2v * (gvr[ox] - rv[ox]) + w3v * cv * (av * L0 + bv - rv[ox]);
        }
    }
}

void blendSelector(Plane &outU, Plane &outV,
                   const Plane &gU, const Plane &gV,
                   const Plane &aU, const Plane &bU, const Plane &aV, const Plane &bV,
                   const Plane &confU, const Plane &confV, const Plane &Y,
                   const ChromaAxis &ax, const ChromaAxis &ay,
                   const Plane &w2, const Plane &w3,
                   int cw, int ch, float lam,
                   const SparseWorkset *workset, PipelineMetrics *metrics) {
    ScopedCpuTimer timer(metrics, CpuProfileSlot::GuidedNormalizationSelector);
    if (!workset) {
        blendSelectorImpl<NativeBackend>(outU, outV, gU, gV, aU, bU, aV, bV,
                                         confU, confV, Y, ax, ay, w2, w3,
                                         cw, ch, lam);
        return;
    }
    const BilinAxis &bcx = ax.chromaBilin;
    const BilinAxis &bcy = ay.chromaBilin;
    const BilinAxis &blx = ax.lumaBilin;
    const BilinAxis &bly = ay.lumaBilin;
    for (int oy = 0; oy < outU.h; ++oy) {
        float *ru = outU.row(oy);
        float *rv = outV.row(oy);
        const int cyi = bcy.i0[oy], lyi = bly.i0[oy];
        const float cyf = bcy.f[oy], lyf = bly.f[oy];
        for (size_t spanIndex = workset->outputRowOffsets[oy];
             spanIndex < workset->outputRowOffsets[oy + 1]; ++spanIndex) {
            const SparseSpan span = workset->outputSpans[spanIndex];
            for (int ox = span.begin; ox < span.end; ++ox) {
                const float w2v = w2.row(oy)[ox] * lam;
                const float w3v = w3.row(oy)[ox] * lam;
                if (w2v < 1e-4f && w3v < 1e-4f)
                    continue;
                const float L0 = bilinearFast(Y, blx.i0[ox], blx.f[ox], lyi, lyf);
                const int cxi = bcx.i0[ox];
                const float cxf = bcx.f[ox];
                const float au = bilinearFast(aU, cxi, cxf, cyi, cyf);
                const float bu = bilinearFast(bU, cxi, cxf, cyi, cyf);
                const float av = bilinearFast(aV, cxi, cxf, cyi, cyf);
                const float bv = bilinearFast(bV, cxi, cxf, cyi, cyf);
                const float cu = bilinearFast(confU, cxi, cxf, cyi, cyf);
                const float cv = bilinearFast(confV, cxi, cxf, cyi, cyf);
                ru[ox] += w2v * (gU.row(oy)[ox] - ru[ox])
                    + w3v * cu * (au * L0 + bu - ru[ox]);
                rv[ox] += w2v * (gV.row(oy)[ox] - rv[ox])
                    + w3v * cv * (av * L0 + bv - rv[ox]);
            }
        }
    }
}

void blendSelectorCompressed(Plane &outU, Plane &outV,
                             const CompressedSelector &selector,
                             const Plane &aU, const Plane &bU,
                             const Plane &aV, const Plane &bV,
                             const Plane &confU, const Plane &confV,
                             const Plane &Y, const ChromaAxis &ax,
                             const ChromaAxis &ay,
                             const SparseWorkset &workset, float lam,
                             PipelineMetrics *metrics) {
    ScopedCpuTimer timer(metrics, CpuProfileSlot::GuidedNormalizationSelector);
    const BilinAxis &bcx = ax.chromaBilin;
    const BilinAxis &bcy = ay.chromaBilin;
    const BilinAxis &blx = ax.lumaBilin;
    const BilinAxis &bly = ay.lumaBilin;
    for (int oy = 0; oy < outU.h; ++oy) {
        float *ru = outU.row(oy), *rv = outV.row(oy);
        const int cy = bcy.i0[oy], ly = bly.i0[oy];
        const float cyf = bcy.f[oy], lyf = bly.f[oy];
        size_t index = workset.outputIndexRowOffsets[oy];
        for (size_t spanIndex = workset.outputRowOffsets[oy];
             spanIndex < workset.outputRowOffsets[oy + 1]; ++spanIndex) {
            const SparseSpan span = workset.outputSpans[spanIndex];
            for (int ox = span.begin; ox < span.end; ++ox, ++index) {
                const float plainU = ru[ox], plainV = rv[ox];
                const float w3 = lam * selector.w3[index];
                float valueU = plainU + lam * selector.guidedDeltaU[index];
                float valueV = plainV + lam * selector.guidedDeltaV[index];
                if (w3 != 0.0f) {
                    const int cx = bcx.i0[ox];
                    const float cxf = bcx.f[ox];
                    const float luma = bilinearFast(
                        Y, blx.i0[ox], blx.f[ox], ly, lyf);
                    const float au = bilinearFast(aU, cx, cxf, cy, cyf);
                    const float bu = bilinearFast(bU, cx, cxf, cy, cyf);
                    const float av = bilinearFast(aV, cx, cxf, cy, cyf);
                    const float bv = bilinearFast(bV, cx, cxf, cy, cyf);
                    const float cu = bilinearFast(confU, cx, cxf, cy, cyf);
                    const float cv = bilinearFast(confV, cx, cxf, cy, cyf);
                    valueU += w3 * cu * (au * luma + bu - plainU);
                    valueV += w3 * cv * (av * luma + bv - plainV);
                }
                ru[ox] = valueU;
                rv[ox] = valueV;
            }
        }
    }
}

namespace {

// Every chroma center lies on an integer or half-integer luma coordinate.
// The center uses a point sample, while neighboring taps use footprint means.
void sharpenCenters(float *center, int width, const Plane &luma, int y,
                    double rw, double rh, double sx, double sy) {
    const double lx = (rw - 1) * .5 + sx;
    const double ly = (y + .5) * rh - .5 + sy;
    const int left = int(lx), top = int(ly);
    const bool halfX = lx != left, halfY = ly != top;
    const float *a = luma.row(top), *b = luma.row(top + halfY);
    for (int x = 0; x < width; ++x) {
        const int i = left + int(rw) * x;
        const float u = halfX ? (a[i] + a[i + 1]) * .5f : a[i];
        const float v = halfX ? (b[i] + b[i + 1]) * .5f : b[i];
        center[x] = halfY ? u + (v - u) * .5f : u;
    }
}

template<bool Guided>
void sharpenImpl(Plane &p, const Plane *guideLc, const Plane &luma,
                 double rw, double rh, double sx, double sy, const SharpenData &d) {
    using B = NativeBackend;
    const int padded = (p.w + B::lanes - 1) / B::lanes * B::lanes;
    // Keep five unmodified rows so the result can overwrite the input.
    // Replicate both borders, including the final partial SIMD vector.
    Plane src(padded + 4, 5), guide;
    if constexpr (Guided)
        guide.resizeDiscard(padded + 4, 5);
    auto loadRow = [&](const Plane &in, Plane &ring, int y) {
        const float *row = in.row(y);
        float *dst = ring.row(y % 5);
        dst[0] = dst[1] = row[0];
        std::copy_n(row, p.w, dst + 2);
        std::fill(dst + p.w + 2, dst + ring.w, row[p.w - 1]);
    };

    const float invG2 = 1.f / std::max(float(d.gspatial * d.gspatial), 1e-30f);
    float spatial[5][5];
    for (int j = -2; j <= 2; ++j)
        for (int i = -2; i <= 2; ++i)
            spatial[j + 2][i + 2] = 1.f / (1.f + float(i*i + j*j) * invG2);

    std::vector<float> out(padded), center(Guided ? padded : 0);
    int nextRow = 0;
    for (int y = 0; y < p.h; ++y) {
        for (; nextRow <= y + 2 && nextRow < p.h; ++nextRow) {
            loadRow(p, src, nextRow);
            if constexpr (Guided)
                loadRow(*guideLc, guide, nextRow);
        }
        const float *samples[5], *levels[5];
        for (int j = 0; j < 5; ++j) {
            const int slot = std::clamp(y + j - 2, 0, p.h - 1) % 5;
            samples[j] = src.row(slot) + 2;
            levels[j] = Guided ? guide.row(slot) + 2 : samples[j];
        }
        if constexpr (Guided)
            sharpenCenters(center.data(), p.w, luma, y, rw, rh, sx, sy);

        for (int x = 0; x < p.w; x += B::lanes) {
            const auto c = B::load(samples[2] + x);
            const auto ref = Guided ? B::load(center.data() + x) : c;
            auto lo = c, hi = c, range = B::zero();
            for (int j = 0; j < 5; ++j) {
                for (int i = -2; i <= 2; ++i) {
                    const auto v = B::load(samples[j] + x + i);
                    lo = B::min(lo, v);
                    hi = B::max(hi, v);
                    if constexpr (Guided)
                        range = B::max(range, B::abs(B::load(levels[j] + x + i) - ref));
                }
            }
            if constexpr (!Guided)
                range = B::max(c - lo, hi - c);

            // The two middle slopes widen the gate on ramps while ignoring
            // the outlying difference across a step. Their order is immaterial.
            auto diff = [&](int j, int i) { return B::abs(B::load(samples[j] + x + i) - c); };
            const auto l = diff(2, -1), r = diff(2, 1), t = diff(1, 0), b = diff(3, 0);
            const auto a = B::max(B::min(l, r), B::min(t, b));
            const auto z = B::min(B::max(l, r), B::max(t, b));
            const auto floor = B::max(B::set1(float(d.sigma)), B::set1(float(d.sratio)) * range);
            const auto sig = B::max(floor, B::set1(1.5f) * (a + z));
            const auto invS2 = B::set1(1.f) / B::max(sig * sig, B::set1(1e-30f));
            auto hp = B::zero(), weight = B::zero();
            for (int j = 0; j < 5; ++j) {
                for (int i = -2; i <= 2; ++i) {
                    if (i == 0 && j == 2)
                        continue;
                    const auto v = B::load(samples[j] + x + i);
                    const auto delta = (Guided ? B::load(levels[j] + x + i) : v) - ref;
                    const auto sim = B::set1(1.f) / B::fmadd(delta * delta, invS2, B::set1(1.f));
                    const auto w = B::set1(spatial[j][i + 2]) * sim;
                    hp = B::fmadd(w, c - v, hp);
                    weight = weight + w;
                }
            }
            const auto eps = B::set1(1e-6f);
            const auto update = B::set1(float(d.alpha)) * hp / B::max(weight, eps);
            auto v = B::select(B::greater(weight, eps), c + update, c);
            if (d.arMargin >= 0.0) {
                const auto margin = B::set1(float(d.arMargin));
                v = B::max(lo - margin, B::min(v, hi + margin));
            }
            B::store(out.data() + x, v);
        }
        std::copy_n(out.data(), p.w, p.row(y));
    }
}

} // namespace

void sharpenPlane(Plane &p, const Plane *guideLc, const Plane &guideY,
                  double rw, double rh, double shiftX, double shiftY,
                  const SharpenData &d) {
    if (guideLc)
        sharpenImpl<true>(p, guideLc, guideY, rw, rh, shiftX, shiftY, d);
    else
        sharpenImpl<false>(p, nullptr, guideY, rw, rh, shiftX, shiftY, d);
}

namespace {

// The two output phases together can reference residuals from j-3 through j+3.
constexpr int bpSlots = 8;
static_assert(bpSlots >= 7 && (bpSlots & (bpSlots - 1)) == 0);
inline int bpSlot(int y) { return y & (bpSlots - 1); }

// All same-size 420 apertures have stride two. Fuse the horizontal
// decimation with vertical filtering, avoiding a full intermediate frame.
void bpResidualRow(const Plane &out, const Plane &src, Plane &r,
                   bool left, const WeightTable &wy, int y, float *line, float area) {
    const float *a = out.row(std::max(0, wy.start[y]));
    const float *b = out.row(wy.start[y] + 1);
    const float *c = out.row(std::min(out.h - 1, wy.start[y] + 2));
    const float *w = wy.w.data() + size_t(y) * wy.sup;
    if (wy.sup == 2) {
        for (int x = 0; x < out.w; ++x)
            line[x] = (a[x] + b[x]) * .5f;
    } else {
        for (int x = 0; x < out.w; ++x)
            line[x] = w[0]*a[x] + w[1]*b[x] + w[2]*c[x];
    }
    float *dst = r.row(bpSlot(y));
    const float *s = src.row(y);
    if (left) {
        dst[0] = area * (s[0] - (2*line[0] + line[1]) / 3);
        for (int i = 1; i < src.w; ++i)
            dst[i] = area * (s[i] - .25f*(line[2*i-1] + 2*line[2*i] + line[2*i+1]));
    } else {
        for (int i = 0; i < src.w; ++i)
            dst[i] = area * (s[i] - .5f*(line[2*i] + line[2*i+1]));
    }
}

// The shared gain falls at isolated or oscillatory samples (small central
// differences relative to the residual), and for large absolute residuals.
// Apply it before the transpose, keeping the correct overlap normalization.
template<bool Local, bool Bleed>
void attenuateResidualRow(float lanczos, const Plane &activity, const Plane &u,
                          const Plane &v, Plane &ru, Plane &rv, int y) {
    const float *a = u.row(y), *b = v.row(y);
    const float *up = u.row(std::max(0,y-1)), *vp = v.row(std::max(0,y-1));
    const float *un = u.row(std::min(u.h-1,y+1)), *vn = v.row(std::min(v.h-1,y+1));
    const float *applied = activity.w ? activity.row(y) : nullptr;
    float *du = ru.row(bpSlot(y)), *dv = rv.row(bpSlot(y));
    auto apply = [&](int x, int l, int h)
#if defined(__GNUC__)
                     __attribute__((always_inline))
#endif
    {
        const float gain =
            residualGain<Local, Bleed>(lanczos, applied ? applied[x] : 0.f, du[x], dv[x], a[x], a[l],
                                       a[h], up[x], un[x], b[x], b[l], b[h], vp[x], vn[x]);
        du[x] *= gain;
        dv[x] *= gain;
    };
    apply(0,0,std::min(1,u.w-1));
    for (int x = 1; x < u.w-1; ++x) apply(x,x-1,x+1);
    if (u.w > 1) apply(u.w-1,u.w-2,u.w-1);
}

// Consecutive output rows only use the pairs (j-1,j), (j,j+1).
// Recycle the older hull row when the next pair starts.
void bpBoundsRow(const Plane &src, int y, Plane &lo, Plane &hi) {
    const float *a = src.row(std::max(0,y-1)), *b = src.row(y);
    const float *c = src.row(std::min(src.h-1,y+1));
    float *mn = lo.row(y & 1), *mx = hi.row(y & 1);
    auto apply = [&](int x, int l, int h) {
        auto low = [&](int i) { return std::min(a[i], std::min(b[i], c[i])); };
        auto high = [&](int i) { return std::max(a[i], std::max(b[i], c[i])); };
        mn[x] = std::min(low(l), std::min(low(x), low(h)));
        mx[x] = std::max(high(l), std::max(high(x), high(h)));
    };
    apply(0,0,std::min(1,src.w-1));
    for (int x = 1; x < src.w-1; ++x) apply(x,x-1,x+1);
    if (src.w > 1) apply(src.w-1,src.w-2,src.w-1);
}

// A fixed 2:1 lattice has one interior decimation phase and two transpose
// phases. Share the coefficients there, keeping exact tables at the edges.
// With left siting, the even samples hit the zeros of the triangle or
// Lanczos kernel except at the center. Skip those taps in SIMD interiors
// (sin(n*pi) in the reference table can leave tiny rounding residuals).
// Accumulate each forward prediction directly into the residual. The
// transpose still writes a row for the following vertical projection.
template<int Taps, bool Up, bool Left = false>
void bpHorizontal(const float *s, int width, float *d, const WeightTable &t,
                  const float *source = nullptr, float weight = 0.f,
                  [[maybe_unused]] float *phases = nullptr) {
    constexpr int border = 2*Taps;
    const int end = t.n-border;
    if constexpr (!Up) assert(source && phases);
    auto store = [&](int i, float sum) {
        if constexpr (Up) d[i] = sum;
        else d[i] += weight * (source[i] - sum);
    };
    auto edge = [&](int i) {
        const float *weights = t.w.data() + size_t(i)*Taps;
        float sum = 0;
        for (int j = 0; j < Taps; ++j)
            sum += s[std::clamp(t.start[i]+j, 0, width-1)]*weights[j];
        store(i, sum);
    };
    int i = 0;
    for (; i < std::min(t.n, border); ++i) edge(i);
    if (i < end) {
        const float *w = t.w.data()+size_t(border)*Taps;
        const int first = t.start[border];
        if constexpr (Up) {
            const int second = t.start[border+1];
#if LGCR_SIMD
            // Evaluate one vector per phase, then interleave.
            for (; i <= end - 2 * kLanes; i += 2 * kLanes) {
                const int j = (i-border)/2;
                auto a = hn::Zero(df), b = a;
                for (int k = 0; k < Taps; ++k) {
                    if (!Left || k == Taps / 2 - 1)
                        a = hn::MulAdd(hn::Set(df, w[k]), hn::LoadU(df, s + first + j + k), a);
                    b = hn::MulAdd(hn::Set(df, w[Taps + k]), hn::LoadU(df, s + second + j + k), b);
                }
                hn::StoreInterleaved2(a, b, df, d + i);
            }
#endif
            for (; i < end; i+=2) {
                const int j = (i-border)/2;
                float a = 0, b = 0;
                for (int k = 0; k < Taps; ++k) {
                    a += w[k]*s[first+j+k];
                    b += w[Taps+k]*s[second+j+k];
                }
                d[i] = a;
                d[i+1] = b;
            }
        } else {
#if LGCR_SIMD
            // Split the overlapping windows once instead of shuffling the
            // same samples for each pair of taps. Both phases share one work row.
            float *even = phases, *odd = phases + t.n;
            const int pairs = end - border + Taps / 2 - 1;
            int j = 0;
            for (; j + kLanes <= pairs; j += kLanes) {
                FloatVec a, b;
                hn::LoadInterleaved2(df, s + first + 2*j, a, b);
                hn::StoreU(a, df, even + j);
                hn::StoreU(b, df, odd + j);
            }
            for (; j < pairs; ++j) {
                even[j] = s[first + 2*j];
                odd[j] = s[first + 2*j + 1];
            }
            for (; i + kLanes <= end; i += kLanes) {
                auto sum = hn::Zero(df);
                for (int k = 0; k < Taps; k += 2) {
                    const int offset = i - border + k/2;
                    if (!Left || k == Taps / 2)
                        sum = hn::MulAdd(hn::Set(df, w[k]), hn::LoadU(df, even + offset), sum);
                    sum = hn::MulAdd(hn::Set(df, w[k+1]), hn::LoadU(df, odd + offset), sum);
                }
                const auto error = hn::Sub(hn::LoadU(df, source + i), sum);
                // Follow the scalar residual's contraction policy even with FMA available.
                const auto correction = hn::Mul(hn::Set(df, weight), error);
                hn::StoreU(hn::Add(hn::LoadU(df, d + i), correction), df, d + i);
            }
#endif
            for (; i < end; ++i) {
                float a = 0;
                for (int k = 0; k < Taps; ++k)
                    a += w[k]*s[first+2*(i-border)+k];
                store(i, a);
            }
        }
    }
    for (; i < t.n; ++i) edge(i);
}

// At most six Lanczos rows followed by two triangle rows. Append
// the filters in order so the vertical dot product has one accumulator.
struct BPVertical {
    int count = 0;
    const float *row[8];
    float gain[8];

    void project(float *dst, int n) const {
        auto apply = [&](auto taps) {
            for (int x = 0; x < n; ++x) {
                float sum = 0;
                for (int k = 0; k < taps; ++k) sum += gain[k]*row[k][x];
                dst[x] = sum;
            }
        };
        if (count == 6) apply(std::integral_constant<int, 6>{});
        else if (count == 2) apply(std::integral_constant<int, 2>{});
        else if (count == 8) apply(std::integral_constant<int, 8>{});
        else apply(count);
    }
};

// Model the encoder as a sum of complete 2-D operators. Mixing each
// axis independently would introduce unwanted cross terms.
struct BPFilter {
    float weight;
    bool left;
    WeightTable x, y, tx, ty;
    // The residual producer and both transpose rings advance together.
    Plane rows[2];
    int nextRow[2]{};

    BPFilter(float w, BPKernel kernel, const LGCRData &d, FrameScratchAllocator *scratch)
        : weight(w), left(d.shiftX == -.5) {
        if (weight <= 0) return;
        x = bpWeights(d.outW, d.shiftX, kernel);
        y = bpWeights(d.outH, d.shiftY, kernel);
        tx = bpTranspose(x);
        ty = bpTranspose(y);
        for (Plane &p : rows) p = scratchPlane(scratch, d.outW, ty.sup);
    }

    template<int Taps>
    void downRow(const Plane &out, const Plane &src, Plane &r, Plane &work, int j) {
        float *line = work.row(1);
        const float *w = y.w.data()+size_t(j)*Taps;
        const float *a[Taps];
        for (int k = 0; k < Taps; ++k)
            a[k] = out.row(std::clamp(y.start[j]+k,0,out.h-1));
        for (int i = 0; i < out.w; ++i) {
            float v = 0;
            for (int k = 0; k < Taps; ++k) v += w[k]*a[k][i];
            line[i] = v;
        }
        const float *s = src.row(j);
        float *dst = r.row(bpSlot(j));
        if (left) bpHorizontal<Taps, false, true>(line, out.w, dst, x, s, weight, work.row(2));
        else bpHorizontal<Taps, false>(line, out.w, dst, x, s, weight, work.row(2));
    }

    void append(const Plane &r, int j, BPVertical &vertical, int channel) {
        Plane &ring = rows[channel];
        int &next = nextRow[channel];
        const float *w = ty.w.data()+size_t(j)*ty.sup;
        // The residual plane stores ring slots. The transpose table
        // spans the full output height, twice the number of residual rows.
        const int end = std::min(ty.start[j] + ty.sup, ty.n / 2);
        for (; next < end; ++next) {
            float *dst = ring.row(next % ty.sup);
            if (tx.sup == 2) bpHorizontal<2,true>(r.row(bpSlot(next)),r.w,dst,tx);
            else if (left) bpHorizontal<6,true,true>(r.row(bpSlot(next)),r.w,dst,tx);
            else bpHorizontal<6,true>(r.row(bpSlot(next)),r.w,dst,tx);
        }
        for (int k = 0; k < ty.sup; ++k) {
            if (w[k] == 0) continue;
            vertical.row[vertical.count] = ring.row((ty.start[j]+k) % ty.sup);
            vertical.gain[vertical.count++] = weight*w[k];
        }
    }
};

using BPFilters = std::array<BPFilter, 2>;

// Apply D^T / (D^T 1) by gathering two phases, instead of scattering
// overlapping 2x2 / 3x3 footprints to a full-sized delta plane.
// At the truncated aperture, the two contributions are 1/3 and 1/4,
// giving normalized weights 4/7 and 3/7. Hulls stay bilinear throughout.
template<bool Left, bool Clamp, bool Mixed = false>
void bpApply(Plane &out, const Plane &src, const Plane &r, Plane &lo, Plane &hi,
             const LGCRData &d, float gain, BPFilters &filters, float area,
             int channel, int j, Plane &work, Plane *strip) {
    const int n = r.w;
    const float margin = float(d.arMargin);
    float *low = work.row(1), *high = low + n;
    float *alt = Mixed ? work.row(2) : nullptr;
    if constexpr (Clamp) {
        if (j == 0) bpBoundsRow(src, 0, lo, hi);
    }
    for (int y = 2*j; y < 2*j+2; ++y) {
        const bool centered = d.shiftY == 0;
        const bool odd = (y & 1) != 0;
        const int k = std::clamp(j + (odd ? 1 : -1), 0, src.h - 1);
        const float fy = centered ? .25f : (odd == (d.shiftY < 0) ? .5f : 0.f);
        float wy = centered ? 0.f : fy;
        if (d.shiftY < 0 && y == 1) wy = 3.f/7;
        if (d.shiftY > 0 && y == out.h - 2) wy = 3.f/7;
        auto blend = [&](float *dst, const float *a, const float *b, float w) {
            for (int i = 0; i < n; ++i)
                dst[i] = a[i] + w * (b[i] - a[i]);
        };
        // For centered 4:2:0, both output rows use the same residual.
        // Only the hull needs vertical interpolation in that case.
        const float *delta = r.row(bpSlot(j));
        if (wy != 0) {
            blend(work.row(0), delta, r.row(bpSlot(k)), wy);
            delta = work.row(0);
        }
        if constexpr (Clamp) {
            if (k > j) bpBoundsRow(src, k, lo, hi);
            blend(low, lo.row(j & 1), lo.row(k & 1), fy);
            blend(high, hi.row(j & 1), hi.row(k & 1), fy);
        }
        float *input = out.row(y);
        float *dst = strip ? strip->row(y & 1) : input;
        BPVertical vertical;
        if constexpr (Mixed) {
            for (auto &f : filters)
                if (f.weight > 0) f.append(r, y, vertical, channel);
        }
        auto pair = [&](int i, int l, int h, float wx)
#if defined(__GNUC__)
            __attribute__((always_inline))
#endif
        {
            auto write = [&](int x, int neighbor, float f, float step)
#if defined(__GNUC__)
                __attribute__((always_inline))
#endif
            {
                const float base = input[x];
                if constexpr (Mixed) step = area*step + alt[x];
                float value = base + gain * step;
                if constexpr (Clamp) {
                    const float mn = low[i] + f*(low[neighbor]-low[i]) - margin;
                    const float mx = high[i] + f*(high[neighbor]-high[i]) + margin;
                    value = std::clamp(value, std::min(base, mn), std::max(base, mx));
                }
                dst[x] = value;
            };
            write(2*i, l, Left ? 0.f : .25f, delta[i]);
            write(2*i+1, h, Left ? .5f : .25f, delta[i] + wx*(delta[h]-delta[i]));
        };
#if LGCR_SIMD && HWY_ARCH_X86 && HWY_NATIVE_FMA && defined(__GNUC__) && !defined(__clang__)
        // Keep the vertical dot product in registers through both output
        // phases and their hull clamps. Specialize the two common lengths
        // (triangle and Lanczos), sharing the loop for clipped borders.
        if constexpr (Mixed && Clamp) {
            auto project = [&](auto taps) {
                auto edge = [&](int i, int l, int h, float wx) {
                    for (int x = 2*i; x < 2*i+2; ++x) {
                        float s = 0;
                        for (int k = 0; k < taps; ++k) s += vertical.gain[k]*vertical.row[k][x];
                        alt[x] = s;
                    }
                    pair(i, l, h, wx);
                };
                edge(0, 0, 1, Left ? 3.f/7 : 0.f);
                int i = 1;
                for (; i+kLanes <= n-1; i += kLanes) {
                    auto a = hn::Zero(df), b = a;
                    for (int k = 0; k < taps; ++k) {
                        const float *row = vertical.row[k] + 2*i;
                        const auto w = hn::Set(df, vertical.gain[k]);
                        a = hn::MulAdd(w, hn::LoadU(df, row), a);
                        b = hn::MulAdd(w, hn::LoadU(df, row+kLanes), b);
                    }
                    auto blendX = [&](const float *p, int offset, float f) {
                        const auto c = hn::LoadU(df, p+i);
                        if (f == 0.f) return c;
                        return hn::MulAdd(hn::Set(df, f), hn::Sub(hn::LoadU(df, p+i+offset), c), c);
                    };
                    auto write = [&](FloatVec base, FloatVec projected, FloatVec step,
                                     int offset, float f) {
                        step = hn::MulAdd(hn::Set(df, area), step, projected);
                        const auto v = hn::MulAdd(hn::Set(df, gain), step, base);
                        const auto mn = hn::Sub(blendX(low, offset, f), hn::Set(df, margin));
                        const auto mx = hn::Add(blendX(high, offset, f), hn::Set(df, margin));
                        // x86 MIN/MAX keep the second operand on ties.
                        return hn::Min(hn::Max(mx, base), hn::Max(hn::Min(mn, base), v));
                    };
                    FloatVec even, odd;
                    hn::LoadInterleaved2(df, input + 2*i, even, odd);
                    even = write(even, hn::ConcatEven(df,b,a), hn::LoadU(df,delta+i), -1, Left ? 0.f : .25f);
                    odd = write(odd, hn::ConcatOdd(df,b,a), blendX(delta,1,Left ? .5f : 0.f), 1, Left ? .5f : .25f);
                    hn::StoreInterleaved2(even, odd, df, dst + 2*i);
                }
                for (; i < n-1; ++i) edge(i, i-1, i+1, Left ? .5f : 0.f);
                edge(n-1, n-2, n-1, 0.f);
            };
            if (n >= kLanes + 2) {
                if (vertical.count == 2) project(std::integral_constant<int, 2>{});
                else if (vertical.count == 6) project(std::integral_constant<int, 6>{});
                else project(vertical.count);
                continue;
            }
        }
#endif
        if constexpr (Mixed) vertical.project(alt, out.w);
        pair(0, 0, std::min(n-1, 1), Left ? 3.f/7 : 0.f);
        for (int i = 1; i < n-1; ++i)
            pair(i, i-1, i+1, Left ? .5f : 0.f);
        if (n > 1) pair(n-1, n-2, n-1, 0.f);
    }
}

} // namespace

void backProject(const BPEstimate &model, const Plane &activity,
                 Plane &outU, Plane &outV, const Plane &u, const Plane &v,
                 const LGCRData &d, FrameScratchAllocator *scratch, PipelineMetrics *metrics,
                 const BPOutput16 *packed) {
    const bool left = d.shiftX < 0;
    const float area = std::max(0.f, 1.f-model.lanczos-model.triangle);
    BPFilters filters = {{{model.lanczos, BPKernel::Lanczos, d, scratch},
                          {model.triangle, BPKernel::Triangle, d, scratch}}};
    const auto wy = areaWeights(outU.h, u.h, d.shiftY);
    // Eight slots cover the seven-row residual window with one spare.
    Plane ru = scratchPlane(scratch, u.w, bpSlots), rv = scratchPlane(scratch, u.w, bpSlots);
    const bool mixed = model.lanczos > 0 || model.triangle > 0;
    // The area pass, vertical line and phase split reuse the update's
    // delta, paired hulls and alternate correction, respectively.
    // Each of these fits in one full-width row, regardless of stride.
    assert(outU.w == 2*u.w && outU.h == 2*u.h);
    Plane work = scratchPlane(scratch, outU.w, mixed ? 3 : 2);
    auto residual = [&](const Plane &out, const Plane &src, Plane &r, int y) {
        // Seed the row with the weighted area error. Each other kernel
        // adds its own error in place, preserving the original sum order.
        if (area > 0)
            bpResidualRow(out, src, r, left, wy, y, work.row(0), area);
        else
            std::fill_n(r.row(bpSlot(y)), r.w, 0.f);
        if (!mixed) return;
        for (auto &f : filters) {
            if (f.weight <= 0) continue;
            if (f.x.sup == 4) f.downRow<4>(out, src, r, work, y);
            else f.downRow<12>(out, src, r, work, y);
        }
    };
    const bool adaptive = d.bpKernel == BPKernel::Adaptive;
    auto produce = [&](int y) {
        {
            ScopedCpuTimer timer(metrics, CpuProfileSlot::BPForward);
            residual(outU, u, ru, y);
            residual(outV, v, rv, y);
        }
        if (!d.adaptiveBP) return;
        ScopedCpuTimer timer(metrics, CpuProfileSlot::BPAttenuate);
        auto attenuate = [&](auto local, auto bleed) {
            attenuateResidualRow<local,bleed>(model.lanczos, activity, u, v, ru, rv, y);
        };
        auto select = [&](auto local) {
            if (adaptive && d.bpBleed) attenuate(local, std::true_type{});
            else attenuate(local, std::false_type{});
        };
        if (adaptive && d.bpLocal) select(std::true_type{});
        else select(std::false_type{});
    };
    Plane low[2], high[2];
    if (d.arMargin >= 0) {
        for (int c = 0; c < 2; ++c) {
            low[c] = scratchPlane(scratch, u.w, 2);
            high[c] = scratchPlane(scratch, u.w, 2);
        }
    }
    const float gain = float(d.bp)*model.gain;
    // A residual row finalizes two full-width rows. Quantize them while
    // hot using the normal conversion so all backends retain its rounding.
    Plane strip[2];
    size_t nextFringe = 0;
    if (packed)
        for (auto &plane : strip)
            plane = scratchPlane(scratch, outU.w, 2);
    auto apply = [&](Plane &out, const Plane &src, const Plane &r, int channel, int j) {
        Plane &lo = low[channel], &hi = high[channel];
        Plane *target = packed ? &strip[channel] : nullptr;
        auto update = [&](auto phase, auto clamp) {
            if (mixed) bpApply<phase, clamp, true>(out, src, r, lo, hi, d, gain, filters, area, channel, j, work, target);
            else bpApply<phase, clamp>(out, src, r, lo, hi, d, gain, filters, area, channel, j, work, target);
        };
        if (d.arMargin >= 0) {
            if (left) update(std::true_type{}, std::true_type{});
            else update(std::false_type{}, std::true_type{});
        } else if (left) update(std::true_type{}, std::false_type{});
        else update(std::false_type{}, std::false_type{});
    };
    // For a 12-tap footprint starting at 2*i + {0,1} - 6, the
    // transpose for rows 2*j and 2*j+1 can only use i in [j-3,j+3].
    // The first uncomputed residual (j+4) starts at 2*j+2 or later,
    // so we can overwrite both rows now. The same argument for the
    // 4-tap triangle and the smaller area footprint needs one row.
    const int lookahead = model.lanczos > 0 ? 3 : 1;
    int produced = 0;
    for (int j = 0; j < u.h; ++j) {
        while (produced < std::min(j + lookahead + 1, u.h)) produce(produced++);
        ScopedCpuTimer timer(metrics, CpuProfileSlot::BPUpdate);
        apply(outU, u, ru, 0, j);
        apply(outV, v, rv, 1, j);
        if (packed) {
            // Guard and suppress in float after both channels have been corrected.
            if (packed->fringe)
                nextFringe = applyFringe(*packed->fringe, strip[0], strip[1],
                                         d.fringeBP, d.fringe, 2*j, nextFringe);
            for (int c = 0; c < 2; ++c) {
                const auto stride = packed->stride[c];
                floatToPlane<uint16_t>(strip[c], packed->plane[c] + 2*j*stride,
                                       stride, outU.w, 2, 65535., 32767.5, 0, 65535);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TRecon support: integer-pel luma block matching
// ---------------------------------------------------------------------------

void blockMatch(const Plane &cur, const Plane &nbr, int blockSize, int search,
                float tsad, std::vector<int16_t> &mvx, std::vector<int16_t> &mvy,
                std::vector<float> &conf, int &bw, int &bh) {
    bw = (cur.w + blockSize - 1) / blockSize;
    bh = (cur.h + blockSize - 1) / blockSize;
    mvx.assign(size_t(bw) * bh, 0);
    mvy.assign(size_t(bw) * bh, 0);
    conf.assign(size_t(bw) * bh, 0.0f);
    const float invT2 = 1.0f / (tsad * tsad);
    const float noiseVariance = 0.25f * tsad * tsad;

    for (int by = 0; by < bh; ++by)
        for (int bx = 0; bx < bw; ++bx) {
            const size_t idx = size_t(by) * bw + bx;
            const int x0 = bx * blockSize, y0 = by * blockSize;
            const int bw_ = std::min(blockSize, cur.w - x0);
            const int bh_ = std::min(blockSize, cur.h - y0);
            double sum = 0.0, sum2 = 0.0;
            float sad0 = 0.0f;
            for (int j = 0; j < bh_; j += 2) {
                const float *a = cur.row(y0 + j) + x0;
                const float *b = nbr.row(y0 + j) + x0;
                for (int i = 0; i < bw_; i += 2) {
                    const float v = a[i];
                    sum += v;
                    sum2 += double(v) * v;
                    sad0 += std::fabs(v - b[i]);
                }
            }
            const float npix = float((bw_ + 1) / 2 * ((bh_ + 1) / 2));
            const float snapThreshold = 0.10f * tsad;
            const float margin = snapThreshold * npix;
            float best = sad0;
            int bdx = 0, bdy = 0;
            // Skip the search when even a perfect match would snap to zero.
            if (sad0 > margin && search > 0) {
                const int minX = std::max(-search, -x0);
                const int maxX = std::min(search, cur.w - x0 - bw_);
                const int minY = std::max(-search, -y0);
                int maxY = std::min(search, cur.h - y0 - bh_);
                auto scalarSad = [&](int dx, int dy, float limit) {
                    float sad = 0.0f;
                    for (int j = 0; j < bh_ && sad <= limit; j += 2) {
                        const float *a = cur.row(y0 + j) + x0;
                        const float *b = nbr.row(y0 + dy + j) + x0 + dx;
                        for (int i = 0; i < bw_; i += 2)
                            sad += std::fabs(a[i] - b[i]);
                    }
                    return sad;
                };
#if LGCR_SIMD
                // On coherent pans, test the displacement shared by the blocks
                // above and to the left. Only a full SAD can supply a bound.
                // The regular scan still chooses the winner in its original order.
                float bound = sad0;
                if (bx && by && mvx[idx - 1] == mvx[idx - bw] && mvy[idx - 1] == mvy[idx - bw]) {
                    const int dx = mvx[idx - 1], dy = mvy[idx - 1];
                    if ((dx || dy) && dx >= minX && dx <= maxX && dy >= minY && dy <= maxY &&
                        std::fabs(cur.row(y0)[x0] - nbr.row(y0 + dy)[x0 + dx]) <= snapThreshold) {
                        const float cost = scalarSad(dx, dy, margin);
                        if (cost <= margin)
                            bound = cost;
                    }
                }
#endif
                auto consider = [&](int dx, int dy, float sad) {
                    // Keep the first minimum with the smallest Manhattan norm.
                    if (sad < best || (sad == best &&
                        std::abs(dx) + std::abs(dy) < std::abs(bdx) + std::abs(bdy))) {
                        best = sad;
                        bdx = dx;
                        bdy = dy;
                        // A tie with a perfect match can only win on a smaller norm.
                        if (sad == 0.0f)
                            maxY = std::min(maxY, std::abs(dx) + std::abs(dy) - 1);
                    }
                };
                // Keep the extra SIMD test out of the loop on noisy blocks.
                auto searchRows = [&]([[maybe_unused]] auto early) {
                    for (int dy = minY; dy <= maxY; ++dy) {
                        int dx = minX;
#if LGCR_SIMD
                        // Each lane tests a horizontal displacement, keeping the scalar
                        // sample order and tie-breaking exact even on periodic textures.
                        // Pair two strips so each current sample feeds two independent
                        // SAD sums. Overlap the last strip to keep all loads in bounds.
                        if (cur.w - bw_ + 1 >= kLanes) {
                            const int last = std::max(-x0, maxX - kLanes + 1);
                            auto accept = [&](int start, FloatVec sad) {
                                if (hn::AllTrue(df, hn::Gt(sad, hn::Set(df, best))))
                                    return;
                                float costs[kLanes];
                                hn::StoreU(sad, df, costs);
                                // With a narrow search some loaded lanes are outside the window.
                                const int begin = std::max(0, minX - start);
                                const int end = std::min(kLanes, maxX + 1 - start);
                                for (int k = begin; k < end; ++k)
                                    consider(start + k, dy, costs[k]);
                            };
                            for (; dx <= maxX; dx += 2 * kLanes) {
                                const int left = std::min(dx, last);
                                const int right = std::min(dx + kLanes, last);
                                FloatVec lo = hn::Zero(df), hi = hn::Zero(df);
                                int j = 0;
                                for (; j < bh_; j += 2) {
                                    const float *a = cur.row(y0 + j) + x0;
                                    const float *b = nbr.row(y0 + dy + j) + x0;
                                    for (int i = 0; i < bw_; i += 2) {
                                        const auto v = hn::Set(df, a[i]);
                                        lo = hn::Add(lo, hn::Abs(hn::Sub(v, hn::LoadU(df, b + left + i))));
                                        hi = hn::Add(hi, hn::Abs(hn::Sub(v, hn::LoadU(df, b + right + i))));
                                    }
                                    if constexpr (early) {
                                        // After two sampled rows, reject only if both
                                        // strips already exceed the bound. Keep ties.
                                        if (j == 2 && hn::AllTrue(df, hn::Gt(
                                                hn::Min(lo, hi), hn::Set(df, bound))))
                                            break;
                                    }
                                }
                                if (j < bh_)
                                    continue;
                                accept(left, lo);
                                if (left != right)
                                    accept(right, hi);
                            }
                        }
#endif
                        for (; dx <= maxX; ++dx)
                            consider(dx, dy, scalarSad(dx, dy, best));
                    }
                };
#if LGCR_SIMD
                if (bound <= margin)
                    searchRows(std::true_type{});
                else
#endif
                    searchRows(std::false_type{});
            }
            // Zero-motion snap: accept a nonzero vector only when it beats
            // staying put by a real margin. In noisy flat blocks the search
            // otherwise mines a random small vector out of the noise.
            if ((bdx != 0 || bdy != 0) && sad0 - best <= margin) {
                bdx = 0;
                bdy = 0;
                best = sad0;
            }
            mvx[idx] = int16_t(bdx);
            mvy[idx] = int16_t(bdy);
            const float sadPx = best / npix;
            // match quality x observability. Motion is only observable where
            // the LUMA block has texture: a flat block matches everywhere
            // (margin-based uniqueness fails differently: it also fires on
            // straight edges via the aperture ambiguity). The earlier
            // first-scan tie rule picked a far corner at FULL confidence and
            // dragged chroma texture across the frame (0.012 -> 0.059).
            const float var = float(std::max(0.0, sum2 / npix - (sum / npix) * (sum / npix)));
            const float matchQ = 1.0f / (1.0f + sadPx * sadPx * invT2);
            const float uniq = var / (var + noiseVariance);
            conf[idx] = matchQ * uniq;
        }
}

void applyChromaConsistency(const Plane &curU, const Plane &curV,
                            const Plane &nbrU, const Plane &nbrV,
                            int lumaW, int lumaH, int blockSize,
                            const std::vector<int16_t> &mvx,
                            const std::vector<int16_t> &mvy,
                            int bw, int bh, std::vector<float> &conf) {
    const double rw = double(lumaW) / curU.w;
    const double rh = double(lumaH) / curU.h;
    std::vector<float> delta;
    delta.reserve(size_t(std::ceil(blockSize / rw)) *
                  size_t(std::ceil(blockSize / rh)));

    for (int by = 0; by < bh; ++by) {
        for (int bx = 0; bx < bw; ++bx) {
            const size_t bi = size_t(by) * bw + bx;
            if (conf[bi] <= 0.0f)
                continue;
            const int lx0 = bx * blockSize;
            const int ly0 = by * blockSize;
            const int lx1 = std::min(lumaW, lx0 + blockSize);
            const int ly1 = std::min(lumaH, ly0 + blockSize);
            const int cx0 = std::clamp(int(std::floor(lx0 / rw)), 0, curU.w - 1);
            const int cy0 = std::clamp(int(std::floor(ly0 / rh)), 0, curU.h - 1);
            const int cx1 = std::clamp(int(std::ceil(lx1 / rw)), cx0 + 1, curU.w);
            const int cy1 = std::clamp(int(std::ceil(ly1 / rh)), cy0 + 1, curU.h);
            // Every pixel in this block uses the same chroma displacement.
            // Round nearest with ties toward +infinity: after clamping at zero
            // this matches lround(position + displacement) on both axes.
            const int dx = int(std::floor(mvx[bi] / rw + 0.5));
            const int dy = int(std::floor(mvy[bi] / rh + 0.5));
            const size_t count = size_t(cx1 - cx0) * (cy1 - cy0);
            delta.resize(count);
            float *dst = delta.data();
            for (int cy = cy0; cy < cy1; ++cy) {
                const int ny = std::clamp(cy + dy, 0, nbrU.h - 1);
                const float *u = curU.row(cy), *v = curV.row(cy);
                const float *nu = nbrU.row(ny), *nv = nbrV.row(ny);
                for (int cx = cx0; cx < cx1; ++cx) {
                    const int nx = std::clamp(cx + dx, 0, nbrU.w - 1);
                    dst[cx - cx0] = std::max(std::fabs(u[cx] - nu[nx]), std::fabs(v[cx] - nv[nx]));
                }
                dst += cx1 - cx0;
            }
            if (std::all_of(delta.begin(), delta.end(), [](float x) { return x == 0.0f; }))
                continue;
            const size_t mid = count / 2;
            std::nth_element(delta.begin(), delta.begin() + mid, delta.end());
            float median = delta[mid];
            if ((count & 1) == 0) {
                const float lower = *std::max_element(delta.begin(), delta.begin() + mid);
                median = 0.5f * (lower + median);
            }
            const float ratio = median / 0.04f;
            const float ratio2 = ratio * ratio;
            const float cconf = 1.0f / (1.0f + ratio2 * ratio2);
            conf[bi] *= cconf;
        }
    }
}

// ---------------------------------------------------------------------------
// algo=6: constrained detail transfer
// ---------------------------------------------------------------------------

static float median3(float a, float b, float c) {
    return a + b + c - std::min(std::min(a, b), c) - std::max(std::max(a, b), c);
}

static void affineMedianRow(const std::array<const Plane *, 3> &yc, int y, Plane &dst) {
    const float *a = yc[0]->row(y), *b = yc[1]->row(y), *c = yc[2]->row(y);
    float *out = dst.row(y);
    int x = 0;
#if LGCR_SIMD
    for (; x + kLanes <= dst.w; x += kLanes) {
        const auto u = hn::LoadU(df, a + x), v = hn::LoadU(df, b + x), w = hn::LoadU(df, c + x);
        const auto sum = hn::Add(hn::Add(u, v), w);
        const auto lo = hn::Min(w, hn::Min(v, u));
        const auto hi = hn::Max(w, hn::Max(v, u));
        hn::StoreU(hn::Sub(hn::Sub(sum, lo), hi), df, out + x);
    }
#endif
    for (; x < dst.w; ++x)
        out[x] = median3(a[x], b[x], c[x]);
}

#if LGCR_SIMD
void affineFixed5Simd(const Plane &cb, const Plane &cr, const std::array<const Plane *, 3> &yc, double eps,
                      double epsSig, AffineMaps &m) {
    constexpr int momentCount = 16;
    const int width = cb.w, height = cb.h;
    // Keep the moment planes on distinct cache sets even at power-of-two widths.
    const int pitch = ((width + 7) & ~7) | 8;
    std::vector<double> columns(size_t(momentCount) * pitch, 0.0);
    int currentTop = 0, currentBottom = -1;
    auto column = [&](int moment) {
        return columns.data() + size_t(moment) * pitch;
    };

    // Recompute the outgoing row from five float sources instead of storing
    // sixteen double products per sample in a five-row ring. Products of two
    // floats are exact in double. Keep the original subtract-then-add order.
    auto updateRow = [&](int y, auto remove) {
        const float *u = cb.row(y), *v = cr.row(y);
        auto update = [&](int k, int x, double value) {
            if constexpr (remove) column(k)[x] -= value;
            else column(k)[x] += value;
        };
        for (int x = 0; x < width; ++x) {
            const double a = u[x], b = v[x];
            update(0, x, a); update(1, x, a*a);
            update(2, x, b); update(3, x, b*b);
        }
        for (int k = 0; k < 3; ++k) {
            const float *guide = yc[k]->row(y);
            const int base = 4 + 4*k;
            for (int x = 0; x < width; ++x) {
                const double a = guide[x];
                update(base, x, a); update(base + 1, x, a*a);
                update(base + 2, x, a*u[x]); update(base + 3, x, a*v[x]);
            }
        }
        if constexpr (!remove) affineMedianRow(yc, y, m.degradedLuma);
    };

    auto consume = [&](int x, int y, int count, const double *sum) {
        const double inverseCount = 1.0 / count;
        const double meanU = sum[0] * inverseCount;
        const double meanV = sum[2] * inverseCount;
        const double varU = std::max(0.0, sum[1] * inverseCount - meanU * meanU);
        const double varV = std::max(0.0, sum[3] * inverseCount - meanV * meanV);
        const float rangeU = m.mxU.row(y)[x] - m.mnU.row(y)[x];
        const float rangeV = m.mxV.row(y)[x] - m.mnV.row(y)[x];
        m.rng.row(y)[x] = std::max(rangeU, rangeV);

        double qk[3], aUk[3], aVk[3];
        for (int k = 0; k < 3; ++k) {
            const int base = 4 + 4 * k;
            const double meanY = sum[base] * inverseCount;
            const double varY = std::max(
                0.0, sum[base + 1] * inverseCount - meanY * meanY);
            const double covU = sum[base + 2] * inverseCount - meanY * meanU;
            const double covV = sum[base + 3] * inverseCount - meanY * meanV;
            aUk[k] = std::clamp(covU / (varY + eps), -16.0, 16.0);
            aVk[k] = std::clamp(covV / (varY + eps), -16.0, 16.0);
            qk[k] = std::clamp((covU * covU + covV * covV) /
                                   ((varY + eps) * (varU + varV + eps)),
                               0.0, 1.0);
        }
        const double qsum = qk[0] + qk[1] + qk[2];
        const double qmax = std::max({qk[0], qk[1], qk[2]});
        const double qmin = std::min({qk[0], qk[1], qk[2]});
        m.aU.row(y)[x] = median3(float(aUk[0]), float(aUk[1]), float(aUk[2]));
        m.aV.row(y)[x] = median3(float(aVk[0]), float(aVk[1]), float(aVk[2]));
        const double stability = qmax > 1e-9 ? qmin / qmax : 0.0;
        const double chromaSignal = (varU + varV) / (varU + varV + epsSig);
        m.g.row(y)[x] = float((qsum / 3.0) * stability * chromaSignal);
    };

    auto consumeVector = [&](int x, int y, int count, const double (&sum)[momentCount][kDoubles]) {
        const DoubleVec zero = hn::Zero(dd);
        const DoubleVec one = hn::Set(dd, 1.0);
        const DoubleVec inverseCount = hn::Set(dd, 1.0 / count);
        const DoubleVec meanU = hn::Mul(hn::LoadU(dd, sum[0]), inverseCount);
        const DoubleVec meanV = hn::Mul(hn::LoadU(dd, sum[2]), inverseCount);
        const DoubleVec varU =
            hn::Max(zero, hn::Sub(hn::Mul(hn::LoadU(dd, sum[1]), inverseCount), hn::Mul(meanU, meanU)));
        const DoubleVec varV =
            hn::Max(zero, hn::Sub(hn::Mul(hn::LoadU(dd, sum[3]), inverseCount), hn::Mul(meanV, meanV)));
        const hn::Vec<decltype(dh)> rangeU =
            hn::Sub(hn::LoadU(dh, m.mxU.row(y) + x), hn::LoadU(dh, m.mnU.row(y) + x));
        const hn::Vec<decltype(dh)> rangeV =
            hn::Sub(hn::LoadU(dh, m.mxV.row(y) + x), hn::LoadU(dh, m.mnV.row(y) + x));
        hn::StoreU(hn::Max(rangeU, rangeV), dh, m.rng.row(y) + x);

        DoubleVec q[3], slopeU[3], slopeV[3];
        const DoubleVec chromaVariance = hn::Add(varU, varV);
        // Compared with the sparse case the dense pass rolls through
        // the full image height. At most 8192 column operations of
        // magnitude <=20 each add <=2^-49 absolute error. After dividing
        // five such columns by 25, each second moment differs by <4e-12
        // and each mean by <2e-12. Allow 4e-11 on (co)variances including
        // fitPatch rounding, and retain all scalar and clipped boundaries.
        const auto needed = hn::Sub(hn::Mul(chromaVariance, hn::Set(dd, .91)), hn::Set(dd, 1.e-10));
        auto candidate = hn::Gt(zero, one);
        for (int k = 0; k < 3; ++k) {
            const int base = 4 + 4 * k;
            const DoubleVec meanY = hn::Mul(hn::LoadU(dd, sum[base]), inverseCount);
            const DoubleVec varY = hn::Max(
                zero, hn::Sub(hn::Mul(hn::LoadU(dd, sum[base + 1]), inverseCount), hn::Mul(meanY, meanY)));
            const DoubleVec covU =
                hn::Sub(hn::Mul(hn::LoadU(dd, sum[base + 2]), inverseCount), hn::Mul(meanY, meanU));
            const DoubleVec covV =
                hn::Sub(hn::Mul(hn::LoadU(dd, sum[base + 3]), inverseCount), hn::Mul(meanY, meanV));
            const DoubleVec regularizedY = hn::Add(varY, hn::Set(dd, eps));
            const DoubleVec minimumSlope = hn::Set(dd, -16.0);
            const DoubleVec maximumSlope = hn::Set(dd, 16.0);
            slopeU[k] = hn::Max(minimumSlope, hn::Min(maximumSlope, hn::Div(covU, regularizedY)));
            slopeV[k] = hn::Max(minimumSlope, hn::Min(maximumSlope, hn::Div(covV, regularizedY)));
            const DoubleVec numerator = hn::Add(hn::Mul(covU, covU), hn::Mul(covV, covV));
            candidate = hn::Or(candidate, hn::Ge(numerator,
                hn::Mul(needed, hn::Add(varY, hn::Set(dd, 1.e-6)))));
            const DoubleVec denominator = hn::Mul(regularizedY, hn::Add(chromaVariance, hn::Set(dd, eps)));
            q[k] = hn::Max(zero, hn::Min(one, hn::Div(numerator, denominator)));
        }
        if (!m.possibleFit.empty() && count == 25) {
            const auto valid = hn::And(candidate, hn::Gt(chromaVariance, hn::Set(dd, 6.e-11)));
            uint8_t bits[8];
            hn::StoreMaskBits(dd, valid, bits);
            uint8_t *out = m.possibleFit.data() + size_t(y) * width + x;
            for (int i = 0; i < kDoubles; ++i) out[i] = (bits[0] >> i) & 1;
        }
        auto medianVector = [](DoubleVec a, DoubleVec b, DoubleVec c) {
            const DoubleVec minimum = hn::Min(a, hn::Min(b, c));
            const DoubleVec maximum = hn::Max(a, hn::Max(b, c));
            return hn::Sub(hn::Sub(hn::Add(a, b), minimum), hn::Sub(maximum, c));
        };
        hn::StoreU(hn::DemoteTo(dh, medianVector(slopeU[0], slopeU[1], slopeU[2])), dh, m.aU.row(y) + x);
        hn::StoreU(hn::DemoteTo(dh, medianVector(slopeV[0], slopeV[1], slopeV[2])), dh, m.aV.row(y) + x);

        const DoubleVec qsum = hn::Add(hn::Add(q[0], q[1]), q[2]);
        const DoubleVec qmax = hn::Max(q[0], hn::Max(q[1], q[2]));
        const DoubleVec qmin = hn::Min(q[0], hn::Min(q[1], q[2]));
        const DoubleVec stability =
            hn::IfThenElse(hn::Gt(qmax, hn::Set(dd, 1e-9)), hn::Div(qmin, qmax), zero);
        const DoubleVec chromaSignal = hn::Div(chromaVariance, hn::Add(chromaVariance, hn::Set(dd, epsSig)));
        const DoubleVec confidence =
            hn::Mul(hn::Mul(qsum, hn::Set(dd, 1.0 / 3.0)), hn::Mul(stability, chromaSignal));
        hn::StoreU(hn::DemoteTo(dh, confidence), dh, m.g.row(y) + x);
    };

    for (int y = 0; y < height; ++y) {
        const int top = std::max(0, y - 2);
        const int bottom = std::min(height - 1, y + 2);
        while (currentTop < top)
            updateRow(currentTop++, std::true_type{});
        while (currentBottom < bottom)
            updateRow(++currentBottom, std::false_type{});
        const int verticalCount = bottom - top + 1;

        alignas(32) double sums[momentCount][kDoubles];
        int x = 0;
        for (; x < std::min(2, width); ++x) {
            double one[momentCount]{};
            for (int sx = 0; sx <= std::min(width - 1, x + 2); ++sx)
                for (int k = 0; k < momentCount; ++k)
                    one[k] += column(k)[sx];
            consume(x, y, (std::min(width - 1, x + 2) + 1) * verticalCount, one);
        }
        for (; x + kDoubles <= width - 2; x += kDoubles) {
            for (int k = 0; k < momentCount; ++k) {
                const double *c = column(k) + x;
                DoubleVec value = hn::Add(hn::LoadU(dd, c - 2), hn::LoadU(dd, c - 1));
                value = hn::Add(value, hn::LoadU(dd, c));
                value = hn::Add(value, hn::LoadU(dd, c + 1));
                value = hn::Add(value, hn::LoadU(dd, c + 2));
                hn::StoreU(value, dd, sums[k]);
            }
            consumeVector(x, y, 5 * verticalCount, sums);
        }
        for (; x < width; ++x) {
            double one[momentCount]{};
            const int left = std::max(0, x - 2);
            const int right = std::min(width - 1, x + 2);
            for (int sx = left; sx <= right; ++sx)
                for (int k = 0; k < momentCount; ++k)
                    one[k] += column(k)[sx];
            consume(x, y, (right - left + 1) * verticalCount, one);
        }
    }
}
#endif

// Both affine paths can rule out a fit only on complete 5x5 windows.
// Their rounding bounds assume that both chroma planes and the three
// guides used by fitPatch have finite samples of magnitude at most two.
static bool boundedGuide(const Plane &plane) {
    for (int y = 0; y < plane.h; ++y) {
        const float *p = plane.row(y);
        int x = 0;
#if LGCR_SIMD
        for (; x + kLanes <= plane.w; x += kLanes)
            if (!hn::AllTrue(df, hn::Le(hn::Abs(hn::LoadU(df, p+x)), hn::Set(df, 2.f)))) return false;
#endif
        for (; x < plane.w; ++x) if (!(std::abs(p[x]) <= 2.f)) return false;
    }
    return true;
}

#if LGCR_TENSOR_GATHER
// Keep the sparse scalar order. GCC contracts the scaled raw moment
// with subtraction of the rounded product of means. Slopes are rounded
// to float before median3, unlike the dense rolling implementation.
static inline void consumeSparseBlock(const double *sums, int x, int y, int count,
                                      double eps, double epsSig, AffineMaps &m) {
    const auto zero = hn::Zero(dd), one = hn::Set(dd, 1.);
    const auto inv = hn::Set(dd, 1. / count);
    auto sum = [&](int i) { return hn::LoadU(dd, sums + i * kDoubles); };
    auto mean = [&](int i) { return hn::Mul(sum(i), inv); };
    auto cov = [&](int i, DoubleVec a, DoubleVec b) {
        return hn::MulSub(sum(i), inv, hn::Mul(a, b));
    };
    const auto u = mean(0), v = mean(2);
    const auto variance = hn::Add(hn::Max(cov(1, u, u), zero), hn::Max(cov(3, v, v), zero));
    const auto needed = hn::MulSub(hn::Set(dd, .93), variance, hn::Set(dd, 7e-11));
    auto candidate = hn::Gt(zero, one);
    DoubleVec q[3];
    hn::Vec<decltype(dh)> slopeU[3], slopeV[3];
    for (int k = 0; k < 3; ++k) {
        const int i = 4 + 4 * k;
        const auto z = mean(i), varY = hn::Max(cov(i + 1, z, z), zero);
        const auto cu = cov(i + 2, z, u), cv = cov(i + 3, z, v);
        const auto denom = hn::Add(varY, hn::Set(dd, eps));
        auto slope = [&](DoubleVec c) {
            const auto r = hn::Div(c, denom);
            return hn::DemoteTo(dh, hn::Max(hn::Set(dd, -16.), hn::Min(hn::Set(dd, 16.), r)));
        };
        slopeU[k] = slope(cu);
        slopeV[k] = slope(cv);
        const auto cov2 = hn::MulAdd(cu, cu, hn::Mul(cv, cv));
        candidate = hn::Or(candidate, hn::Ge(cov2, hn::Mul(needed, hn::Add(varY, hn::Set(dd, 1e-6)))));
        const auto ratio = hn::Div(cov2, hn::Mul(denom, hn::Add(variance, hn::Set(dd, eps))));
        q[k] = hn::Max(zero, hn::Min(one, ratio));
    }
    if (!m.possibleFit.empty()) {
        uint8_t bits[8];
        hn::StoreMaskBits(dd, hn::And(candidate, hn::Gt(variance, hn::Set(dd, 9e-11))), bits);
        auto *dst = m.possibleFit.data() + size_t(y) * m.g.w + x;
        for (int i = 0; i < kDoubles; ++i) dst[i] = count != 25 || ((bits[0] >> i) & 1);
    }
    auto median = [](const auto &a) {
        const auto total = hn::Add(hn::Add(a[0], a[1]), a[2]);
        const auto lo = hn::Min(a[2], hn::Min(a[1], a[0]));
        const auto hi = hn::Max(a[2], hn::Max(a[1], a[0]));
        return hn::Sub(hn::Sub(total, lo), hi);
    };
    hn::StoreU(median(slopeU), dh, m.aU.row(y) + x);
    hn::StoreU(median(slopeV), dh, m.aV.row(y) + x);
    const auto qmax = hn::Max(q[2], hn::Max(q[1], q[0]));
    const auto qmin = hn::Min(q[2], hn::Min(q[1], q[0]));
    const auto stable = hn::Gt(qmax, hn::Set(dd, 1e-9));
    const auto stability = hn::IfThenElseZero(stable, hn::Div(qmin, hn::IfThenElse(stable, qmax, one)));
    const auto signal = hn::Div(variance, hn::Add(variance, hn::Set(dd, epsSig)));
    const auto avg = hn::Div(hn::Add(hn::Add(q[0], q[1]), q[2]), hn::Set(dd, 3.));
    hn::StoreU(hn::DemoteTo(dh, hn::Mul(hn::Mul(avg, stability), signal)), dh, m.g.row(y) + x);
}
#endif

struct SparseAffineRows {
    static constexpr int momentCount = 16;
    struct Hull { float minU, maxU, minV, maxV; };
    std::vector<double> sums;
    std::vector<int> counts;
    std::vector<Hull> hulls;

    explicit SparseAffineRows(int width)
        : sums(size_t(width) * momentCount), counts(width), hulls(width) {}
};

void affineSparseFixed5(const Plane &cb, const Plane &cr,
                        const std::array<const Plane *, 3> &yc,
                        double eps, double epsSig, const SparseWorkset &workset,
                        AffineMaps &m, PipelineMetrics *metrics,
                        SparseAffineRows &rows, int begin, int end) {
    constexpr int momentCount = SparseAffineRows::momentCount;
    const int width = cb.w, height = cb.h;
    using Clock = std::chrono::steady_clock;
    const auto functionStart = metrics ? Clock::now() : Clock::time_point{};
    uint64_t consumeNs = 0, medianNs = 0;
    auto row = [&](int x) { return rows.sums.data() + size_t(x) * momentCount; };
    auto &counts = rows.counts;
    auto &hulls = rows.hulls;
    using Hull = SparseAffineRows::Hull;

    for (int y = begin; y < end; ++y) {
        // Share the three guide rows with the 5x5 windows below. Detail
        // interpolation still needs the median outside the active spans.
        const auto medianStart = metrics ? Clock::now() : Clock::time_point{};
        affineMedianRow(yc, y, m.degradedLuma);
        if (metrics)
            medianNs += std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - medianStart).count();

        // The workset covers both bilinear taps at every active output.
        // SIMD loads start at the first tap and can read past the end of
        // a span. Initialize only this lookahead, never the whole gap.
#if LGCR_SIMD
        for (size_t i = workset.chromaRowOffsets[y]; i < workset.chromaRowOffsets[y + 1]; ++i) {
            const int end = workset.chromaSpans[i].end;
            const int count = std::min(kLanes - 1, width - end);
            for (Plane *p : {&m.aU, &m.aV, &m.g, &m.mnU, &m.mxU, &m.mnV, &m.mxV, &m.rng})
                std::fill_n(p->row(y) + end, count, 0.f);
        }
#endif
        for (size_t spanIndex = workset.chromaRowOffsets[y];
             spanIndex < workset.chromaRowOffsets[y + 1]; ++spanIndex) {
            const SparseSpan span = workset.chromaSpans[spanIndex];
            const int top = std::max(0, y - 2);
            const int bottom = std::min(height - 1, y + 2);
            auto scalar = [&](int x) {
                auto *sum = row(x);
                std::fill_n(sum, momentCount, 0.0);
                const int left = std::max(0, x - 2);
                const int right = std::min(width - 1, x + 2);
                Hull hull{cb.row(top)[left], cb.row(top)[left],
                          cr.row(top)[left], cr.row(top)[left]};
                for (int py = top; py <= bottom; ++py) {
                    for (int px = left; px <= right; ++px) {
                        const double u = cb.row(py)[px], v = cr.row(py)[px];
                        sum[0] += u; sum[1] += u * u;
                        sum[2] += v; sum[3] += v * v;
                        hull.minU = std::min(hull.minU, float(u));
                        hull.maxU = std::max(hull.maxU, float(u));
                        hull.minV = std::min(hull.minV, float(v));
                        hull.maxV = std::max(hull.maxV, float(v));
                        for (int k = 0; k < 3; ++k) {
                            const double ly = yc[k]->row(py)[px];
                            const int base = 4 + 4 * k;
                            sum[base] += ly;
                            sum[base + 1] += ly * ly;
                            sum[base + 2] += ly * u;
                            sum[base + 3] += ly * v;
                        }
                    }
                }
                counts[x] = (right - left + 1) * (bottom - top + 1);
                hulls[x] = hull;
            };
            int x = span.begin;
            for (; x < std::min(2, span.end); ++x) scalar(x);
#if LGCR_SIMD
            // Vectorize across independent windows. Each lane still visits
            // all 25 taps in raster order, including on partially active rows.
            // On AVX2 a partial group can extend into the inactive gap in
            // private scratch. NEON keeps scalar tails for signed-zero ties.
            const int stop = kLanes == 8 ? width - 2 : std::min(span.end, width - 2);
            for (; x < span.end && x + kDoubles <= stop; x += kDoubles) {
                // Eight moment accumulators per pass fit alongside the
                // hull and inputs in the 16 AVX2 registers. Reload U/V in
                // the second pass, preserving raster order for each sum.
                auto save = [&](int first, const DoubleVec *sum) {
#if LGCR_TENSOR_GATHER
                    // Only complete groups have a private block. Keep the
                    // scalar layout for tails that extend into another span.
                    if (x + kDoubles <= span.end) {
                        for (int k = 0; k < 8; ++k)
                            hn::StoreU(sum[k], dd, row(x) + (first + k) * kDoubles);
                        return;
                    }
#endif
                    for (int k = 0; k < 8; ++k) {
                        double tmp[kDoubles];
                        hn::StoreU(sum[k], dd, tmp);
                        for (int i = 0; i < kDoubles; ++i) row(x+i)[first+k] = tmp[i];
                    }
                };
                DoubleVec sums[8];
                for (auto &z : sums) z = hn::Zero(dd);
                auto loU = hn::LoadU(dh, cb.row(top) + x - 2), hiU = loU;
                auto loV = hn::LoadU(dh, cr.row(top) + x - 2), hiV = loV;
                for (int py = top; py <= bottom; ++py) {
                    const auto *ru = cb.row(py), *rv = cr.row(py), *ry = yc[0]->row(py);
                    for (int px = x - 2; px <= x + 2; ++px) {
                        const auto uf = hn::LoadU(dh, ru + px);
                        const auto vf = hn::LoadU(dh, rv + px);
                        loU = hn::Min(uf, loU); hiU = hn::Max(uf, hiU);
                        loV = hn::Min(vf, loV); hiV = hn::Max(vf, hiV);
                        const auto u = hn::PromoteTo(dd, uf), v = hn::PromoteTo(dd, vf);
                        const auto z = hn::PromoteTo(dd, hn::LoadU(dh, ry + px));
                        sums[0] = hn::Add(sums[0], u);
                        sums[1] = hn::MulAdd(u, u, sums[1]);
                        sums[2] = hn::Add(sums[2], v);
                        sums[3] = hn::MulAdd(v, v, sums[3]);
                        sums[4] = hn::Add(sums[4], z);
                        sums[5] = hn::MulAdd(z, z, sums[5]);
                        sums[6] = hn::MulAdd(z, u, sums[6]);
                        sums[7] = hn::MulAdd(z, v, sums[7]);
                    }
                }
                save(0, sums);
#if LGCR_TENSOR_GATHER
                if (x + kDoubles <= span.end) {
                    counts[x] = 5 * (bottom - top + 1);
                    hn::StoreU(loU, dh, m.mnU.row(y) + x);
                    hn::StoreU(hiU, dh, m.mxU.row(y) + x);
                    hn::StoreU(loV, dh, m.mnV.row(y) + x);
                    hn::StoreU(hiV, dh, m.mxV.row(y) + x);
                    hn::StoreU(hn::Max(hn::Sub(hiV, loV), hn::Sub(hiU, loU)), dh, m.rng.row(y) + x);
                } else
#endif
                {
                    float a[kDoubles], b[kDoubles], c[kDoubles], e[kDoubles];
                    hn::StoreU(loU, dh, a); hn::StoreU(hiU, dh, b);
                    hn::StoreU(loV, dh, c); hn::StoreU(hiV, dh, e);
                    for (int i = 0; i < kDoubles; ++i) {
                        counts[x+i] = 5 * (bottom - top + 1);
                        hulls[x+i] = {a[i], b[i], c[i], e[i]};
                    }
                }

                for (auto &z : sums) z = hn::Zero(dd);
                for (int py = top; py <= bottom; ++py) {
                    const auto *ru = cb.row(py), *rv = cr.row(py);
                    const auto *g0 = yc[1]->row(py), *g1 = yc[2]->row(py);
                    for (int px = x - 2; px <= x + 2; ++px) {
                        const auto u = hn::PromoteTo(dd, hn::LoadU(dh, ru + px));
                        const auto v = hn::PromoteTo(dd, hn::LoadU(dh, rv + px));
                        const auto p = hn::PromoteTo(dd, hn::LoadU(dh, g0 + px));
                        const auto q = hn::PromoteTo(dd, hn::LoadU(dh, g1 + px));
                        sums[0] = hn::Add(sums[0], p);
                        sums[1] = hn::MulAdd(p, p, sums[1]);
                        sums[2] = hn::MulAdd(p, u, sums[2]);
                        sums[3] = hn::MulAdd(p, v, sums[3]);
                        sums[4] = hn::Add(sums[4], q);
                        sums[5] = hn::MulAdd(q, q, sums[5]);
                        sums[6] = hn::MulAdd(q, u, sums[6]);
                        sums[7] = hn::MulAdd(q, v, sums[7]);
                    }
                }
                save(8, sums);
            }
#endif
            for (; x < span.end; ++x) scalar(x);
        }

        const auto consumeStart = metrics ? Clock::now() : Clock::time_point{};
        for (size_t spanIndex = workset.chromaRowOffsets[y];
             spanIndex < workset.chromaRowOffsets[y + 1]; ++spanIndex) {
            const SparseSpan span = workset.chromaSpans[spanIndex];
            for (int x = span.begin; x < span.end; ++x) {
#if LGCR_TENSOR_GATHER
                if (x >= 2 && x + kDoubles <= std::min(span.end, width - 2)) {
                    consumeSparseBlock(row(x), x, y, counts[x], eps, epsSig, m);
                    x += kDoubles - 1;
                    continue;
                }
#endif
                const auto *sum = row(x);
                const double inverseCount = 1.0 / counts[x];
                const double meanU = sum[0] * inverseCount;
                const double meanV = sum[2] * inverseCount;
                const double varU = std::max(
                    0.0, sum[1] * inverseCount - meanU * meanU);
                const double varV = std::max(
                    0.0, sum[3] * inverseCount - meanV * meanV);
                const Hull hull = hulls[x];
                m.mnU.row(y)[x] = hull.minU; m.mxU.row(y)[x] = hull.maxU;
                m.mnV.row(y)[x] = hull.minV; m.mxV.row(y)[x] = hull.maxV;
                m.rng.row(y)[x] = std::max(
                    hull.maxU - hull.minU, hull.maxV - hull.minV);

                // For |input| <= 2, products are exact in double. Each of
                // the <=100 column updates has magnitude <=24. Across <=195
                // horizontal updates of magnitude <=100, removed columns
                // cancel exactly in the error sum. Only five column errors
                // remain. Thus the sum error is < 5e-12, and the differences
                // in normalized variances and covariances are < 1e-11.
                // The 0.04 error cutoff in fitPatch requires at least one
                // guide with (covU^2 + covV^2)/(varY + 1e-6) > .96*vc - 4e-11.
                // For N = covU^2 + covV^2 from the affine pass, Young's
                // inequality bounds the fit numerator by 1.01*N + 202*(1e-11)^2.
                // The relaxed cutoff also covers rounding in varY and vc.
                const double variance = varU + varV;
                const double needed = 0.93 * variance - 7e-11;
                bool candidate = counts[x] != 25;
                double q[3], slopeU[3], slopeV[3];
                for (int k = 0; k < 3; ++k) {
                    const int base = 4 + 4 * k;
                    const double meanY = sum[base] * inverseCount;
                    const double varY = std::max(
                        0.0, sum[base + 1] * inverseCount - meanY * meanY);
                    const double covU = sum[base + 2] * inverseCount - meanY * meanU;
                    const double covV = sum[base + 3] * inverseCount - meanY * meanV;
                    slopeU[k] = std::clamp(covU / (varY + eps), -16.0, 16.0);
                    slopeV[k] = std::clamp(covV / (varY + eps), -16.0, 16.0);
                    const double cov2 = covU * covU + covV * covV;
                    candidate |= cov2 >= needed * (varY + 1e-6);
                    q[k] = std::clamp(
                        cov2 /
                            ((varY + eps) * (varU + varV + eps)),
                        0.0, 1.0);
                }
                if (!m.possibleFit.empty())
                    m.possibleFit[size_t(y)*width+x] = candidate && (counts[x] != 25 || variance > 9e-11);
                m.aU.row(y)[x] = median3(
                    float(slopeU[0]), float(slopeU[1]), float(slopeU[2]));
                m.aV.row(y)[x] = median3(
                    float(slopeV[0]), float(slopeV[1]), float(slopeV[2]));
                const double qmax = std::max({q[0], q[1], q[2]});
                const double qmin = std::min({q[0], q[1], q[2]});
                const double stability = qmax > 1e-9 ? qmin / qmax : 0.0;
                const double chromaSignal =
                    (varU + varV) / (varU + varV + epsSig);
                m.g.row(y)[x] = float(
                    ((q[0] + q[1] + q[2]) / 3.0) * stability * chromaSignal);
            }
        }
        if (metrics) {
            consumeNs += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - consumeStart).count());
        }
    }
    if (metrics) {
        const uint64_t totalNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - functionStart).count());
        metrics->add(CpuProfileSlot::AffineFinalizeMedian, medianNs);
        metrics->add(CpuProfileSlot::AffineWindowMoments, totalNs - medianNs);
        metrics->add(CpuProfileSlot::AffineRolling, totalNs - medianNs - consumeNs);
        metrics->add(CpuProfileSlot::AffineConsume, consumeNs);
    }
}

static int nyquistLevels(double ratio) {
    int levels = 0;
    while (ratio > 1.5 && levels < 4) {
        ratio *= 0.5;
        ++levels;
    }
    return levels;
}

class VerticalNyquistPipeline {
public:
    VerticalNyquistPipeline(int width, int height, int levelCount, Plane &output,
                            const SparseWorkset *workset)
        : width_(width), height_(height), output_(output), workset_(workset) {
        levels_.reserve(levelCount);
        for (int pass = 0; pass < levelCount; ++pass) {
            const int step = 1 << pass;
            levels_.emplace_back(width, std::min(height, 2 * step + 1), step);
        }
    }

    // With radius s, input y completes the window for output y-s.
    // Its oldest tap is y-2*s, so writing y into a ring of 2*s+1 rows
    // before commit cannot overwrite a sample still in use.
    // Shorter images fit in the ring without wrapping.
    float *inputRow(int y) {
        if (levels_.empty()) return output_.row(y);
        auto &ring = levels_.front().ring;
        return ring.row(y % ring.h);
    }

    void commit(int y) {
        if (!levels_.empty()) pushLevel(0, y, nullptr);
    }

    void finish() {
        for (size_t level = 0; level < levels_.size(); ++level) {
            Level &state = levels_[level];
            while (state.emitted < height_)
                emit(level, state.emitted++);
        }
    }

private:
    struct Level {
        Level(int width, int ringRows, int step_)
            : ring(width, ringRows), scratch(width, 1), step(step_) {}

        Plane ring;
        Plane scratch;
        int step = 0;
        int received = 0;
        int emitted = 0;
    };

    void pushLevel(size_t level, int y, const float *row) {
        Level &state = levels_[level];
        if (row) std::copy_n(row, width_, state.ring.row(y % state.ring.h));
        state.received = y + 1;
        while (state.emitted + state.step < state.received)
            emit(level, state.emitted++);
    }

    void emit(size_t level, int y) {
        Level &state = levels_[level];
        const int topY = std::max(0, y - state.step);
        const int bottomY = std::min(height_ - 1, y + state.step);
        const float *top = state.ring.row(topY % state.ring.h);
        const float *middle = state.ring.row(y % state.ring.h);
        const float *bottom = state.ring.row(bottomY % state.ring.h);
        const bool final = level + 1 == levels_.size();
        float *target = final ? output_.row(y) : state.scratch.row(0);
        const auto extent = final && workset_
            ? workset_->detailExtent(y, y + 1, NativeBackend::lanes)
            : SparseSpan{0, width_};
        int x = extent.begin;
#if LGCR_SIMD
        const FloatVec quarter = hn::Set(df, 0.25f);
        const FloatVec half = hn::Set(df, 0.5f);
        for (; x + kLanes <= extent.end; x += kLanes) {
            const FloatVec upper = hn::Mul(quarter, hn::LoadU(df, top + x));
            const FloatVec center = hn::Mul(half, hn::LoadU(df, middle + x));
            const FloatVec lower = hn::Mul(quarter, hn::LoadU(df, bottom + x));
            hn::StoreU(hn::Add(hn::Add(upper, center), lower), df, target + x);
        }
#endif
        for (; x < extent.end; ++x)
            target[x] = 0.25f * top[x] + 0.5f * middle[x] + 0.25f * bottom[x];
        if (level + 1 < levels_.size())
            pushLevel(level + 1, y, target);
    }

    int width_ = 0;
    int height_ = 0;
    Plane &output_;
    const SparseWorkset *workset_;
    std::vector<Level> levels_;
};

struct DetailRowPipeline {
    DetailRowPipeline(const Plane &source, double rw, double rh, Plane &output, bool profile,
                      const SparseWorkset *workset)
        : y(source), xLevels(nyquistLevels(rw)), horizontal0(xLevels ? source.w : 0, 1),
          horizontal1(xLevels > 1 ? source.w : 0, 1),
          vertical(source.w, source.h, nyquistLevels(rh), output, workset), profile(profile) {}

    static void consume(void *opaque, int py, const float *reconstructed) {
        static_cast<DetailRowPipeline *>(opaque)->consume(py, reconstructed);
    }

    void consume(int py, const float *reconstructed) {
        float *staged = vertical.inputRow(py);
        float *detail = xLevels ? horizontal0.row(0) : staged;
        const float *source = y.row(py);
        int px = 0;
#if LGCR_SIMD
        for (; px + kLanes <= y.w; px += kLanes)
            hn::StoreU(hn::Sub(hn::LoadU(df, source + px), hn::LoadU(df, reconstructed + px)), df,
                       detail + px);
#endif
        for (; px < y.w; ++px)
            detail[px] = source[px] - reconstructed[px];

        const auto nyquistStart = profile ? Clock::now() : Clock::time_point{};
        for (int pass = 0; pass < xLevels; ++pass) {
            const int step = 1 << pass;
            const float *current = horizontal0.row(0);
            float *next = pass + 1 == xLevels ? staged : horizontal1.row(0);
            int x = 0;
            for (; x < std::min(step, y.w); ++x)
                next[x] = 0.25f * current[std::max(0, x - step)] +
                          0.5f * current[x] +
                          0.25f * current[std::min(y.w - 1, x + step)];
#if LGCR_SIMD
            const FloatVec quarter = hn::Set(df, 0.25f);
            const FloatVec half = hn::Set(df, 0.5f);
            for (; x + kLanes <= y.w - step; x += kLanes) {
                const FloatVec left = hn::Mul(quarter, hn::LoadU(df, current + x - step));
                const FloatVec center = hn::Mul(half, hn::LoadU(df, current + x));
                const FloatVec right = hn::Mul(quarter, hn::LoadU(df, current + x + step));
                hn::StoreU(hn::Add(hn::Add(left, center), right), df, next + x);
            }
#endif
            for (; x < y.w; ++x)
                next[x] = 0.25f * current[std::max(0, x - step)] +
                          0.5f * current[x] +
                          0.25f * current[std::min(y.w - 1, x + step)];
            if (pass + 1 < xLevels) horizontal0.swapOwnedStorage(horizontal1);
        }
        vertical.commit(py);
        if (profile) nyquistNs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - nyquistStart).count());
    }

    void finish() {
        const auto start = profile ? Clock::now() : Clock::time_point{};
        vertical.finish();
        if (profile) nyquistNs += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
    }

    using Clock = std::chrono::steady_clock;
    const Plane &y;
    int xLevels = 0;
    Plane horizontal0;
    Plane horizontal1;
    VerticalNyquistPipeline vertical;
    bool profile;
    uint64_t nyquistNs = 0;
};

static Plane suppressSourceNyquist(Plane cur, double rw, double rh) {
    const int xLevels = nyquistLevels(rw);
    const int yLevels = nyquistLevels(rh);
    if (xLevels == 0 && yLevels == 0)
        return cur;

    Plane next(cur.w, cur.h);
    for (int pass = 0; pass < xLevels; ++pass) {
        const int step = 1 << pass;
        for (int y = 0; y < cur.h; ++y) {
            int x = 0;
            for (; x < std::min(step, cur.w); ++x)
                next.at(x, y) = 0.25f * cur.at(x - step, y) + 0.5f * cur.at(x, y)
                              + 0.25f * cur.at(x + step, y);
#if LGCR_SIMD
            const FloatVec quarter = hn::Set(df, 0.25f);
            const FloatVec half = hn::Set(df, 0.5f);
            const float *source = cur.row(y);
            float *target = next.row(y);
            for (; x + kLanes <= cur.w - step; x += kLanes) {
                const FloatVec left = hn::Mul(quarter, hn::LoadU(df, source + x - step));
                const FloatVec center = hn::Mul(half, hn::LoadU(df, source + x));
                const FloatVec right = hn::Mul(quarter, hn::LoadU(df, source + x + step));
                hn::StoreU(hn::Add(hn::Add(left, center), right), df, target + x);
            }
#endif
            for (; x < cur.w; ++x)
                next.at(x, y) = 0.25f * cur.at(x - step, y) + 0.5f * cur.at(x, y)
                              + 0.25f * cur.at(x + step, y);
        }
        cur.swapOwnedStorage(next);
    }
    for (int pass = 0; pass < yLevels; ++pass) {
        const int step = 1 << pass;
        for (int y = 0; y < cur.h; ++y) {
            const float *top = cur.row(std::max(0, y - step));
            const float *middle = cur.row(y);
            const float *bottom = cur.row(std::min(cur.h - 1, y + step));
            float *target = next.row(y);
            int x = 0;
#if LGCR_SIMD
            const FloatVec quarter = hn::Set(df, 0.25f);
            const FloatVec half = hn::Set(df, 0.5f);
            for (; x + kLanes <= cur.w; x += kLanes) {
                const FloatVec upper = hn::Mul(quarter, hn::LoadU(df, top + x));
                const FloatVec center = hn::Mul(half, hn::LoadU(df, middle + x));
                const FloatVec lower = hn::Mul(quarter, hn::LoadU(df, bottom + x));
                hn::StoreU(hn::Add(hn::Add(upper, center), lower), df, target + x);
            }
#endif
            for (; x < cur.w; ++x)
                target[x] = 0.25f * top[x] + 0.5f * middle[x] + 0.25f * bottom[x];
        }
        cur.swapOwnedStorage(next);
    }
    return cur;
}

static Plane resampleDetailToOutput(Plane src, const LGCRData &d) {
    if (src.w == d.outW && src.h == d.outH)
        return src;
    Plane out(d.outW, d.outH);
    if (d.radial) {
        resampleRadial(src, out, d);
    } else {
        const auto th = cachedWeights(&d, src.w, d.outW, 0.0);
        const auto tv = cachedWeights(&d, src.h, d.outH, 0.0);
        Plane tmp(d.outW, src.h);
        resampleH(src, tmp, *th);
        resampleV(tmp, out, *tv);
    }
    return out;
}

AffineMaps buildAffineMaps(const LGCRData *d, const Plane &y, const Plane &cb,
                           const Plane &cr, int cw, int ch, double rw, double rh,
                           PipelineMetrics *metrics, const GuideMaps *guideMaps,
                           const SparseWorkset *workset,
                           FrameScratchAllocator *scratch) {
    AffineMaps m;
    m.aU = scratchPlane(scratch, cw, ch);
    m.aV = scratchPlane(scratch, cw, ch);
    m.g = scratchPlane(scratch, cw, ch);
    m.mnU = scratchPlane(scratch, cw, ch);
    m.mxU = scratchPlane(scratch, cw, ch);
    m.mnV = scratchPlane(scratch, cw, ch);
    m.mxV = scratchPlane(scratch, cw, ch);
    m.rng = scratchPlane(scratch, cw, ch);

    const double eps = d->reg * d->reg;
    const double epsSig = (0.25 * d->sigma) * (0.25 * d->sigma);
    // Candidate encoder degradations (unknown D: accept only stable conclusions).
    // buildGuideMaps already produced the exact box candidate for this geometry.
    const bool haveBox = guideMaps && guideMaps->lc.w == cw && guideMaps->lc.h == ch;
    const bool sparseRoi = workset && workset->chromaWidth == cw &&
        workset->chromaHeight == ch && !workset->chromaDenseFallback();
    const bool prune = d->usesCompetingModels() && d->soft && d->fallback;
    // P8/P16 conversion bounds Y to [0,1] and UV to [-0.5,0.5].
    // At 2:1 the box and triangle are convex, and the B=0, C=0.6
    // cubic has tap L1 norm < 1.23 per axis at all six sitings.
    // Thus 1.23^2 < 2 and we can skip five full-plane scans.
    const auto *fmt = d->viIn ? &d->viIn->format : nullptr;
    const bool bounded420 = fmt && fmt->sampleType == stInteger &&
        fmt->bitsPerSample == 8 * fmt->bytesPerSample && d->area &&
        rw == 2 && rh == 2 && y.w == 2LL * cw && y.h == 2LL * ch;
    m.degradedLuma = scratchPlane(scratch, cw, ch);
    if (sparseRoi && haveBox && prune && bounded420) {
        m.possibleFit.resize(size_t(cw) * ch);
        SparseAffineRows rows(cw);
        int next = 0;
        auto consume = [&](const std::array<Plane, 2> &pair, int ready) {
            // A 5x5 window needs two more rows unless clipped at the bottom.
            const int end = ready == ch ? ch : ready - 2;
            const std::array<const Plane *, 3> guides{{&guideMaps->lc, &pair[0], &pair[1]}};
            affineSparseFixed5(cb, cr, guides, eps, epsSig, *workset, m, metrics, rows, next, end);
            next = end;
        };
        m.guides = buildYcFiltered420Pair(
            d, y, cw, ch, d->shiftX, d->shiftY, metrics, scratch, consume);
        return m;
    }

    std::array<Plane, 3> ownedCandidates;
    std::array<Plane, 2> temporary;
    auto &filteredCandidates = d->usesCompetingModels() ? m.guides : temporary;
    std::array<const Plane *, 3> yc{};
    if (haveBox) {
        filteredCandidates = buildYcFilteredMaps(
            d, y, cw, ch, rw, rh, d->shiftX, d->shiftY, metrics, scratch);
        yc = {{&guideMaps->lc, &filteredCandidates[0], &filteredCandidates[1]}};
    } else {
        ownedCandidates = buildYcMaps(
            d, y, cw, ch, rw, rh, d->shiftX, d->shiftY, metrics);
        yc = {{&ownedCandidates[0], &ownedCandidates[1], &ownedCandidates[2]}};
    }
    auto canPrune = [&] {
        return prune && (bounded420 || (boundedGuide(cb) && boundedGuide(cr) &&
            boundedGuide(*yc[0]) && boundedGuide(*yc[1]) && boundedGuide(*yc[2])));
    };
    if (sparseRoi) {
        if (canPrune())
            m.possibleFit.resize(size_t(cw) * ch);
        SparseAffineRows rows(cw);
        affineSparseFixed5(cb, cr, yc, eps, epsSig, *workset, m, metrics, rows, 0, ch);
        return m;
    }
    const int r = 2;
#if LGCR_SIMD
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineMinMaxPair);
        minMax5Pair<NativeBackend>(cb, cr, m.mnU, m.mxU, m.mnV, m.mxV);
    }
#else
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineMinMaxU);
        slidingMinMax(cb, r, m.mnU, m.mxU);
    }
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineMinMaxV);
        slidingMinMax(cr, r, m.mnV, m.mxV);
    }
#endif
    // U/V moments and all three degradation candidates share one rolling
    // window traversal. Working storage is O(width), not O(frame size).
    bool specialized = false;
#if LGCR_SIMD
    if (cw >= 8) {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineWindowMoments);
        if (ch <= 4096 && canPrune())
            m.possibleFit.assign(size_t(cw) * ch, 1);
        affineFixed5Simd(cb, cr, yc, eps, epsSig, m);
        specialized = true;
    }
#endif
    if (!specialized) {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineWindowMoments);
        forEachWindowSum<16>(cw, ch, r,
        [&](int x, int py, std::array<double, 16> &values) {
            const double u = cb.row(py)[x], v = cr.row(py)[x];
            values[0] = u; values[1] = u * u;
            values[2] = v; values[3] = v * v;
            for (int k = 0; k < 3; ++k) {
                const double ly = yc[k]->row(py)[x];
                const int base = 4 + 4 * k;
                values[base] = ly;
                values[base + 1] = ly * ly;
                values[base + 2] = ly * u;
                values[base + 3] = ly * v;
            }
        },
        [&](int cx, int cy, int n, const std::array<double, 16> &sum) {
            const double meanU = sum[0] / n, meanV = sum[2] / n;
            const double varU = std::max(0.0, sum[1] / n - meanU * meanU);
            const double varV = std::max(0.0, sum[3] / n - meanV * meanV);
            const float rangeU = m.mxU.row(cy)[cx] - m.mnU.row(cy)[cx];
            const float rangeV = m.mxV.row(cy)[cx] - m.mnV.row(cy)[cx];
            m.rng.row(cy)[cx] = std::max(rangeU, rangeV);

            double qk[3], aUk[3], aVk[3];
            for (int k = 0; k < 3; ++k) {
                const int base = 4 + 4 * k;
                const double meanY = sum[base] / n;
                const double varY = std::max(
                    0.0, sum[base + 1] / n - meanY * meanY);
                const double covU = sum[base + 2] / n - meanY * meanU;
                const double covV = sum[base + 3] / n - meanY * meanV;
                aUk[k] = std::clamp(covU / (varY + eps), -16.0, 16.0);
                aVk[k] = std::clamp(covV / (varY + eps), -16.0, 16.0);
                qk[k] = std::clamp((covU * covU + covV * covV) /
                                       ((varY + eps) * (varU + varV + eps)),
                                   0.0, 1.0);
            }
            const double qsum = qk[0] + qk[1] + qk[2];
            const double qmax = std::max({qk[0], qk[1], qk[2]});
            const double qmin = std::min({qk[0], qk[1], qk[2]});
            m.aU.row(cy)[cx] = median3(float(aUk[0]), float(aUk[1]), float(aUk[2]));
            m.aV.row(cy)[cx] = median3(float(aVk[0]), float(aVk[1]), float(aVk[2]));
            const double qMean = qsum / 3.0;
            const double stability = qmax > 1e-9 ? qmin / qmax : 0.0;
            const double chromaSignal = (varU + varV) / (varU + varV + epsSig);
            m.g.row(cy)[cx] = float(qMean * stability * chromaSignal);
            });
    }
    // Build a kernel-independent matched guide by taking the per-sample median
    // of the candidate degradations. q/stability decide whether to trust the
    // resulting correction, but do not choose its direction or base signal.
    if (!specialized) {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineFinalizeMedian);
        for (int cy = 0; cy < ch; ++cy)
            affineMedianRow(yc, cy, m.degradedLuma);
    }
    return m;
}

void buildDetailMap(const LGCRData *d, const Plane &y, int cw, int ch,
                    double rw, double rh, AffineMaps &m,
                    PipelineMetrics *metrics, FrameScratchAllocator *scratch,
                    const SparseWorkset *workset) {
    if (!d->radial && d->outW == y.w && d->outH == y.h) {
        const auto start = std::chrono::steady_clock::now();
        m.detail = scratchPlane(scratch, y.w, y.h);
        LGCRData sourceD = *d;
        sourceD.outW = y.w;
        sourceD.outH = y.h;
        // Only trim where bounded luma and unit Nyquist steps give a
        // fixed halo for the subsequent tangent filter.
        const bool trim = workset && workset->outputWidth == y.w && workset->outputHeight == y.h &&
            !workset->outputDenseFallback() &&
            d->viIn && d->viIn->format.sampleType == stInteger && d->stretch <= 2. &&
            rw == 2. && rh == 2. && y.w <= (1 << 23) && y.h <= (1 << 23);
        DetailRowPipeline pipeline(y, rw, rh, m.detail, metrics != nullptr, trim ? workset : nullptr);
        plainPlaneRows(&sourceD, m.degradedLuma, y.w, y.h, cw, ch,
                       DetailRowPipeline::consume, &pipeline, trim ? workset : nullptr);
        m.degradedLuma.clear();
        pipeline.finish();
        if (metrics) {
            const uint64_t totalNs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count());
            metrics->add(CpuProfileSlot::DetailNyquist, pipeline.nyquistNs);
            metrics->add(CpuProfileSlot::DetailReconstruct,
                         totalNs > pipeline.nyquistNs
                             ? totalNs - pipeline.nyquistNs : 0);
        }
        return;
    }

    // Reconstruct matched luma to the SOURCE luma grid first. The unobservable
    // frequency locations are defined on this grid and must not move when the
    // user requests a different output size.
    LGCRData sourceD = *d;
    sourceD.outW = y.w;
    sourceD.outH = y.h;
    Plane sourceDetail(y.w, y.h);
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::DetailReconstruct);
        plainPlane(&sourceD, m.degradedLuma, y.w, y.h, cw, ch, sourceDetail);
        for (int py = 0; py < y.h; ++py) {
            int px = 0;
#if LGCR_SIMD
            for (; px + kLanes <= y.w; px += kLanes)
                hn::StoreU(hn::Sub(hn::LoadU(df, y.row(py) + px), hn::LoadU(df, sourceDetail.row(py) + px)),
                           df, sourceDetail.row(py) + px);
#endif
            for (; px < y.w; ++px)
                sourceDetail.row(py)[px] = y.row(py)[px] - sourceDetail.row(py)[px];
        }
    }
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::DetailNyquist);
        sourceDetail = suppressSourceNyquist(std::move(sourceDetail), rw, rh);
    }
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::DetailReconstruct);
        m.detail = resampleDetailToOutput(std::move(sourceDetail), *d);
    }
    m.degradedLuma.clear();
}

#if LGCR_TENSOR_GATHER
// Sample neighboring tangent endpoints with paired loads in the
// interior and individual corner gathers for clipped footprints.
static FloatVec tangentDetail(const GuideMaps &gm, const Plane &dl,
                              int x, int y, float stretch, int tensorY) {
    const auto jxx = hn::LoadU(df, gm.jxx.row(tensorY) + x);
    const auto jxy = hn::LoadU(df, gm.jxy.row(tensorY) + x);
    const auto jyy = hn::LoadU(df, gm.jyy.row(tensorY) + x);
    const auto normal = tensorNormalVec(jxx, jxy, jyy);
    const auto nx = normal.nx, ny = normal.ny;
    const auto coherence = normal.coherence;
    const auto one = hn::Set(df, 1.f);
    const auto scale = hn::MulAdd(hn::Set(df, stretch), coherence, one);
    const auto ox = hn::Iota(df, float(x)), oy = hn::Set(df, float(y));
    auto sample = [&](FloatVec px, FloatVec py) __attribute__((always_inline)) {
        const auto ix = hn::Floor(px), iy = hn::Floor(py);
        const auto fx = hn::Sub(px, ix), fy = hn::Sub(py, iy);
        auto clip = [](IndexVec i, int n) {
            return hn::Max(hn::Zero(di), hn::Min(i, hn::Set(di, n - 1)));
        };
        const auto dx = hn::ConvertTo(di, ix), dy = hn::ConvertTo(di, iy);
        const float *src = dl.row(0);
        // Interior samples use one index vector for both rows and both
        // columns. At clipped edges keep the individual corner indices.
        const hn::RebindToUnsigned<decltype(di)> du;
        const auto insideX = hn::Lt(hn::BitCast(du, dx), hn::Set(du, unsigned(dl.w - 1)));
        const auto insideY = hn::Lt(hn::BitCast(du, dy), hn::Set(du, unsigned(dl.h - 1)));
        if (hn::AllTrue(du, hn::And(insideX, insideY))) {
            int32_t index[kLanes];
            hn::StoreU(hn::Add(hn::Mul(dy, hn::Set(di, dl.stride)), dx), di, index);
            auto line = [&](const float *base, FloatVec &left, FloatVec &right)
                __attribute__((always_inline)) {
                const auto lo = loadTensorPairs(df, base, index);
                const auto hi = loadTensorPairs(df, base, index + 2);
                left = tensorPairOrder(hn::ConcatEven(df, hi, lo));
                right = tensorPairOrder(hn::ConcatOdd(df, hi, lo));
            };
            FloatVec a, b, c, d;
            line(src, a, b);
            line(src + dl.stride, c, d);
            return bilinearVec(a, b, c, d, fx, fy);
        }
        const auto y0 = hn::Mul(clip(dy, dl.h), hn::Set(di, dl.stride));
        const auto y1 = hn::Mul(clip(hn::Add(dy, hn::Set(di, 1)), dl.h), hn::Set(di, dl.stride));
        const auto x0 = clip(dx, dl.w), x1 = clip(hn::Add(dx, hn::Set(di, 1)), dl.w);
        const auto a = hn::GatherIndex(df, src, hn::Add(y0, x0));
        const auto b = hn::GatherIndex(df, src, hn::Add(y0, x1));
        const auto c = hn::GatherIndex(df, src, hn::Add(y1, x0));
        const auto d = hn::GatherIndex(df, src, hn::Add(y1, x1));
        return bilinearVec(a, b, c, d, fx, fy);
    };
    const auto pos = sample(hn::NegMulAdd(ny, scale, ox), hn::MulAdd(nx, scale, oy));
    const auto neg = sample(hn::MulAdd(ny, scale, ox), hn::NegMulAdd(nx, scale, oy));
    const auto center = hn::LoadU(df, dl.row(y) + x);
    const auto quarter = hn::Set(df, .25f);
    const auto partial = hn::MulAdd(pos, quarter, hn::Mul(center, hn::Set(df, .5f)));
    const auto filtered = hn::MulAdd(neg, quarter, partial);
    return hn::MulAdd(hn::Sub(filtered, center), coherence, center);
}
#endif

template <class Backend>
void detailTransferImpl(const LGCRData *d, Plane &outU, Plane &outV,
                        const AffineMaps &af, const GuideMaps &gm,
                        const ChromaAxis &ax, const ChromaAxis &ay,
                        const uint8_t *mask, int maskW, int maskH,
                        const SparseWorkset *workset, PipelineMetrics *metrics,
                        const Plane *cb, const Plane *cr, const Plane *tensorSource) {
    [[maybe_unused]] constexpr int lanes = Backend::lanes;
    const int ow = outU.w, oh = outU.h;
    assert(!tensorSource || (tensorSource->w == ow && tensorSource->h == oh));
    const Plane &dl = af.detail;
    const BilinAxis &bcx = ax.chromaBilin;
    const BilinAxis &bcy = ay.chromaBilin;
    const BilinAxis &blx = ax.lumaBilin;
    const BilinAxis &bly = ay.lumaBilin;
    const bool useMs = d->ms > 0.0 && gm.ms.w > 0;
    const float msStrength = float(d->ms);
    const float qStrength = float(d->qgate);
    const float strength = float(d->strength);
    const float ar = float(std::max(0.0, d->arMargin));
    const bool clampHull = d->arMargin >= 0.0;

    const bool sharedWorkset = workset && workset->outputWidth == ow &&
        workset->outputHeight == oh;
    const bool directTensor = tensorSource || (gm.jxx.w == ow && gm.jxx.h == oh);
    const bool directMask = mask && maskW == ow && maskH == oh;
    std::vector<int> maskX;
    if (mask && !directMask && !sharedWorkset) {
        maskX.resize(ow);
        for (int ox = 0; ox < ow; ++ox)
            maskX[ox] = std::min(maskW - 1, int(int64_t(ox) * maskW / ow));
    }

#if LGCR_TENSOR_GATHER
    // Validate the two consecutive parity streams across phase-block
    // boundaries as well as within each block. Fractions are loaded as-is.
    const auto &phaseX = bcx.phase2x;
    // Use the scalar coordinate guard for extreme tangent displacements.
    const bool gather = directTensor &&
                        ow <= (1 << 23) && oh <= (1 << 23) && d->stretch < (1 << 28) &&
                        int64_t(dl.stride) * oh <= INT32_MAX;
    bool paired = phaseX.enabled && gather;
    for (int x = phaseX.simdBegin + 2; paired && x < phaseX.simdEnd; ++x)
        paired = bcx.i0[x] == bcx.i0[x-2] + 1;
#endif
    TensorRows rows;
    GuideMaps band;
    const GuideMaps &tensors = tensorSource ? band : gm;
    auto processRow = [&](int oy) {
        if (sharedWorkset && workset->outputRowOffsets[oy] == workset->outputRowOffsets[oy + 1])
            return;
        // Only tensor indices are relative to the band. Tangent samples
        // still use full-frame coordinates and can cross either band edge.
        const int first = tensorSource
            ? rows.prepare(*tensorSource, band, bly.i0[oy], metrics, sharedWorkset ? workset : nullptr) : 0;
        float *ru = outU.row(oy);
        float *rv = outV.row(oy);
        const int cyi = bcy.i0[oy], lyi = bly.i0[oy] - first;
        const float cyf = bcy.f[oy], lyf = bly.f[oy];
        const uint8_t *maskRow = nullptr;
        if (mask && !sharedWorkset) {
            const int my = directMask ? oy
                : std::min(maskH - 1, int(int64_t(oy) * maskH / oh));
            maskRow = mask + size_t(my) * maskW;
        }
        // At matching resolution even the last row and column are exact
        // grid points. Interpolating there as a + (b - a) can erase a
        // weak tensor next to a sharp edge and rotate the tangent.
        auto detailAt = [&](int ox) {
            auto tensor = [&](const Plane &p) {
                return directTensor ? p.row(oy - first)[ox]
                    : bilinearFast(p, blx.i0[ox], blx.f[ox], lyi, lyf);
            };
            const float jxx = tensor(tensors.jxx), jxy = tensor(tensors.jxy), jyy = tensor(tensors.jyy);
            const TensorDirection direction = principalTensorDirection(jxx, jxy, jyy);
            const float coherence = direction.coherence;
            const float tx = -direction.ny, ty = direction.nx;
            // Reduce detail along the edge tangent before adding it to chroma.
            const float dc = dl.row(oy)[ox];
            const float s = 1.0f + float(d->stretch) * coherence;
#ifdef FP_FAST_FMAF
            // Match the fused coordinates in tangentDetail. Otherwise a change
            // to the bounds check in bilinear can change compiler contraction.
            const float dtp = bilinear(dl, std::fma(tx, s, float(ox)), std::fma(ty, s, float(oy)));
            const float dtm = bilinear(dl, std::fma(-tx, s, float(ox)), std::fma(-ty, s, float(oy)));
#else
            const float dtp = bilinear(dl, ox + tx * s, oy + ty * s);
            const float dtm = bilinear(dl, ox - tx * s, oy - ty * s);
#endif
            const float dt = 0.25f * dtp + 0.5f * dc + 0.25f * dtm;
            return dc + (dt - dc) * coherence;
        };
        auto processPixel = [&](int ox) {
            if (maskRow && maskRow[directMask ? ox : maskX[ox]] == 0)
                return;
            const float det = detailAt(ox);
            const int cxi = bcx.i0[ox];
            const float cxf = bcx.f[ox];
            const float q = bilinearFast(af.g, cxi, cxf, cyi, cyf);
            float g = (1.0f - qStrength * (1.0f - q)) * strength;
            if (useMs) {
                const float ms = bilinearFast(gm.ms, cxi, cxf, cyi, cyf);
                g *= 1.0f - msStrength * (1.0f - ms);
            }
            const float au = bilinearFast(af.aU, cxi, cxf, cyi, cyf);
            const float av = bilinearFast(af.aV, cxi, cxf, cyi, cyf);
            // magnitude cap: correction may not exceed half the local chroma range
            const float cap = 0.5f * bilinearFast(af.rng, cxi, cxf, cyi, cyf);
            float cu = std::clamp(g * au * det, -cap, cap);
            float cv = std::clamp(g * av * det, -cap, cap);
            float ou = ru[ox] + cu;
            float ov = rv[ox] + cv;
            if (clampHull) {
                const float baseU = ru[ox], baseV = rv[ox];
                const float loU = std::min(baseU, bilinearFast(af.mnU, cxi, cxf, cyi, cyf) - ar);
                const float hiU = std::max(baseU, bilinearFast(af.mxU, cxi, cxf, cyi, cyf) + ar);
                const float loV = std::min(baseV, bilinearFast(af.mnV, cxi, cxf, cyi, cyf) - ar);
                const float hiV = std::max(baseV, bilinearFast(af.mxV, cxi, cxf, cyi, cyf) + ar);
                ou = std::clamp(ou, loU, hiU);
                ov = std::clamp(ov, loV, hiV);
            }
            ru[ox] = ou;
            rv[ox] = ov;
        };
        auto processSpan = [&](int ox, int end) {
#if LGCR_SIMD
            // The same two source rows and lane indices serve all nine
            // chroma maps. Only the tangent samples need arbitrary offsets.
            const auto &phase = bcx.phase2x;
            if (!maskRow && phase.enabled && af.g.h > 1) {
                for (; ox < std::min(end, phase.simdBegin); ++ox) processPixel(ox);
                const auto one = hn::Set(df, 1.f);
                const auto fy = hn::Set(df, cyf);
                const auto margin = hn::Set(df, ar);
#if LGCR_TENSOR_GATHER
                // Two contiguous output vectors correspond to one
                // vector of even and one of odd chroma samples. Interleave
                // only the final UV writes instead of shuffling nine maps.
                if (paired && oy + 1 < oh) {
                    const int stop = std::min({end, phase.simdEnd, ow-1});
                    for (; ox + 2*lanes <= stop; ox += 2*lanes) {
                        if (bcx.i0[ox+lanes] + lanes > af.g.w) break;
                        const auto a = tangentDetail(tensors, dl, ox, oy, float(d->stretch), oy - first);
                        const auto b = tangentDetail(tensors, dl, ox+lanes, oy, float(d->stretch), oy - first);
                        const auto even = hn::ConcatEven(df, b, a);
                        const auto odd = hn::ConcatOdd(df, b, a);
                        FloatVec fx0, fx1;
                        hn::LoadInterleaved2(df, bcx.f.data() + ox, fx0, fx1);
                        auto sample = [&](const Plane &p, int parity) __attribute__((always_inline)) {
                            const int base = bcx.i0[ox + parity];
                            const float *t = p.row(cyi) + base, *u = p.row(cyi+1) + base;
                            return bilinearVec(hn::LoadU(df,t), hn::LoadU(df,t+1),
                                               hn::LoadU(df,u), hn::LoadU(df,u+1),
                                               parity ? fx1 : fx0, fy);
                        };
                        auto gain = [&](int parity) __attribute__((always_inline)) {
                            const auto q = hn::NegMulAdd(hn::Set(df, qStrength),
                                                         hn::Sub(one, sample(af.g, parity)), one);
                            auto g = hn::Mul(q, hn::Set(df, strength));
                            if (useMs) g = hn::Mul(g, hn::NegMulAdd(hn::Set(df, msStrength),
                                                      hn::Sub(one, sample(gm.ms, parity)), one));
                            return g;
                        };
                        const auto g0 = gain(0), g1 = gain(1);
                        const auto c0 = hn::Mul(hn::Set(df,.5f), sample(af.rng,0));
                        const auto c1 = hn::Mul(hn::Set(df,.5f), sample(af.rng,1));
                        auto write = [&](float *out, const Plane &slope, const Plane &lo, const Plane &hi)
                            __attribute__((always_inline)) {
                            FloatVec u, v;
                            hn::LoadInterleaved2(df, out + ox, u, v);
                            auto channel = [&](int parity, FloatVec original, FloatVec g, FloatVec det,
                                               FloatVec cap) __attribute__((always_inline)) {
                                const auto delta = hn::Mul(hn::Mul(g, sample(slope, parity)), det);
                                auto z = hn::Add(original, hn::Min(cap, hn::Max(hn::Neg(cap), delta)));
                                if (clampHull) {
                                    const auto lower = hn::Min(hn::Sub(sample(lo, parity), margin), original);
                                    const auto upper = hn::Max(hn::Add(sample(hi, parity), margin), original);
                                    z = hn::Min(upper, hn::Max(lower, z));
                                }
                                return z;
                            };
                            hn::StoreInterleaved2(channel(0,u,g0,even,c0), channel(1,v,g1,odd,c1), df, out+ox);
                        };
                        write(ru, af.aU, af.mnU, af.mxU);
                        write(rv, af.aV, af.mnV, af.mxV);
                    }
                }
#endif
                // A short span can use a complete source vector too. Mask
                // only its final stores, leaving neighboring output untouched.
                for (; ox < end && ox + lanes <= phase.simdEnd; ox += lanes) {
#if !LGCR_TENSOR_GATHER
                    if (ox + lanes > end) break;
#endif
                    const int base = bcx.i0[ox];
                    // Sparse spans may start partway through a phase block.
                    if (base + lanes > af.g.w || bcx.i0[ox + lanes - 1] + 1 >= base + lanes)
                        break;
                    const auto left = hn::Sub(hn::LoadU(di, bcx.i0.data() + ox), hn::Set(di, base));
                    const auto right = hn::Add(left, hn::Set(di, 1));
                    const auto fx = hn::LoadU(df, bcx.f.data() + ox);
                    auto sample = [&](const Plane &p)
#if LGCR_TENSOR_GATHER
                        __attribute__((always_inline))
#endif
                    {
                        const auto top = hn::LoadU(df, p.row(cyi) + base);
                        const auto bottom = hn::LoadU(df, p.row(cyi + 1) + base);
                        const auto a = permute(top, left), b = permute(top, right);
                        const auto c = permute(bottom, left), e = permute(bottom, right);
                        // Use the same polynomial and rounding as bilinearFast.
                        const auto x = hn::MulAdd(hn::Sub(b, a), fx, a);
                        const auto xy = hn::MulAdd(hn::Sub(c, a), fy, x);
                        const auto cross = hn::Add(hn::Sub(hn::Sub(a, b), c), e);
                        return hn::MulAdd(hn::Mul(cross, fx), fy, xy);
                    };
                    auto detailBlock = [&]() {
#if LGCR_TENSOR_GATHER
                        // Far edges have fraction one, so keep their original interpolation.
                        if (gather && ox + lanes < ow && oy + 1 < oh)
                            return tangentDetail(tensors, dl, ox, oy, float(d->stretch), oy - first);
#endif
                        float detail[Backend::lanes];
                        for (int i = 0; i < lanes; ++i) detail[i] = detailAt(ox + i);
                        return hn::LoadU(df, detail);
                    };
                    const auto det = detailBlock();
                    auto gate = [&](const Plane &p, float amount) {
                        return hn::NegMulAdd(hn::Set(df, amount), hn::Sub(one, sample(p)), one);
                    };
                    auto gain = hn::Mul(gate(af.g, qStrength), hn::Set(df, strength));
                    if (useMs) gain = hn::Mul(gain, gate(gm.ms, msStrength));
                    const auto cap = hn::Mul(hn::Set(df, .5f), sample(af.rng));
                    auto update = [&](float *out, const Plane &slope, const Plane &lo, const Plane &hi) {
                        const auto delta = hn::Mul(hn::Mul(gain, sample(slope)), det);
                        const auto correction = hn::Min(cap, hn::Max(hn::Neg(cap), delta));
                        const auto original = hn::LoadU(df, out + ox);
                        auto value = hn::Add(original, correction);
                        if (clampHull) {
                            const auto lower = hn::Min(hn::Sub(sample(lo), margin), original);
                            const auto upper = hn::Max(hn::Add(sample(hi), margin), original);
                            value = hn::Min(upper, hn::Max(lower, value));
                        }
#if LGCR_TENSOR_GATHER
                        if (ox + lanes > end) {
                            hn::BlendedStore(value, hn::FirstN(df, size_t(end - ox)), df, out + ox);
                            return;
                        }
#endif
                        hn::StoreU(value, df, out + ox);
                    };
                    update(ru, af.aU, af.mnU, af.mxU);
                    update(rv, af.aV, af.mnV, af.mxV);
                }
            }
#endif
            for (; ox < end; ++ox) processPixel(ox);
        };
        if (sharedWorkset) {
            for (size_t spanIndex = workset->outputRowOffsets[oy];
                 spanIndex < workset->outputRowOffsets[oy + 1]; ++spanIndex) {
                const SparseSpan span = workset->outputSpans[spanIndex];
                processSpan(span.begin, span.end);
            }
        } else {
            processSpan(0, ow);
        }
    };
    if (cb && cr) {
        auto consume = [](void *context, int y) {
            (*static_cast<decltype(processRow) *>(context))(y);
        };
        plainChromaRows(*d, *cb, *cr, outU, outV, ax, ay, consume, &processRow, metrics);
    } else {
        ScopedStageTimer timer(metrics, Stage::ApplyDetailTransfer);
        ScopedCpuTimer profileTimer(metrics, CpuProfileSlot::DetailTransfer);
        for (int oy = 0; oy < oh; ++oy) processRow(oy);
    }
}

void detailTransfer(const LGCRData *d, Plane &outU, Plane &outV,
                    const AffineMaps &af, const GuideMaps &gm,
                    const ChromaAxis &ax, const ChromaAxis &ay,
                    const uint8_t *mask, int maskW, int maskH,
                    const SparseWorkset *workset, PipelineMetrics *metrics,
                    const Plane *cb, const Plane *cr, const Plane *tensorSource) {
    detailTransferImpl<NativeBackend>(d, outU, outV, af, gm, ax, ay,
                                      mask, maskW, maskH, workset, metrics, cb, cr, tensorSource);
}

} // namespace lgcr
