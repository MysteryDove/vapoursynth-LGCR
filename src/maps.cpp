#include "lgcr.h"
#include "half_rate.h"
#include "tensor_simd.h"

namespace lgcr {

// BilinAxis + luma structure maps

namespace {

void sobelPixel(const Plane &src, int x, int y, float &gx, float &gy) {
    const float tl = src.at(x - 1, y - 1);
    const float t = src.at(x, y - 1);
    const float tr = src.at(x + 1, y - 1);
    const float l = src.at(x - 1, y);
    const float r = src.at(x + 1, y);
    const float bl = src.at(x - 1, y + 1);
    const float b = src.at(x, y + 1);
    const float br = src.at(x + 1, y + 1);
    gx = (tr + 2.0f * r + br - tl - 2.0f * l - bl) * 0.125f;
    gy = (bl + 2.0f * b + br - tl - 2.0f * t - tr) * 0.125f;
}

template <class Backend>
void sobelRow(const Plane &src, int y, float *gx, float *gy) {
    if (src.w < 3 || src.h < 3 || y == 0 || y + 1 == src.h) {
        for (int x = 0; x < src.w; ++x)
            sobelPixel(src, x, y, gx[x], gy[x]);
        return;
    }

    sobelPixel(src, 0, y, gx[0], gy[0]);
    const auto two = Backend::set1(2.0f);
    const auto scale = Backend::set1(0.125f);
    const float *top = src.row(y - 1);
    const float *mid = src.row(y);
    const float *bot = src.row(y + 1);
    int x = 1;
    for (; x + Backend::lanes <= src.w - 1; x += Backend::lanes) {
        auto vx = Backend::add(Backend::load(top + x + 1),
                               Backend::mul(two, Backend::load(mid + x + 1)));
        vx = Backend::add(vx, Backend::load(bot + x + 1));
        vx = Backend::sub(vx, Backend::load(top + x - 1));
        vx = Backend::sub(vx, Backend::mul(two, Backend::load(mid + x - 1)));
        vx = Backend::sub(vx, Backend::load(bot + x - 1));

        auto vy = Backend::add(Backend::load(bot + x - 1),
                               Backend::mul(two, Backend::load(bot + x)));
        vy = Backend::add(vy, Backend::load(bot + x + 1));
        vy = Backend::sub(vy, Backend::load(top + x - 1));
        vy = Backend::sub(vy, Backend::mul(two, Backend::load(top + x)));
        vy = Backend::sub(vy, Backend::load(top + x + 1));
        Backend::store(gx + x, Backend::mul(vx, scale));
        Backend::store(gy + x, Backend::mul(vy, scale));
    }
    for (; x + 1 < src.w; ++x) {
        gx[x] = (top[x + 1] + 2.0f * mid[x + 1] + bot[x + 1]
               - top[x - 1] - 2.0f * mid[x - 1] - bot[x - 1]) * 0.125f;
        gy[x] = (bot[x - 1] + 2.0f * bot[x] + bot[x + 1]
               - top[x - 1] - 2.0f * top[x] - top[x + 1]) * 0.125f;
    }
    sobelPixel(src, src.w - 1, y, gx[src.w - 1], gy[src.w - 1]);
}

template <class Backend, bool SeedOnly = false>
void sobelTensor3x3(const Plane &src, GuideMaps &maps, TensorRows &rows,
                    PipelineMetrics *metrics, uint8_t *trustSeed, float trustThreshold,
                    int first = 0, int skip = 0, int seedEnd = -1) {
    Plane &jxx = maps.jxx, &jxy = maps.jxy, &jyy = maps.jyy;
    const int w = src.w, h = src.h;
    auto &gxRows = rows.gxRows, &gyRows = rows.gyRows;
    auto &rowIds = rows.rowIds;
    auto &verticalXX = rows.verticalXX, &verticalXY = rows.verticalXY, &verticalYY = rows.verticalYY;
    if (verticalXX.size() < size_t(w)) {
        for (int slot = 0; slot < 3; ++slot) {
            gxRows[slot].resize(w);
            gyRows[slot].resize(w);
        }
        verticalXX.resize(w);
        if constexpr (!SeedOnly) verticalXY.resize(w);
        verticalYY.resize(w);
    }
    const auto scale = Backend::set1(1.0f / 9.0f);

    auto ensureSobelRow = [&](int sourceY) {
        const int slot = sourceY % 3;
        if (rowIds[slot] != sourceY) {
            ScopedCpuTimer timer(metrics, CpuProfileSlot::GuideSobel);
            sobelRow<Backend>(src, sourceY, gxRows[slot].data(), gyRows[slot].data());
            rowIds[slot] = sourceY;
        }
        return slot;
    };

    const int end = SeedOnly ? (seedEnd < 0 ? h : seedEnd) : std::min(h, first + jxx.h);
    for (int y = first + skip; y < end; ++y) {
        const int slot0 = ensureSobelRow(std::max(0, y - 1));
        const int slot1 = ensureSobelRow(y);
        const int slot2 = ensureSobelRow(std::min(h - 1, y + 1));
        const float *gx0 = gxRows[slot0].data(), *gx1 = gxRows[slot1].data();
        const float *gx2 = gxRows[slot2].data();
        const float *gy0 = gyRows[slot0].data(), *gy1 = gyRows[slot1].data();
        const float *gy2 = gyRows[slot2].data();
        const auto tensorStart = metrics ? std::chrono::steady_clock::now()
                                         : std::chrono::steady_clock::time_point{};

        int x = 0;
        for (; x + Backend::lanes <= w; x += Backend::lanes) {
            const auto ax0 = Backend::load(gx0 + x);
            const auto ax1 = Backend::load(gx1 + x);
            const auto ax2 = Backend::load(gx2 + x);
            const auto ay0 = Backend::load(gy0 + x);
            const auto ay1 = Backend::load(gy1 + x);
            const auto ay2 = Backend::load(gy2 + x);
            Backend::store(verticalXX.data() + x,
                Backend::add(Backend::add(Backend::mul(ax0, ax0),
                                          Backend::mul(ax1, ax1)),
                             Backend::mul(ax2, ax2)));
            if constexpr (!SeedOnly) Backend::store(verticalXY.data() + x,
                Backend::add(Backend::add(Backend::mul(ax0, ay0),
                                          Backend::mul(ax1, ay1)),
                             Backend::mul(ax2, ay2)));
            Backend::store(verticalYY.data() + x,
                Backend::add(Backend::add(Backend::mul(ay0, ay0),
                                          Backend::mul(ay1, ay1)),
                             Backend::mul(ay2, ay2)));
        }
        for (; x < w; ++x) {
            verticalXX[x] = gx0[x] * gx0[x] + gx1[x] * gx1[x] + gx2[x] * gx2[x];
            if constexpr (!SeedOnly) verticalXY[x] = gx0[x] * gy0[x] + gx1[x] * gy1[x] + gx2[x] * gy2[x];
            verticalYY[x] = gy0[x] * gy0[x] + gy1[x] * gy1[x] + gy2[x] * gy2[x];
        }

        const int row = SeedOnly ? 0 : y - first;
        float *outXX = jxx.row(row), *outXY = SeedOnly ? nullptr : jxy.row(row), *outYY = jyy.row(row);
        const int rightOfFirst = std::min(1, w - 1);
        outXX[0] = (2.0f * verticalXX[0] + verticalXX[rightOfFirst]) / 9.0f;
        if constexpr (!SeedOnly) outXY[0] = (2.0f * verticalXY[0] + verticalXY[rightOfFirst]) / 9.0f;
        outYY[0] = (2.0f * verticalYY[0] + verticalYY[rightOfFirst]) / 9.0f;

        x = 1;
        for (; x + Backend::lanes <= w - 1; x += Backend::lanes) {
            Backend::store(outXX + x, Backend::mul(scale,
                Backend::add(Backend::add(Backend::load(verticalXX.data() + x - 1),
                                          Backend::load(verticalXX.data() + x)),
                             Backend::load(verticalXX.data() + x + 1))));
            if constexpr (!SeedOnly) Backend::store(outXY + x, Backend::mul(scale,
                Backend::add(Backend::add(Backend::load(verticalXY.data() + x - 1),
                                          Backend::load(verticalXY.data() + x)),
                             Backend::load(verticalXY.data() + x + 1))));
            Backend::store(outYY + x, Backend::mul(scale,
                Backend::add(Backend::add(Backend::load(verticalYY.data() + x - 1),
                                          Backend::load(verticalYY.data() + x)),
                             Backend::load(verticalYY.data() + x + 1))));
        }
        for (; x + 1 < w; ++x) {
            outXX[x] = (verticalXX[x - 1] + verticalXX[x] + verticalXX[x + 1]) / 9.0f;
            if constexpr (!SeedOnly) outXY[x] = (verticalXY[x - 1] + verticalXY[x] + verticalXY[x + 1]) / 9.0f;
            outYY[x] = (verticalYY[x - 1] + verticalYY[x] + verticalYY[x + 1]) / 9.0f;
        }
        if (w > 1) {
            outXX[w - 1] = (verticalXX[w - 2] + 2.0f * verticalXX[w - 1]) / 9.0f;
            if constexpr (!SeedOnly) outXY[w - 1] = (verticalXY[w - 2] + 2.0f * verticalXY[w - 1]) / 9.0f;
            outYY[w - 1] = (verticalYY[w - 2] + 2.0f * verticalYY[w - 1]) / 9.0f;
        }
        if (metrics) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - tensorStart).count();
            metrics->add(CpuProfileSlot::GuideTensor,
                         static_cast<uint64_t>(elapsed));
        }
        if (trustSeed) {
            ScopedCpuTimer seedTimer(metrics, CpuProfileSlot::TrustSeed);
            uint8_t *seed = trustSeed + size_t(y) * w;
            for (int sx = 0; sx < w; ++sx)
                seed[sx] = outXX[sx] + outYY[sx] > trustThreshold;
        }
    }
}

struct BilinearPoint {
    int x0, x1, y0, y1;
    float fx, fy;
};

BilinearPoint bilinearPoint(int width, int height, double x, double y) {
    const int rawX = static_cast<int>(std::floor(x));
    const int rawY = static_cast<int>(std::floor(y));
    return {
        std::clamp(rawX, 0, width - 1),
        std::clamp(rawX + 1, 0, width - 1),
        std::clamp(rawY, 0, height - 1),
        std::clamp(rawY + 1, 0, height - 1),
        static_cast<float>(x - rawX),
        static_cast<float>(y - rawY),
    };
}

} // namespace

BilinAxis buildBilinAxis(const std::vector<float> &pos, int srcN) {
    BilinAxis a;
    a.n = static_cast<int>(pos.size());
    a.i0.resize(a.n);
    a.f.resize(a.n);
    if (srcN == 1) {
        std::fill(a.i0.begin(), a.i0.end(), 0);
        std::fill(a.f.begin(), a.f.end(), 0.0f);
        return a;
    }
    for (int i = 0; i < a.n; ++i) {
        float x = pos[i];
        int j = static_cast<int>(std::floor(x));
        float fr = x - j;
        if (j < 0) { j = 0; fr = 0.0f; }
        if (j > srcN - 2) { j = srcN - 2; fr = 1.0f; }
        a.i0[i] = j;
        a.f[i] = fr;
    }

    // Discover the actual two-phase mapping after clamping. This covers all
    // siting modes and avoids assuming a particular centered phase. Only a
    // contiguous SIMD-safe interior is described; borders retain scalar rules.
    constexpr int block = std::max(4, NativeBackend::lanes);
    auto is2xBlock = [&](int begin) {
        if (begin < 0 || begin + block > a.n) return false;
        const int base = a.i0[begin];
        if (base < 0 || base + block - 1 >= srcN) return false;
        for (int lane = 0; lane < block; ++lane) {
            const int relative = a.i0[begin + lane] - base;
            if (relative < 0 || relative + 1 > block - 1) return false;
            if (lane >= 2 &&
                (a.i0[begin + lane] != a.i0[begin + lane - 2] + 1 ||
                 std::fabs(a.f[begin + lane] - a.f[begin + lane - 2]) > 1e-3f))
                return false;
        }
        return true;
    };
    int bestBegin = 0, bestEnd = 0;
    for (int begin = 0; begin + block <= a.n; ++begin) {
        if (!is2xBlock(begin))
            continue;
        int end = begin;
        while (is2xBlock(end))
            end += block;
        if (end - begin > bestEnd - bestBegin) {
            bestBegin = begin;
            bestEnd = end;
        }
    }
    if (bestEnd > bestBegin) {
        a.phase2x.enabled = true;
        a.phase2x.simdBegin = bestBegin;
        a.phase2x.simdEnd = bestEnd;
        a.phase2x.fraction = {{a.f[bestBegin], a.f[bestBegin + 1]}};
    }
    return a;
}


int TensorRows::prepare(const Plane &src, GuideMaps &band, int y, PipelineMetrics *metrics,
                        const SparseWorkset *workset) {
    // y is the clamped top interpolation index, including on the last
    // output row. Keep its successor even when the vertical fraction is zero.
    const int next = std::min(y + 1, src.h - 1);
    if (first >= 0 && y >= first && next < first + band.jxx.h)
        return first;
    // Dense bands share the last row for bilinear interpolation. Sparse
    // bands can cover different columns, so recompute the overlap.
    const bool sparse = workset && !workset->outputDenseFallback();
    const bool overlap = !sparse && first >= 0 && y == first + band.jxx.h - 1;
    for (Plane *p : {&band.jxx, &band.jxy, &band.jyy}) {
        if (first < 0) p->resizeDiscard(src.w, std::min(9, src.h));
        if (overlap) std::copy_n(p->row(p->h - 1), src.w, p->row(0));
    }
    first = y;
    if (!sparse) {
        sobelTensor3x3<NativeBackend>(src, band, *this, metrics, nullptr, 0.f, first, overlap ? 1 : 0);
        return first;
    }

    // Mark all columns touched by this band. A sparse run gets the
    // Sobel/tensor halo and padding for one masked SIMD tail. Align the
    // left edge so the original row's SIMD/scalar boundary is unchanged.
    constexpr int block = 64, pad = std::max(3, NativeBackend::lanes);
    const int count = (src.w + block - 1) / block;
    std::vector<uint8_t> occupied(count);
    const int end = std::min(src.h, y + band.jxx.h);
    for (size_t i = workset->outputRowOffsets[y]; i < workset->outputRowOffsets[end]; ++i) {
        const auto span = workset->outputSpans[i];
        std::fill(occupied.begin() + span.begin / block,
                  occupied.begin() + (span.end + block - 1) / block, uint8_t(1));
    }
    for (int i = 0; i < count; ++i) {
        if (!occupied[i]) continue;
        const int left = std::max(0, i * block - pad);
        while (i + 1 < count && occupied[i + 1]) ++i;
        const int width = std::min(src.w, (i + 1) * block + 2 * pad) - left;
        auto view = [&](Plane &p) { return Plane::writableView(p.row(0) + left, width, p.h, p.stride); };
        GuideMaps tile;
        tile.jxx = view(band.jxx);
        tile.jxy = view(band.jxy);
        tile.jyy = view(band.jyy);
        const auto source = Plane::readOnlyView(src.row(0) + left, width, src.h, src.stride);
        rowIds.fill(-1);
        sobelTensor3x3<NativeBackend>(source, tile, *this, metrics, nullptr, 0.f, first);
    }
    return first;
}

GuideMaps buildGuideMaps(const Plane &structY, const Plane &lcY, int cw, int ch,
                         double rw, double rh, double shiftX, double shiftY,
                         PipelineMetrics *metrics, double trustSigma,
                         FrameScratchAllocator *scratch, bool area, bool deferTensor, bool reuseDetail) {
    const Plane &y = structY; // The tensor follows the supplied luma grid.
    GuideMaps m;
    TensorRows rows;
    if (trustSigma >= 0.0)
        m.trustSeed.resize(size_t(y.w) * y.h);
    const float threshold = float(trustSigma * trustSigma);
    if (deferTensor) {
        // Only the trace is needed to determine the sparse workset.
        if (!m.trustSeed.empty()) {
            GuideMaps trace;
            trace.jxx.resizeDiscard(y.w, 1);
            trace.jyy.resizeDiscard(y.w, 1);
            sobelTensor3x3<NativeBackend, true>(y, trace, rows, metrics, m.trustSeed.data(), threshold);
        }
    } else {
        m.jxx = scratchPlane(scratch, y.w, y.h);
        m.jxy = scratchPlane(scratch, y.w, y.h);
        m.jyy = scratchPlane(scratch, y.w, y.h);
        sobelTensor3x3<NativeBackend>(y, m, rows, metrics, m.trustSeed.empty() ? nullptr : m.trustSeed.data(),
                                     threshold);
    }

    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::GuideLcMap);
        m.lc = area ? areaGuide(lcY, cw, ch, shiftX, shiftY, scratch, reuseDetail)
                    : buildLcMap(lcY, cw, ch, rw, rh, shiftX, shiftY, scratch);
    }
    return m;
}

// Sparse trust mask over the OUTPUT grid: active where the structure-tensor
// energy exceeds the noise floor, dilated to cover the full support window.
std::vector<uint8_t> buildTrustMask(const GuideMaps &gm, int outW, int outH,
                                    double sigma, int dilateRadius,
                                    PipelineMetrics *metrics) {
    std::vector<uint8_t> mask;
    const float eth = float(sigma * sigma); // ~ luma step R >= sigma is worth guiding
    if (gm.trustSeed.size() == size_t(outW) * outH) {
        mask = gm.trustSeed;
    } else {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::TrustSeed);
        mask.assign(size_t(outW) * outH, 0);
        for (int y = 0; y < outH; ++y)
            for (int x = 0; x < outW; ++x)
                if (gm.jxx.at(x, y) + gm.jyy.at(x, y) > eth)
                    mask[size_t(y) * outW + x] = 1;
    }
    return dilateTrustMask(std::move(mask), outW, outH, dilateRadius, metrics);
}

static void appendActiveSpans(const uint8_t *row, int width,
                              std::vector<SparseSpan> &spans, size_t &active) {
    for (int x = 0; x < width;) {
        auto *p = static_cast<const uint8_t *>(std::memchr(row + x, 1, width - x));
        if (!p) break;
        const int begin = int(p - row);
        auto *q = static_cast<const uint8_t *>(std::memchr(p, 0, width - begin));
        x = q ? int(q - row) : width;
        spans.push_back({begin, x});
        active += x - begin;
    }
}

static void dilateTrustRows(std::vector<uint8_t> &mask, int outW, int outH,
                            int dilateRadius, PipelineMetrics *metrics, SparseWorkset *workset) {
    assert(mask.size() == size_t(outW) * outH);
    if (outW <= 0 || outH <= 0) return;
    ScopedCpuTimer dilateTimer(metrics, CpuProfileSlot::TrustDilate);
    // Each expanded horizontal run renews a column for 2r+1 rows.
    // Delay output by r rows so we can overwrite the seed in place.
    // Only the current horizontal row and the lifetimes are needed.
    const int r = std::min(dilateRadius, outH - 1);
    const int radiusX = std::min(dilateRadius, outW - 1);
    std::vector<uint8_t> expanded(outW);
    auto dilate = [&](auto span) {
        using Count = decltype(span);
        std::vector<Count> remaining(outW, 0);
        for (int64_t y = 0; y < int64_t(outH) + r; ++y) {
            std::fill(expanded.begin(), expanded.end(), uint8_t(0));
            if (y < outH) {
                const uint8_t *source = mask.data() + size_t(y) * outW;
                const auto *end = source + outW;
                for (auto *p = source; p < end; ) {
                    auto *start = static_cast<const uint8_t *>(std::memchr(p, 1, end - p));
                    if (!start) break;
                    p = static_cast<const uint8_t *>(std::memchr(start, 0, end - start));
                    if (!p) p = end;
                    const int left = std::max(0, int(start - source) - radiusX);
                    const int right = outW - std::max(0, int(end - p) - radiusX);
                    std::memset(expanded.data() + left, 1, right - left);
                }
            }
            for (int x = 0; x < outW; ++x)
                remaining[x] = expanded[x] ? span : Count(std::max(Count(1), remaining[x]) - 1);
            if (y >= r) {
                // At equal resolution the consumer needs only spans. Reuse
                // the expansion row instead of writing and rereading a frame.
                auto *target = workset ? expanded.data() : mask.data() + size_t(y - r) * outW;
                for (int x = 0; x < outW; ++x)
                    target[x] = remaining[x] != 0;
                if (workset) {
                    workset->outputRowOffsets[y - r] = workset->outputSpans.size();
                    appendActiveSpans(target, outW, workset->outputSpans, workset->activeOutputPixels);
                }
            }
        }
    };
    const uint32_t span = uint32_t(r) * 2 + 1;
    if (span <= 255) dilate(uint8_t(span));
    else dilate(span);
}

std::vector<uint8_t> dilateTrustMask(std::vector<uint8_t> mask, int outW, int outH,
                                     int dilateRadius, PipelineMetrics *metrics) {
    if (dilateRadius > 0)
        dilateTrustRows(mask, outW, outH, dilateRadius, metrics, nullptr);
    return mask;
}

static void projectChromaSpans(SparseWorkset &workset, const ChromaAxis &ax,
                               const ChromaAxis &ay, bool contiguous);

SparseWorkset buildTrustWorkset(std::vector<uint8_t> seed, int width, int height,
                                int dilateRadius, const ChromaAxis &ax, const ChromaAxis &ay,
                                int chromaWidth, int chromaHeight, PipelineMetrics *metrics) {
    SparseWorkset workset;
    workset.maskWidth = workset.outputWidth = width;
    workset.maskHeight = workset.outputHeight = height;
    workset.chromaWidth = chromaWidth;
    workset.chromaHeight = chromaHeight;
    {
        // Output span extraction is part of dilation on the fused path.
        ScopedStageTimer timer(metrics, Stage::BuildTrustMask);
        workset.outputRowOffsets.resize(size_t(height) + 1);
        workset.outputIndexRowOffsets.resize(size_t(height) + 1);
        dilateTrustRows(seed, width, height, std::max(0, dilateRadius), metrics, &workset);
        workset.outputRowOffsets[height] = workset.outputSpans.size();
    }
    ScopedCpuTimer timer(metrics, CpuProfileSlot::Workset);
    projectChromaSpans(workset, ax, ay, true);
    return workset;
}

SparseWorkset buildSparseWorkset(std::vector<uint8_t> mask, int maskWidth,
                                 int maskHeight, int outputWidth, int outputHeight,
                                 const ChromaAxis &ax, const ChromaAxis &ay,
                                 int chromaWidth, int chromaHeight, bool indices) {
    SparseWorkset workset;
    workset.maskWidth = maskWidth;
    workset.maskHeight = maskHeight;
    workset.outputWidth = outputWidth;
    workset.outputHeight = outputHeight;
    workset.chromaWidth = chromaWidth;
    workset.chromaHeight = chromaHeight;
    workset.mask = std::move(mask);
    workset.outputRowOffsets.resize(size_t(outputHeight) + 1);
    workset.outputIndexRowOffsets.resize(size_t(outputHeight) + 1);

    std::vector<int> maskX(outputWidth);
    for (int x = 0; x < outputWidth; ++x)
        maskX[x] = std::min(maskWidth - 1,
                            int(int64_t(x) * maskWidth / outputWidth));

    for (int y = 0; y < outputHeight; ++y) {
        workset.outputRowOffsets[y] = workset.outputSpans.size();
        workset.outputIndexRowOffsets[y] = workset.outputIndices.size();
        const int maskY = std::min(maskHeight - 1,
                                   int(int64_t(y) * maskHeight / outputHeight));
        const uint8_t *maskRow = workset.mask.data() + size_t(maskY) * maskWidth;
        int x = 0;
        if (!indices && maskWidth == outputWidth && maskHeight == outputHeight) {
            // Detail transfer uses spans only. Avoid a uint32 per active pixel.
            appendActiveSpans(maskRow, outputWidth, workset.outputSpans, workset.activeOutputPixels);
            continue;
        }
        while (x < outputWidth) {
            while (x < outputWidth && maskRow[maskX[x]] == 0)
                ++x;
            const int begin = x;
            while (x < outputWidth && maskRow[maskX[x]] != 0) {
                workset.outputIndices.push_back(uint32_t(size_t(y) * outputWidth + x));
                ++x;
            }
            if (begin < x)
                workset.outputSpans.push_back({begin, x});
        }
    }
    workset.outputRowOffsets[outputHeight] = workset.outputSpans.size();
    workset.outputIndexRowOffsets[outputHeight] = workset.outputIndices.size();
    workset.activeOutputPixels += workset.outputIndices.size();
    projectChromaSpans(workset, ax, ay, !indices && maskWidth == outputWidth && maskHeight == outputHeight);
    return workset;
}

static void projectChromaSpans(SparseWorkset &workset, const ChromaAxis &ax,
                               const ChromaAxis &ay, bool contiguous) {
    const int chromaWidth = workset.chromaWidth, chromaHeight = workset.chromaHeight;
    workset.chromaMask.assign(size_t(chromaWidth) * chromaHeight, 0);
    for (int y = 0; y < workset.outputHeight; ++y) {
        const int cy0 = ay.chromaBilin.i0[y];
        const int cy1 = std::min(cy0 + 1, chromaHeight - 1);
        uint8_t *active0 = workset.chromaMask.data() + size_t(cy0) * chromaWidth;
        uint8_t *active1 = workset.chromaMask.data() + size_t(cy1) * chromaWidth;
        for (size_t spanIndex = workset.outputRowOffsets[y];
             spanIndex < workset.outputRowOffsets[y + 1]; ++spanIndex) {
            const SparseSpan span = workset.outputSpans[spanIndex];
            if (contiguous) {
                // At equal luma size, successive bilinear footprints overlap.
                const int first = ax.chromaBilin.i0[span.begin];
                const int last = std::min(chromaWidth, ax.chromaBilin.i0[span.end - 1] + 2);
                std::memset(active0 + first, 1, last - first);
                std::memset(active1 + first, 1, last - first);
                continue;
            }
            for (int x = span.begin; x < span.end; ++x) {
                const int cx0 = ax.chromaBilin.i0[x];
                const int cx1 = std::min(cx0 + 1, chromaWidth - 1);
                active0[cx0] = active0[cx1] = 1;
                active1[cx0] = active1[cx1] = 1;
            }
        }
    }

    workset.chromaRowOffsets.resize(size_t(chromaHeight) + 1);
    for (int y = 0; y < chromaHeight; ++y) {
        workset.chromaRowOffsets[y] = workset.chromaSpans.size();
        const uint8_t *row = workset.chromaMask.data() + size_t(y) * chromaWidth;
        appendActiveSpans(row, chromaWidth, workset.chromaSpans, workset.activeChromaPixels);
    }
    workset.chromaRowOffsets[chromaHeight] = workset.chromaSpans.size();
}

WeightTable areaWeights(int sourceSize, int targetSize, double shift) {
    // Legal Recon ratios are 1 and 2. Integer-phase 2x uses [1,2,1]/4,
    // half phase uses [1,1]/2. Never move the center to fit the border.
    const double scale = double(sourceSize) / targetSize;
    WeightTable table;
    table.n = targetSize;
    table.sup = sourceSize == targetSize ? 1 : (shift == 0.0 ? 2 : 3);
    table.start.resize(targetSize);
    table.w.resize(size_t(targetSize) * table.sup);
    for (int i = 0; i < targetSize; ++i) {
        const double center = (i + 0.5) * scale - 0.5 + shift;
        const int start = int(std::ceil(center - 0.5 * scale));
        table.start[i] = start;
        float *w = table.w.data() + size_t(i) * table.sup;
        float total = 0;
        for (int j = 0; j < table.sup; ++j) {
            const int x = start + j;
            w[j] = (x < 0 || x >= sourceSize) ? 0.0f :
                float(std::clamp((scale + 1) * 0.5 - std::abs(x - center), 0.0, 1.0));
            total += w[j];
        }
        for (int j = 0; j < table.sup; ++j)
            w[j] /= total;
    }
    return table;
}

#if LGCR_SIMD
// For a 2:1 horizontal box all interior phases repeat. Work across
// independent outputs in double precision, matching the scalar tap order.
static void areaHalfRows(const Plane &source, double sx, const WeightTable &tx,
                         Plane &tmp, Plane &result, bool stream, int firstRow, int endRow) {
    const int cw = result.w;
    const bool centered = sx == 0;
    const auto half = hn::Set(dd, .5);
    const auto quarter = hn::Set(dd, .25);
    auto horizontal = [&](int y, float *dst) {
        const float *src = source.row(y);
        auto scalar = [&](int x) {
            double sum = 0;
            for (int k = 0; k < tx.sup; ++k)
                sum += double(tx.w[size_t(x)*tx.sup+k]) * source.at(tx.start[x]+k,y);
            dst[x] = float(sum);
        };
        int x = 0;
        if (tx.start[0] < 0) scalar(x++);
        const int end = centered ? cw : cw - 1;
        for (; x + kDoubles <= end; x += kDoubles) {
            const float *p = src + 2*x + tx.start[0];
            auto a = hn::Zero(dh), b = hn::Zero(dh);
            hn::LoadInterleaved2(dh, p, a, b);
            auto sum = hn::Mul(hn::PromoteTo(dd, a), centered ? half : quarter);
            sum = hn::MulAdd(hn::PromoteTo(dd, b), half, sum);
            if (!centered) {
                auto c = hn::Zero(dh), unused = hn::Zero(dh);
                hn::LoadInterleaved2(dh, p+2, c, unused);
                sum = hn::MulAdd(hn::PromoteTo(dd, c), quarter, sum);
            }
            hn::StoreU(hn::DemoteTo(dh, sum), dh, dst+x);
        }
        for (; x < cw; ++x) scalar(x);
    };
    if (stream) {
        float *a = tmp.row(0), *b = tmp.row(1);
        const auto weight = hn::Set(df, .5f);
        for (int y = firstRow; y < endRow; ++y) {
            horizontal(2*y, a);
            horizontal(2*y + 1, b);
            float *dst = result.row(y);
            int x = 0;
            // Match resampleV's float vector accumulation and double tail.
            for (; x + kLanes <= cw; x += kLanes) {
                const auto first = hn::Mul(weight, hn::LoadU(df, a+x));
                hn::StoreU(hn::MulAdd(weight, hn::LoadU(df, b+x), first), df, dst+x);
            }
            for (; x < cw; ++x)
                dst[x] = float(.5 * a[x] + .5 * b[x]);
        }
        return;
    }
    for (int y = 0; y < source.h; ++y)
        horizontal(y, tmp.row(y));
}

GuideMaps buildP16GuideMaps(Plane &y, const uint8_t *src, ptrdiff_t stride, double shiftX,
                            double trustSigma, FrameScratchAllocator *scratch, PipelineMetrics *metrics) {
    const int cw = y.w / 2, ch = y.h / 2;
    GuideMaps m, trace;
    TensorRows rows;
    Plane tmp;
    WeightTable tx;
    {
        ScopedStageTimer timer(metrics, Stage::BuildGuideMaps);
        m.trustSeed.resize(size_t(y.w) * y.h);
        trace.jxx.resizeDiscard(y.w, 1);
        trace.jyy.resizeDiscard(y.w, 1);
        m.lc = scratchPlane(scratch, cw, ch);
        tmp = scratchPlane(scratch, cw, 2);
        tx = areaWeights(y.w, cw, shiftX);
    }
    const float threshold = float(trustSigma * trustSigma);
    // The 3x3 tensor uses Sobel rows one pixel away, each of which
    // needs one more input row. Preserve that lookahead across bands.
    constexpr int band = 8;
    int converted = 0;
    for (int first = 0; first < y.h; first += band) {
        const int end = std::min(first + band, y.h);
        const int ready = std::min(end + 2, y.h);
        if (converted < ready) {
            ScopedStageTimer timer(metrics, Stage::ConvertInput);
            auto dst = Plane::writableView(y.row(converted), y.w, ready - converted, y.stride);
            planeToFloat<uint16_t>(src + converted * stride, stride, dst, y.w, dst.h, 1. / 65535, 0.);
            converted = ready;
        }
        ScopedStageTimer timer(metrics, Stage::BuildGuideMaps);
        sobelTensor3x3<NativeBackend, true>(y, trace, rows, metrics, m.trustSeed.data(),
                                            threshold, first, 0, end);
        ScopedCpuTimer areaTimer(metrics, CpuProfileSlot::GuideLcMap);
        areaHalfRows(y, shiftX, tx, tmp, m.lc, true, first / 2, end / 2);
    }
    return m;
}
#endif

Plane areaGuide(const Plane &source, int cw, int ch, double sx, double sy,
                FrameScratchAllocator *scratch, bool reuseDetail) {
    const bool shared = reuseDetail && scratch && source.w == 2LL * cw && source.h == 2LL * ch;
#if LGCR_SIMD
    const bool halfWidth = source.w == 2LL * cw && (sx == 0 || sx == -.5 || sx == .5);
    // Vertically centered 4:2:0 consumes disjoint row pairs. Finish each
    // pair while it is hot instead of reading back a half-frame temporary.
    const bool stream = shared && halfWidth && sy == 0;
#else
    constexpr bool stream = false;
#endif
    // For other phases, reuse the future detail plane for the full pass.
    Plane tmp = stream ? scratchPlane(scratch, cw, 2)
                       : scratchPlane(scratch, shared ? source.w : cw, source.h);
    if (shared && !stream) tmp.resizeDiscard(cw, source.h);
    Plane result = scratchPlane(scratch, cw, ch);
    const auto tx = areaWeights(source.w, cw, sx);
#if LGCR_SIMD
    if (halfWidth) {
        areaHalfRows(source, sx, tx, tmp, result, stream, 0, ch);
        if (stream) return result;
    } else
#endif
        resampleH(source, tmp, tx);
    resampleV(tmp, result, areaWeights(source.h, ch, sy));
    return result;
}

// Legacy half-open footprint, retained for reproducibility.
Plane buildLcMap(const Plane &lcY, int cw, int ch, double rw, double rh,
                 double shiftX, double shiftY,
                 FrameScratchAllocator *scratch) {
    Plane lc = scratchPlane(scratch, cw, ch);
    std::vector<int> xBegin(cw), xEnd(cw), yBegin(ch), yEnd(ch);
    for (int cx = 0; cx < cw; ++cx) {
        const double lx = (cx + 0.5) * rw - 0.5 + shiftX;
        int first = static_cast<int>(std::ceil(lx - 0.5 * rw));
        int last = static_cast<int>(std::ceil(lx + 0.5 * rw));
        first = std::clamp(first, 0, lcY.w - 1);
        last = std::clamp(last, first + 1, lcY.w);
        xBegin[cx] = first;
        xEnd[cx] = last;
    }
    for (int cy = 0; cy < ch; ++cy) {
        const double ly = (cy + 0.5) * rh - 0.5 + shiftY;
        int first = static_cast<int>(std::ceil(ly - 0.5 * rh));
        int last = static_cast<int>(std::ceil(ly + 0.5 * rh));
        first = std::clamp(first, 0, lcY.h - 1);
        last = std::clamp(last, first + 1, lcY.h);
        yBegin[cy] = first;
        yEnd[cy] = last;
    }

    // Chroma-res luma level: average of the luma footprint of each chroma sample
    for (int cy = 0; cy < ch; ++cy) {
        int cx = 0;
#if LGCR_SIMD
        if (yEnd[cy] - yBegin[cy] == 2) {
            const float *row0 = lcY.row(yBegin[cy]);
            const float *row1 = lcY.row(yBegin[cy] + 1);
            const FloatVec quarter = hn::Set(df, 0.25f);

            for (; cx + kLanes <= cw;) {
                const int base = xBegin[cx];
                bool contiguousPairs = base >= 0 && base + 2 * kLanes <= lcY.w;
                for (int lane = 0; lane < kLanes && contiguousPairs; ++lane)
                    contiguousPairs = xBegin[cx + lane] == base + 2 * lane &&
                                      xEnd[cx + lane] == base + 2 * lane + 2;
                if (!contiguousPairs) {
                    double sumL = 0.0;
                    for (int j = yBegin[cy]; j < yEnd[cy]; ++j)
                        for (int i = xBegin[cx]; i < xEnd[cx]; ++i)
                            sumL += lcY.row(j)[i];
                    lc.row(cy)[cx] = static_cast<float>(sumL /
                        (double(xEnd[cx] - xBegin[cx]) *
                         (yEnd[cy] - yBegin[cy])));
                    ++cx;
                    continue;
                }
                FloatVec a, b, c, d;
                hn::LoadInterleaved2(df, row0 + base, a, b);
                hn::LoadInterleaved2(df, row1 + base, c, d);
                const auto pairs = hn::Add(hn::Add(a, c), hn::Add(b, d));
                hn::StoreU(hn::Mul(pairs, quarter), df, lc.row(cy) + cx);
                cx += kLanes;
            }
        }
#endif
        for (; cx < cw; ++cx) {
            double sumL = 0;
            for (int j = yBegin[cy]; j < yEnd[cy]; ++j) {
                const float *source = lcY.row(j);
                for (int i = xBegin[cx]; i < xEnd[cx]; ++i)
                    sumL += source[i];
            }
            lc.row(cy)[cx] = static_cast<float>(
                sumL / (double(xEnd[cx] - xBegin[cx]) * (yEnd[cy] - yBegin[cy])));
        }
    }
    return lc;
}

// Candidate encoder degradation D^(Y): luma resampled to the chroma grid with
// a specific kernel (0=box footprint, 1=triangle/bilinear, 2=bicubic b0c0.6),
// honoring siting. Used by the affine-credibility machinery (algo=6): the
// true encoder kernel is unknown, so statistics are computed per candidate
// and only accepted when they agree (multi-kernel stability).
Plane buildYcMap(const Plane &Y, int cw, int ch, double rw, double rh,
                 double shiftX, double shiftY, int kind) {
    auto maps = buildYcMaps(nullptr, Y, cw, ch, rw, rh, shiftX, shiftY, nullptr);
    return std::move(maps[std::clamp(kind, 0, 2)]);
}

std::array<Plane, 3> buildYcMaps(const LGCRData *owner, const Plane &Y, int cw, int ch,
                                 double rw, double rh,
                                 double shiftX, double shiftY,
                                 PipelineMetrics *metrics) {
    std::array<Plane, 3> out;
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineCandidateBox);
        out[0] = owner && owner->area ? areaGuide(Y, cw, ch, shiftX, shiftY, nullptr)
                                      : buildLcMap(Y, cw, ch, rw, rh, shiftX, shiftY);
    }

    auto filtered = buildYcFilteredMaps(
        owner, Y, cw, ch, rw, rh, shiftX, shiftY, metrics);
    out[1] = std::move(filtered[0]);
    out[2] = std::move(filtered[1]);
    return out;
}

std::array<Plane, 2> buildYcFiltered420Pair(
    const LGCRData *owner, const Plane &Y, int cw, int ch, double shiftX, double shiftY,
    PipelineMetrics *metrics, FrameScratchAllocator *scratch, const GuideRowsReady &ready) {
    LGCRData bilinear = owner ? *owner : LGCRData{};
    bilinear.kernel = Kernel::Bilinear;
    bilinear.kp1 = bilinear.kp2 = 0.0;
    bilinear.support = 1.0;
    bilinear.radial = false;
    LGCRData bicubic = owner ? *owner : LGCRData{};
    bicubic.kernel = Kernel::Bicubic;
    bicubic.kp1 = 0.0;
    bicubic.kp2 = 0.6;
    bicubic.support = 2.0;
    bicubic.radial = false;

    const auto hx0 = cachedWeights(&bilinear, Y.w, cw, shiftX);
    const auto hy0 = cachedWeights(&bilinear, Y.h, ch, shiftY);
    const auto hx1 = cachedWeights(&bicubic, Y.w, cw, shiftX);
    const auto hy1 = cachedWeights(&bicubic, Y.h, ch, shiftY);
    std::array<Plane, 2> out{{scratchPlane(scratch, cw, ch),
                              scratchPlane(scratch, cw, ch)}};

    struct RowCache {
        Plane values;
        std::vector<int> ids;
        RowCache(int width, int rows, FrameScratchAllocator *scratch)
            : values(scratchPlane(scratch, width, rows)), ids(rows, -1) {}
    } cache0(cw, std::max(1, hx0->sup), scratch),
      cache1(cw, std::max(1, hx1->sup), scratch);

#if LGCR_SIMD
    const HalfRateRange bilinearRange(*hx0, Y.w, 0, cw);
    const HalfRateRange bicubicRange(*hx1, Y.w, 0, cw);
#endif
    auto horizontalRow = [&](const WeightTable &table, RowCache &cache,
                             int sourceY) -> const float * {
        sourceY = std::clamp(sourceY, 0, Y.h - 1);
        const int slot = sourceY % cache.values.h;
        if (cache.ids[slot] == sourceY)
            return cache.values.row(slot);
        const float *source = Y.row(sourceY);
        float *target = cache.values.row(slot);
#if LGCR_SIMD
        const auto &range = &table == hx0.get() ? bilinearRange : bicubicRange;
#endif
        for (int x = 0; x < cw; ++x) {
#if LGCR_SIMD
            if (x == range.begin && x < range.end && (table.sup == 4 || table.sup == 8)) {
                const auto *weights = table.w.data() + size_t(x) * table.sup;
                const auto *start = source + table.start[x];
                // For left siting, all even taps except the center vanish.
                if (table.sup == 4 && weights[0] == 0)
                    horizontalHalfRate<4, true>(start, target + x, range.end - x, weights);
                else if (table.sup == 8 && weights[0] == 0 && weights[2] == 0 && weights[6] == 0)
                    horizontalHalfRate<8, true>(start, target + x, range.end - x, weights);
                else if (table.sup == 4) horizontalHalfRate<4>(start, target + x, range.end - x, weights);
                else horizontalHalfRate<8>(start, target + x, range.end - x, weights);
                x = range.end - 1;
                continue;
            }
#endif
            const float *weights = table.w.data() + size_t(x) * table.sup;
            const int start = table.start[x];
            double value = 0.0;
            int tap = 0;
            if (start >= 0 && start + table.sup <= Y.w) {
#if LGCR_SIMD
                FloatVec accumulated = hn::Zero(df);
                for (; tap + kLanes <= table.sup; tap += kLanes)
                    accumulated = hn::MulAdd(hn::LoadU(df, weights + tap),
                                             hn::LoadU(df, source + start + tap), accumulated);
                value = NativeBackend::horizontalSum(accumulated);
#endif
                for (; tap < table.sup; ++tap)
                    value += double(weights[tap]) * source[start + tap];
            } else {
                for (; tap < table.sup; ++tap)
                    value += double(weights[tap]) *
                        source[std::clamp(start + tap, 0, Y.w - 1)];
            }
            target[x] = static_cast<float>(value);
        }
        cache.ids[slot] = sourceY;
        return target;
    };

    std::vector<const float *> rows0(hy0->sup), rows1(hy1->sup);
    auto emitRow = [&](int y) {
        const float *weights0 = hy0->w.data() + size_t(y) * hy0->sup;
        const float *weights1 = hy1->w.data() + size_t(y) * hy1->sup;
        for (int tap = 0; tap < hy0->sup; ++tap)
            rows0[tap] = horizontalRow(*hx0, cache0, hy0->start[y] + tap);
        for (int tap = 0; tap < hy1->sup; ++tap)
            rows1[tap] = horizontalRow(*hx1, cache1, hy1->start[y] + tap);

        float *target0 = out[0].row(y), *target1 = out[1].row(y);
        int x = 0;
#if LGCR_SIMD
        if (hy0->sup == 4 && hy1->sup == 8) {
            for (; x + kLanes <= cw; x += kLanes) {
                auto a = hn::Zero(df), b = a;
                for (int tap = 0; tap < 4; ++tap)
                    a = hn::MulAdd(hn::Set(df, weights0[tap]), hn::LoadU(df, rows0[tap] + x), a);
                for (int tap = 0; tap < 8; ++tap)
                    b = hn::MulAdd(hn::Set(df, weights1[tap]), hn::LoadU(df, rows1[tap] + x), b);
                hn::StoreU(a, df, target0 + x);
                hn::StoreU(b, df, target1 + x);
            }
        }
        for (; x + kLanes <= cw; x += kLanes) {
            FloatVec value0 = hn::Zero(df);
            FloatVec value1 = hn::Zero(df);
            for (int tap = 0; tap < hy0->sup; ++tap)
                value0 = hn::MulAdd(hn::Set(df, weights0[tap]), hn::LoadU(df, rows0[tap] + x), value0);
            for (int tap = 0; tap < hy1->sup; ++tap)
                value1 = hn::MulAdd(hn::Set(df, weights1[tap]), hn::LoadU(df, rows1[tap] + x), value1);
            hn::StoreU(value0, df, target0 + x);
            hn::StoreU(value1, df, target1 + x);
        }
#endif
        for (; x < cw; ++x) {
            double value0 = 0.0, value1 = 0.0;
            for (int tap = 0; tap < hy0->sup; ++tap)
                value0 += double(weights0[tap]) * rows0[tap][x];
            for (int tap = 0; tap < hy1->sup; ++tap)
                value1 += double(weights1[tap]) * rows1[tap][x];
            target0[x] = static_cast<float>(value0);
            target1[x] = static_cast<float>(value1);
        }
    };
    // Keep the active guide rows hot for the affine fit. Later refinement
    // still needs the complete planes, so only the traversal order changes.
    for (int y = 0; y < ch;) {
        const int end = ready ? y + std::min(8, ch - y) : ch;
        {
            ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineCandidatePair);
            for (; y < end; ++y)
                emitRow(y);
        }
        if (ready)
            ready(out, end);
    }
    return out;
}

std::array<Plane, 2> buildYcFilteredMaps(
    const LGCRData *owner, const Plane &Y, int cw, int ch, double rw, double rh,
    double shiftX, double shiftY, PipelineMetrics *metrics,
    FrameScratchAllocator *scratch) {
    if (Y.w == 2 * cw && Y.h == 2 * ch &&
        std::fabs(rw - 2.0) < 1e-12 && std::fabs(rh - 2.0) < 1e-12) {
        return buildYcFiltered420Pair(owner, Y, cw, ch, shiftX, shiftY, metrics, scratch);
    }
    std::array<Plane, 2> out;

    Plane tmp = scratchPlane(scratch, cw, Y.h);
    auto resampleCandidate = [&](Kernel kernel, double p1, double p2,
                                 double support, Plane &dst) {
        LGCRData candidate = owner ? *owner : LGCRData{};
        candidate.kernel = kernel;
        candidate.kp1 = p1;
        candidate.kp2 = p2;
        candidate.support = support;
        candidate.radial = false;
        const auto horizontal = cachedWeights(&candidate, Y.w, cw, shiftX);
        const auto vertical = cachedWeights(&candidate, Y.h, ch, shiftY);
        dst = scratchPlane(scratch, cw, ch);
        resampleH(Y, tmp, *horizontal);
        resampleV(tmp, dst, *vertical);
    };

    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineCandidateBilinear);
        resampleCandidate(Kernel::Bilinear, 0.0, 0.0, 1.0, out[0]);
    }
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::AffineCandidateBicubic);
        resampleCandidate(Kernel::Bicubic, 0.0, 0.6, 2.0, out[1]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Mutual-structure co-edge gate (review item 5)
//
// The luma guide may only transfer high-frequency detail into chroma where
// the chroma planes CONFIRM a co-located edge. Both sides' gradient-magnitude
// profiles are measured along the luma edge normal over +/-3 chroma px, and
// compared in shape:
//
//   width:  participation ratio p = (sum g)^2 / sum(g^2)  (~number of taps
//           the edge is spread over). Chroma much WIDER than luma (soft
//           blend under a hard luma edge, the hardL_softC failure) must not
//           receive luma high frequencies. The other direction (chroma
//           sharper than luma) is harmless and passes.
//   phase:  |centroid(gY) - centroid(gC)| in chroma px. A chroma edge
//           shifted from the luma edge (encoder misalignment) is not
//           co-located; transferring would invent an edge at the wrong place.
//
// The luma side uses the lc map (footprint box = the candidate 420 encoder
// filter), so the comparison happens at the resolution where chroma
// information actually exists. Measured separation on the battery:
// hard_v/d45/ramp ratio=1.00 dcent=0; hardL_softC ratio=1.8; misalign4
// dcent=2.0.

namespace {

class SobelRowRing {
public:
    static constexpr int halo = 4;
    static constexpr int slots = 2 * halo + 1;

    SobelRowRing(const Plane &source, FrameScratchAllocator *scratch)
        : source_(source),
          gx_(scratchPlane(scratch, source.w, std::min(source.h, slots))),
          gy_(scratchPlane(scratch, source.w, std::min(source.h, slots))),
          rows_(source.h) {}

    void ensureHalo(int centerY) {
        // Output rows arrive in ascending order, possibly skipping empty
        // spans. Only compute rows not already covered by a previous halo.
        const int begin = std::max(next_, centerY - halo);
        const int end = std::min(source_.h, centerY + halo + 1);
        for (int y = begin; y < end; ++y) {
            const int slot = y % slots;
            float *gx = gx_.row(slot), *gy = gy_.row(slot);
            sobelRow<NativeBackend>(source_, y, gx, gy);
            rows_[y] = {gx, gy};
        }
        next_ = end;
    }

    const float *xRow(int sourceY) const { return rows_[sourceY].gx; }
    const float *yRow(int sourceY) const { return rows_[sourceY].gy; }
    const float *xData() const { return gx_.row(0); }
    const float *yData() const { return gy_.row(0); }
    int stride() const { return gx_.stride; }
    float xAt(int x, int y) const {
        x = std::clamp(x, 0, source_.w - 1);
        y = std::clamp(y, 0, source_.h - 1);
        return xRow(y)[x];
    }
    float yAt(int x, int y) const {
        x = std::clamp(x, 0, source_.w - 1);
        y = std::clamp(y, 0, source_.h - 1);
        return yRow(y)[x];
    }
    float sampleProjected(const BilinearPoint &point, float nx, float ny) const {
        const float *xt = xRow(point.y0), *xb = xRow(point.y1);
        const float *yt = yRow(point.y0), *yb = yRow(point.y1);
        const float a = xt[point.x0] * nx + yt[point.x0] * ny;
        const float b = xt[point.x1] * nx + yt[point.x1] * ny;
        const float c = xb[point.x0] * nx + yb[point.x0] * ny;
        const float d = xb[point.x1] * nx + yb[point.x1] * ny;
        return a + (b - a) * point.fx + (c - a) * point.fy +
               (a - b - c + d) * point.fx * point.fy;
    }

private:
    const Plane &source_;
    Plane gx_, gy_;
    // Keep the two addresses together. Each of the seven profile samples
    // can use a different pair of rows, so resolve the wrap once per row.
    struct Row { const float *gx, *gy; };
    std::vector<Row> rows_;
    int next_ = 0;
};

#if LGCR_TENSOR_GATHER
// Eight neighboring profiles have different normals, but all three
// gradients share the same four addresses at each step. Use paired loads with
// offsets into the nine-row ring, preserving the scalar projection order.
static bool mutualBlock(const SobelRowRing &luma, const SobelRowRing &u,
                        const SobelRowRing &v, int x, int y, float *dst, int remaining,
                        const int32_t *rowOffsets) {
    auto store = [&](FloatVec value) {
        if (remaining >= kLanes) hn::StoreU(value, df, dst);
        else hn::BlendedStore(value, hn::FirstN(df, size_t(remaining)), df, dst);
    };
    const auto zero = hn::Zero(df), one = hn::Set(df, 1.f);
    auto xx = zero, xy = zero, yy = zero;
    for (int j = y - 1; j <= y + 1; ++j) {
        for (int i = x - 1; i <= x + 1; ++i) {
            const auto gx = hn::LoadU(df, luma.xRow(j) + i);
            const auto gy = hn::LoadU(df, luma.yRow(j) + i);
            xx = hn::MulAdd(gx, gx, xx);
            xy = hn::MulAdd(gx, gy, xy);
            yy = hn::MulAdd(gy, gy, yy);
        }
    }
    const auto flat = hn::Lt(hn::Add(xx, yy), hn::Set(df, 1e-10f));
    if (hn::AllTrue(df, flat)) {
        store(zero);
        return true;
    }
    const auto normal = tensorNormalVec(xx, xy, yy);
    const auto nx = normal.nx, ny = normal.ny;
    // The four-pixel halo covers floor(p) and floor(p)+1 for each tap.
    const auto limit = hn::Set(df, 1.001f);
    if (!hn::AllTrue(df, hn::And(hn::Lt(hn::Abs(nx), limit), hn::Lt(hn::Abs(ny), limit))))
        return false;

    auto sumY = zero, sqY = zero, momY = zero;
    auto sumC = zero, sqC = zero, momC = zero;
    const auto ox = hn::Iota(df, float(x)), oy = hn::Set(df, float(y));
    const auto step = hn::Set(di, 1);
    auto accumulate = [&](FloatVec tap, FloatVec lumaValue, FloatVec a, FloatVec b)
        __attribute__((always_inline)) {
        const auto l = hn::Abs(lumaValue);
        const auto c = hn::Sqrt(hn::MulAdd(a, a, hn::Mul(b, b)));
        sumY = hn::Add(sumY, l);
        sqY = hn::MulAdd(l, l, sqY);
        momY = hn::MulAdd(tap, l, momY);
        sumC = hn::Add(sumC, c);
        sqC = hn::MulAdd(c, c, sqC);
        momC = hn::MulAdd(tap, c, momC);
    };
    for (int k = -3; k <= 3; ++k) {
        const auto tap = hn::Set(df, float(k));
        if (k == 0) {
            auto center = [&](const SobelRowRing &ring) {
                return hn::MulAdd(hn::LoadU(df, ring.xRow(y) + x), nx,
                                  hn::Mul(hn::LoadU(df, ring.yRow(y) + x), ny));
            };
            accumulate(tap, center(luma), center(u), center(v));
            continue;
        }
        const auto px = hn::MulAdd(tap, nx, ox), py = hn::MulAdd(tap, ny, oy);
        const auto ix = hn::Floor(px), iy = hn::Floor(py);
        const auto fx = hn::Sub(px, ix), fy = hn::Sub(py, iy);
        const auto sx = hn::ConvertTo(di, ix);
        IndexVec top, bottom;
        if constexpr (kLanes == 8) {
            // |normal| < 1.001 makes floor(py) fall in [y-4, y+3].
            // Both consecutive row indices are permutations of the same
            // nine cyclic offsets. Their common halo was prepared once.
            const auto row = hn::Sub(hn::ConvertTo(di, iy), hn::Set(di, y-4));
            const auto indices = hn::IndicesFromVec(di, row);
            top = hn::Add(hn::TableLookupLanes(hn::LoadU(di, rowOffsets), indices), sx);
            bottom = hn::Add(hn::TableLookupLanes(hn::LoadU(di, rowOffsets+1), indices), sx);
        } else {
            constexpr int slots = SobelRowRing::slots;
            const auto period = hn::Set(di, slots);
            const auto origin = hn::Set(di, y - y % slots);
            const auto stride = hn::Set(di, luma.stride());
            auto slot = hn::Sub(hn::ConvertTo(di, iy), origin);
            slot = hn::IfThenElse(hn::Lt(slot, hn::Zero(di)), hn::Add(slot, period), slot);
            slot = hn::IfThenElse(hn::Lt(slot, period), slot, hn::Sub(slot, period));
            const auto next = hn::IfThenElseZero(hn::Lt(hn::Add(slot, step), period), hn::Add(slot, step));
            top = hn::Add(hn::Mul(slot, stride), sx);
            bottom = hn::Add(hn::Mul(next, stride), sx);
        }
        // Complete the top six fields first, so only one row of
        // nonnegative offsets is needed at any one time.
        const hn::RebindToUnsigned<decltype(di)> du;
        uint32_t offsets[kLanes];
        auto line = [&](const SobelRowRing &ring, FloatVec &left, FloatVec &right)
            __attribute__((always_inline)) {
            auto project = [&](int i, FloatVec dx, FloatVec dy) __attribute__((always_inline)) {
                const auto gx = loadTensorPairs(df, ring.xData(), offsets + i);
                const auto gy = loadTensorPairs(df, ring.yData(), offsets + i);
                return hn::MulAdd(gx, dx, hn::Mul(gy, dy));
            };
            const auto lo = project(0, hn::InterleaveLower(nx, nx), hn::InterleaveLower(ny, ny));
            const auto hi = project(2, hn::InterleaveUpper(df, nx, nx), hn::InterleaveUpper(df, ny, ny));
            left = tensorPairOrder(hn::ConcatEven(df, hi, lo));
            right = tensorPairOrder(hn::ConcatOdd(df, hi, lo));
        };
        hn::StoreU(hn::BitCast(du, top), du, offsets);
        FloatVec vy0, vy1, vu0, vu1, vv0, vv1;
        line(luma, vy0, vy1);
        line(u, vu0, vu1);
        line(v, vv0, vv1);
        hn::StoreU(hn::BitCast(du, bottom), du, offsets);
        auto finish = [&](const SobelRowRing &ring, FloatVec a, FloatVec b)
            __attribute__((always_inline)) {
            FloatVec c, d;
            line(ring, c, d);
            return bilinearVec(a, b, c, d, fx, fy);
        };
        accumulate(tap, finish(luma, vy0, vy1), finish(u, vu0, vu1), finish(v, vv0, vv1));
    }
    const auto eps = hn::Set(df, 1e-9f);
    const auto skip = hn::Or(flat, hn::Or(hn::Lt(sumY, eps), hn::Lt(sumC, eps)));
    auto part = [&](FloatVec sum, FloatVec sq) {
        return hn::Div(hn::Mul(sum, sum), hn::Add(sq, hn::Set(df, 1e-12f)));
    };
    const auto ratio = hn::Div(part(sumC, sqC), hn::Add(part(sumY, sqY), hn::Set(df, 1e-6f)));
    const auto centerY = hn::Div(momY, hn::IfThenElse(skip, one, sumY));
    const auto centerC = hn::Div(momC, hn::IfThenElse(skip, one, sumC));
    const auto distance = hn::Abs(hn::Sub(centerY, centerC));
    auto smooth = [&](FloatVec t) {
        t = hn::Min(one, hn::Max(zero, t));
        return hn::Mul(hn::Mul(t, t), hn::NegMulAdd(hn::Set(df, 2.f), t, hn::Set(df, 3.f)));
    };
    const auto tw = hn::Div(hn::Sub(hn::Set(df, 1.6f), ratio), hn::Set(df, .4f));
    const auto tp = hn::Mul(hn::Sub(one, distance), hn::Set(df, 2.f));
    store(hn::IfThenElse(skip, zero, hn::Mul(smooth(tw), smooth(tp))));
    return true;
}
#endif

} // namespace

Plane buildMutualGate(const Plane &lc, const Plane &U, const Plane &V, double sigma,
                      const uint8_t *activeMask, int activeStride,
                      const SparseWorkset *workset, PipelineMetrics *metrics,
                      FrameScratchAllocator *scratch) {
    (void)sigma; // reserved for a future noise-adaptive profile floor
    const int w = lc.w, h = lc.h;
    const bool sharedWorkset = workset && workset->chromaWidth == w &&
        workset->chromaHeight == h && activeMask;
    const bool dense = !activeMask || (sharedWorkset && workset->chromaDenseFallback());
    // Bilinear sampling at distance three may read the fourth gradient
    // row. Compute complete SIMD rows in this halo even for sparse spans.
    // This avoids building and scanning a separate dilated gradient mask.
    SobelRowRing lumaGradients(lc, scratch);
    SobelRowRing uGradients(U, scratch);
    SobelRowRing vGradients(V, scratch);

    Plane gate = scratchPlane(scratch, w, h);
    if (activeMask && !dense)
        gate.fill(0.0f);
    auto processPixel = [&](int x, int y) {
            // luma edge normal from the 3x3-smoothed structure tensor
            float sxx = 0, sxy = 0, syy = 0;
            if (x > 0 && x + 1 < w && y > 0 && y + 1 < h) {
                for (int dy = -1; dy <= 1; ++dy) {
                    const float *rx = lumaGradients.xRow(y + dy) + x - 1;
                    const float *ry = lumaGradients.yRow(y + dy) + x - 1;
                    for (int dx = 0; dx < 3; ++dx) {
                        const float a = rx[dx], b = ry[dx];
                        sxx += a * a; sxy += a * b; syy += b * b;
                    }
                }
            } else {
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        const float a = lumaGradients.xAt(x + dx, y + dy);
                        const float b = lumaGradients.yAt(x + dx, y + dy);
                        sxx += a * a; sxy += a * b; syy += b * b;
                    }
            }
            const float jsum = sxx + syy;
            if (jsum < 1e-10f) {
                gate.at(x, y) = 0.0f;
                return;
            }
            const TensorDirection direction = principalTensorDirection(sxx, sxy, syy);
            const float nx = direction.nx, ny = direction.ny;

            float sumY = 0, sqY = 0, momY = 0;
            float sumC = 0, sqC = 0, momC = 0;
            for (int k = -3; k <= 3; ++k) {
                const double px = x + k * nx, py = y + k * ny;
                const BilinearPoint point = bilinearPoint(w, h, px, py);
                const float gY = std::fabs(
                    lumaGradients.sampleProjected(point, nx, ny));
                const float au = uGradients.sampleProjected(point, nx, ny);
                const float av = vGradients.sampleProjected(point, nx, ny);
                const float gC = std::sqrt(au * au + av * av);
                sumY += gY; sqY += gY * gY; momY += k * gY;
                sumC += gC; sqC += gC * gC; momC += k * gC;
            }
            // (No absolute energy gates: on flat luma the guide is inert
            // anyway, and on flat chroma every weighting gives the same
            // average — an energy floor can only CAP legitimate weak edges.)
            if (sumY < 1e-9f || sumC < 1e-9f) {
                gate.at(x, y) = 0.0f;
                return;
            }
            const float partY = sumY * sumY / (sqY + 1e-12f);
            const float partC = sumC * sumC / (sqC + 1e-12f);
            const float ratio = partC / (partY + 1e-6f);
            const float dcent = std::fabs(momY / sumY - momC / sumC);
            const float tw = std::clamp((1.6f - ratio) / 0.4f, 0.0f, 1.0f);
            const float tp = std::clamp((1.0f - dcent) / 0.5f, 0.0f, 1.0f);
            gate.at(x, y) = (tw * tw * (3.0f - 2.0f * tw)) * (tp * tp * (3.0f - 2.0f * tp));
    };
    using Clock = std::chrono::steady_clock;
    uint64_t gradientNanoseconds = 0;
    uint64_t gateNanoseconds = 0;
    for (int y = 0; y < h; ++y) {
        if (!dense && sharedWorkset &&
            workset->chromaRowOffsets[y] == workset->chromaRowOffsets[y + 1])
            continue;
        const auto gradientStart = metrics ? Clock::now() : Clock::time_point{};
        lumaGradients.ensureHalo(y);
        uGradients.ensureHalo(y);
        vGradients.ensureHalo(y);
        if (metrics)
            gradientNanoseconds += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - gradientStart).count());

        const auto gateStart = metrics ? Clock::now() : Clock::time_point{};
#if LGCR_TENSOR_GATHER
        constexpr int halo = SobelRowRing::halo;
        const bool canGather = y >= halo && y + halo < h && w <= (1 << 23) && h <= (1 << 23);
        int32_t rowOffsets[SobelRowRing::slots];
        if (canGather)
            for (int i = 0; i < SobelRowRing::slots; ++i)
                rowOffsets[i] = ((y - halo + i) % SobelRowRing::slots) * lumaGradients.stride();
#endif
        auto span = [&](int x, int end) {
#if LGCR_TENSOR_GATHER
            if (canGather) {
                for (; x < std::min(halo, end); ++x) processPixel(x, y);
                for (; x + 2 < end && x + kLanes <= w - halo; x += kLanes)
                    if (!mutualBlock(lumaGradients, uGradients, vGradients, x, y,
                                     gate.row(y) + x, end - x, rowOffsets))
                        break;
            }
#endif
            for (; x < end; ++x) processPixel(x, y);
        };
        if (!dense && sharedWorkset) {
            for (size_t i = workset->chromaRowOffsets[y]; i < workset->chromaRowOffsets[y + 1]; ++i)
                span(workset->chromaSpans[i].begin, workset->chromaSpans[i].end);
        } else if (dense) {
            span(0, w);
        } else {
            for (int x = 0; x < w; ++x)
                if (activeMask[size_t(y) * activeStride + x]) processPixel(x, y);
        }
        if (metrics)
            gateNanoseconds += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    Clock::now() - gateStart).count());
    }
    if (metrics) {
        metrics->add(CpuProfileSlot::MutualGradients, gradientNanoseconds);
        metrics->add(CpuProfileSlot::MutualGate, gateNanoseconds);
    }
    return gate;
}

} // namespace lgcr
