#include "lgcr.h"
#include "fit.h"

namespace lgcr {

// Compose the Gaussian (sigma 1.25, truncated at 4 sigma) with the
// aperture. This saves two full-size blur passes per candidate.
WeightTable softened(const WeightTable &aperture) {
    constexpr int radius = 5;
    double gaussian[2 * radius + 1], total = 0;
    for (int i = -radius; i <= radius; ++i) {
        gaussian[i + radius] = std::exp(-0.5 * i * i / (1.25 * 1.25));
        total += gaussian[i + radius];
    }
    WeightTable t;
    t.n = aperture.n;
    t.sup = aperture.sup + 2 * radius;
    t.start.resize(t.n);
    t.w.assign(size_t(t.n) * t.sup, 0);
    for (int i = 0; i < t.n; ++i) {
        t.start[i] = aperture.start[i] - radius;
        for (int k = 0; k < aperture.sup; ++k)
            for (int j = 0; j <= 2 * radius; ++j)
                t.w[size_t(i) * t.sup + k + j] += float(
                    aperture.w[size_t(i) * aperture.sup + k] * gaussian[j] / total);
    }
    return t;
}

namespace {
constexpr int tileW = 96, tileH = 48;
// The rolling sums must start at the original tile origin to preserve
// rounding. Only the suffix following the last active sample may be cut.
struct FitTile {
    int width = 0, height = 0;
};

std::vector<FitTile> fitTiles(const SparseWorkset *workset, int w, int h,
                              const std::vector<uint8_t> &possible) {
    if (possible.empty() && (!workset || workset->chromaDenseFallback())) return {};
    const int stride = (w + tileW - 1) / tileW;
    std::vector<FitTile> tiles(size_t(stride) * ((h + tileH - 1) / tileH));
    for (int y = 0; y < h; ++y) {
        auto *row = tiles.data() + size_t(y / tileH) * stride;
        const size_t first = workset ? workset->chromaRowOffsets[y] : 0;
        const size_t last = workset ? workset->chromaRowOffsets[y+1] : 1;
        for (size_t i = first; i < last; ++i) {
            const auto span = workset ? workset->chromaSpans[i] : SparseSpan{0, w};
            for (int tx = span.begin / tileW; tx * tileW < span.end; ++tx) {
                int end = std::min(span.end, (tx + 1) * tileW);
                if (!possible.empty()) {
                    const int begin = std::max(span.begin, tx * tileW);
                    while (end > begin && !possible[size_t(y)*w + end - 1]) --end;
                    if (end <= begin) continue;
                }
                auto &tile = row[tx];
                tile.width = std::max(tile.width, end - tx * tileW);
                tile.height = y % tileH + 1;
            }
        }
    }
    return tiles;
}

// A tile includes its own replicated halo. Reuse storage for all tiles,
// stream incoming samples directly into the ring, and only form horizontal
// sums for rows with a complete vertical footprint.
template<int N, int Radius, int TileWidth = tileW, int TileHeight = tileH,
         class Active, class Sample, class Consume>
void activeWindows(int w, int h, Active active, Sample sample, Consume consume) {
    constexpr int diameter = 2 * Radius + 1;
    constexpr int pitch = TileWidth + 2 * Radius;
    using Values = std::array<double, N>;
    std::vector<Values, NoInitAllocator<Values>> ring(size_t(pitch) * diameter);
    std::array<Values, pitch> columns;
    for (int y = 0; y < h; y += TileHeight) {
        for (int x = 0; x < w; x += TileWidth) {
            int width = std::min(TileWidth, w - x), height = std::min(TileHeight, h - y);
            if (!active(x, y, width, height)) continue;
            const int count = width + 2 * Radius;
            std::fill_n(columns.data(), count, Values{});
            for (int j = 0; j < height + 2 * Radius; ++j) {
                const int sy = std::clamp(y + j - Radius, 0, h - 1);
                Values *old = ring.data() + (j % diameter) * pitch;
                for (int i = 0; i < count; ++i) {
                    Values next;
                    sample(std::clamp(x + i - Radius, 0, w - 1), sy, next);
                    auto &col = columns[i];
                    // As in forEachWindowSum, add before removing vertically.
                    if (j >= diameter) {
                        for (int k = 0; k < N; ++k)
                            col[k] = (col[k] + next[k]) - old[i][k];
                    } else {
                        for (int k = 0; k < N; ++k) col[k] += next[k];
                    }
                    old[i] = next;
                }
                if (j < diameter - 1) continue;
                const int oy = y + j - (diameter - 1);
                Values total{};
                for (int i = 0; i < diameter; ++i)
                    for (int k = 0; k < N; ++k) total[k] += columns[i][k];
                consume(x, oy, total);
                for (int i = 1; i < width; ++i) {
                    for (int k = 0; k < N; ++k)
                        total[k] = (total[k] - columns[i-1][k]) + columns[i+diameter-1][k];
                    consume(x + i, oy, total);
                }
            }
        }
    }
}

// 5x5 replicated window, four chroma moments and four per guide.
// Compare normalized errors on the observed grid, never on the predicted UV.
template<int N, bool Fallback = false>
bool fitModels(const Plane &u, const Plane &v, const Plane *const *guides,
               std::array<Plane, 5> &coeff, const SparseWorkset *workset,
               const std::vector<FitTile> &tiles,
               const std::vector<uint8_t> &possible = {}) {
    // Pad the three cross moments to four doubles to avoid a scalar
    // tail in the rolling sums on AVX2 and NEON.
    constexpr int moments = 4 + 4 * N + (Fallback ? 4 : 0);
    using Values = std::array<double, moments>;
    bool any = false;
    activeWindows<moments, 2>(u.w, u.h,
        [&](int x, int y, int &w, int &h) {
            if (tiles.empty()) return true;
            const int stride = (u.w + tileW - 1) / tileW;
            const auto tile = tiles[size_t(y / tileH) * stride + x / tileW];
            w = tile.width;
            h = tile.height;
            return w > 0;
        },
        [&](int x, int y, Values &a) {
            const double cu = u.row(y)[x], cv = v.row(y)[x];
            a[0] = cu;
            a[1] = cv;
            a[2] = cu * cu;
            a[3] = cv * cv;
            for (int k = 0; k < N; ++k) {
                const double z = guides[k]->row(y)[x];
                const int i = 4 + 4 * k;
                a[i] = z;
                a[i + 1] = z * z;
                a[i + 2] = z * cu;
                a[i + 3] = z * cv;
            }
            if constexpr (Fallback) {
                // Cross moments between each candidate and its soft alternative.
                a[24] = a[4] * a[16];
                a[25] = a[8] * a[16];
                a[26] = a[12] * a[20];
                a[27] = 0.;
            }
        },
        [&](int x, int y, const Values &a) {
            if (!possible.empty() && !possible[size_t(y) * u.w + x]) return;
            if (workset && !workset->chromaMask[size_t(y) * u.w + x]) return;
            float out[5];
            if (!fitPatch<N, Fallback>(a, out)) return;
            any = true;
            for (int k = 0; k < 5; ++k) coeff[k].row(y)[x] = out[k];
        });
    return any;
}

// Opposite gradient directions cancel on texture and double contours.
Plane directionAgreement(const Plane &y, const Plane &confidence, const ChromaAxis &ax,
                         const ChromaAxis &ay, FrameScratchAllocator *scratch) {
    Plane result = scratchPlane(scratch, y.w, y.h);
    const int rw = y.w / confidence.w, rh = y.h / confidence.h;
    // The caller samples agreement only when the interpolated confidence
    // is positive. Check both ends of each bilinear footprint: every luma
    // tap then belongs to a tile whose halo sees a nonzero confidence tap.
    // In that case the untouched tiles need no full-frame zero fill.
    auto covered = [](const ChromaAxis &axis, int ratio) {
        for (int i = 0; i < axis.n; ++i) {
            const int c = axis.chromaBilin.i0[i], l = axis.lumaBilin.i0[i];
            if (c < (l + 1) / ratio - 2 || c + 1 > l / ratio + 2) return false;
        }
        return true;
    };
    if (!covered(ax, rw) || !covered(ay, rh)) result.fill(0);
    // Direction needs only three sums, and most confidence tiles are
    // empty. Use smaller tiles here while preserving the regression grid.
    activeWindows<3, 4, 32, 16>(y.w, y.h,
        [&](int x, int r, int w, int h) {
            // Include both bilinear footprints (source luma and chroma)
            // for any scale/siting that can reach this tile.
            const int begin = std::max(0, x / rw - 2);
            const int end = std::min(confidence.w, (x + w) / rw + 3);
            for (int j = std::max(0, r / rh - 2);
                 j < std::min(confidence.h, (r + h) / rh + 3); ++j) {
                const float *row = confidence.row(j);
                int i = begin;
#if LGCR_SIMD
                for (; i + kLanes <= end; i += kLanes)
                    if (!hn::AllTrue(df, hn::Eq(hn::LoadU(df, row + i), hn::Zero(df)))) return true;
#endif
                for (; i < end; ++i)
                    if (row[i] != 0) return true;
            }
            return false;
        },
        [&](int x, int r, std::array<double, 3> &a) {
            const float gx = (y.at(x + 1, r) - y.at(x - 1, r)) *
                             (x == 0 || x == y.w - 1 ? 1.f : 0.5f);
            const float gy = (y.at(x, r + 1) - y.at(x, r - 1)) *
                             (r == 0 || r == y.h - 1 ? 1.f : 0.5f);
            a = {gx, gy, std::sqrt(gx * gx + gy * gy)};
        },
        [&](int x, int r, const std::array<double, 3> &a) {
            const double ratio = std::sqrt(a[0] * a[0] + a[1] * a[1]) / (a[2] + 81e-6);
            result.row(r)[x] = float(std::clamp((ratio - 0.75) / 0.20, 0.0, 1.0));
        });
    return result;
}

} // namespace

void refineCompetingModels(Plane *activity, const LGCRData &d, const Plane &luma,
                           const Plane &u, const Plane &v, Plane &outU, Plane &outV,
                           const Plane &box, const AffineMaps &af,
                           const SparseWorkset *workset, FrameScratchAllocator *scratch,
                           PipelineMetrics *metrics) {
    if (workset && !workset->activeOutputPixels) return;
    const auto tiles = fitTiles(workset, u.w, u.h, af.possibleFit);
    if (!tiles.empty() && std::none_of(tiles.begin(), tiles.end(),
                                        [](const FitTile &tile) { return tile.width != 0; }))
        return;
    // Coalesce adjacent tiles, retaining the halo needed by each consumer.
    auto regions = [&](int halo, auto consume) {
        if (tiles.empty()) {
            consume(0, 0, u.w, u.h);
            return;
        }
        const int stride = (u.w + tileW - 1) / tileW;
        for (int y = 0; y < u.h; y += tileH) {
            const auto *row = tiles.data() + size_t(y / tileH) * stride;
            for (int tx = 0; tx < stride; ++tx) {
                if (!row[tx].width) continue;
                const int start = tx * tileW;
                int height = row[tx].height;
                while (tx + 1 < stride && row[tx + 1].width) {
                    ++tx;
                    height = std::max(height, row[tx].height);
                }
                const int end = tx * tileW + row[tx].width;
                consume(std::max(0, start - halo), std::max(0, y - halo),
                        std::min(u.w, end + halo), std::min(u.h, y + height + halo));
            }
        }
    };
    std::array<Plane, 5> coeff;
    for (Plane &c : coeff)
        c = scratchPlane(scratch, u.w, u.h);
    coeff[0].fill(0);
    // Only confidence is scanned unconditionally. A nonzero bilinear
    // footprint touches a fitted site, so one sample of padding covers
    // the other three taps. Clear overlaps before fitting any tile.
    for (int k = 1; k < 5; ++k)
        regions(1, [&](int left, int top, int right, int bottom) {
            for (int y = top; y < bottom; ++y)
                std::fill_n(coeff[k].row(y) + left, right - left, 0.f);
        });
    const Plane *guides[] = {&box, &af.guides[0], &af.guides[1], nullptr, nullptr};
    if (d.soft) {
        // The intermediate uses half a luma plane and each guide a quarter.
        // Keep their storage alive through fitModels, then return it to
        // scratch before directionAgreement allocates its result.
        Plane slab, tmp, softBox, softCubic;
        if (scratch && !d.radial && luma.w == outU.w && luma.h == outU.h &&
            luma.w == 2LL * u.w && luma.h == 2LL * u.h) {
            slab = scratchPlane(scratch, luma.w, luma.h);
            const size_t n = size_t(u.w) * u.h;
            float *data = slab.row(0);
            tmp = Plane::writableView(data, u.w, luma.h, u.w);
            softBox = Plane::writableView(data + 2 * n, u.w, u.h, u.w);
            softCubic = Plane::writableView(data + 3 * n, u.w, u.h, u.w);
        } else {
            tmp = scratchPlane(scratch, u.w, luma.h);
            softBox = scratchPlane(scratch, u.w, u.h);
            softCubic = scratchPlane(scratch, u.w, u.h);
        }
        auto smooth = [&](Plane &out, bool cubic) {
            ScopedCpuTimer timer(metrics, CpuProfileSlot::V4Soft);
            auto weights = [&](int n, int m, double shift) {
                return softened(cubic ? buildWeights(n, m, Kernel::Bicubic, 0, 0.6, 2, shift)
                                      : areaWeights(n, m, shift));
            };
            const auto txWeights = weights(luma.w, u.w, d.shiftX);
            const auto ty = weights(luma.h, u.h, d.shiftY);
            if (tiles.empty()) {
                resampleH(luma, tmp, txWeights);
                resampleV(tmp, out, ty);
                return;
            }
            regions(2, [&](int left, int top, int right, int bottom) {
                resampleRegion(luma, tmp, out, txWeights, ty, left, top, right, bottom);
            });
        };
        smooth(softBox, false);
        smooth(softCubic, true);
        guides[3] = &softBox;
        guides[4] = &softCubic;
        ScopedCpuTimer timer(metrics, CpuProfileSlot::V4Fit);
        const bool active = d.fallback ? fitModels<5, true>(u, v, guides, coeff, workset, tiles, af.possibleFit)
                                       : fitModels<5>(u, v, guides, coeff, workset, tiles);
        if (!active) return;
    } else if (!fitModels<3>(u, v, guides, coeff, workset, tiles)) {
        return;
    }

    if (activity) {
        *activity = scratchPlane(scratch, u.w, u.h);
        activity->fill(0);
    }
    const auto ax = cachedChromaAxis(&d, luma.w, outU.w, double(luma.w) / u.w, d.shiftX);
    const auto ay = cachedChromaAxis(&d, luma.h, outU.h, double(luma.h) / u.h, d.shiftY);
    Plane agreement;
    if (d.texture) {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::V4Direction);
        agreement = directionAgreement(luma, coeff[0], *ax, *ay, scratch);
    }
    ScopedCpuTimer timer(metrics, CpuProfileSlot::V4Apply);
    // strength=0.8 reproduces the prototype. Fade continuously to the plain path.
    const float strength = float(d.strength / 0.8);
    for (int y = 0; y < outU.h; ++y) {
        auto pixel = [&](int x) {
            auto sample = [&](const Plane &p, bool full = false) {
                const auto &bx = full ? ax->lumaBilin : ax->chromaBilin;
                const auto &by = full ? ay->lumaBilin : ay->chromaBilin;
                return bilinearFast(p, bx.i0[x], bx.f[x], by.i0[y], by.f[y]);
            };
            const float g = sample(coeff[0]);
            if (g <= 0) return;
            float weight = d.texture ? sample(agreement, true) : 1.f;
            if (weight <= 0) return;
            const float Y = sample(luma, true);
            float &bu = outU.row(y)[x], &bv = outV.row(y)[x];
            auto delta = [&](float base, int i) {
                const float raw = Y * sample(coeff[i]) + sample(coeff[i + 2]) - g * base;
                return strength * std::clamp(raw, -0.15f, 0.15f);
            };
            const float du = delta(bu, 1), dv = delta(bv, 2);
            // Both channels always use the same final step length.
            weight = std::min(weight, 0.08f / (std::sqrt(du * du + dv * dv) + 1e-8f));
            if (d.arMargin >= 0) {
                auto limit = [&](float base, float dc, const Plane &lo, const Plane &hi) {
                    if (dc == 0) return;
                    const float room = dc > 0 ? sample(hi) - base : base - sample(lo);
                    weight = std::min(weight, std::max(0.f, room + float(d.arMargin))
                                            / (std::abs(dc) + 1e-8f));
                };
                limit(bu, du, af.mnU, af.mxU);
                limit(bv, dv, af.mnV, af.mxV);
            }
            // Keep the strongest applied UV step per 2x2 block. The BP
            // stage can then avoid re-sharpening a confident reconstruction.
            if (activity) {
                float &a = activity->row(y / 2)[x / 2];
                a = std::max(a, weight * weight * (du * du + dv * dv));
            }
            bu += weight * du;
            bv += weight * dv;
        };
        auto apply = [&](int x, int end) {
#if LGCR_SIMD
            // The prevalidated 2x phase blocks have both chroma taps in
            // the load below. A zero footprint implies exactly zero weight.
            const auto &phase = ax->chromaBilin.phase2x;
            if (phase.enabled) {
                const int first = phase.simdBegin;
                const int start = x <= first ? first : x + (kLanes - (x-first) % kLanes) % kLanes;
                for (; x < std::min(start, end); ++x) pixel(x);
                const int cy = ay->chromaBilin.i0[y];
                const float *r0 = coeff[0].row(cy);
                const float *r1 = coeff[0].row(std::min(cy+1, u.h-1));
                for (; x + kLanes <= std::min(end, phase.simdEnd); x += kLanes) {
                    const int c = ax->chromaBilin.i0[x];
                    const auto empty = hn::And(hn::Eq(hn::LoadU(df, r0+c), hn::Zero(df)),
                                               hn::Eq(hn::LoadU(df, r1+c), hn::Zero(df)));
                    if (!hn::AllTrue(df, empty))
                        for (int i = 0; i < kLanes; ++i) pixel(x+i);
                }
            }
#endif
            for (; x < end; ++x) pixel(x);
        };
        if (workset) {
            for (size_t i = workset->outputRowOffsets[y]; i < workset->outputRowOffsets[y + 1]; ++i)
                apply(workset->outputSpans[i].begin, workset->outputSpans[i].end);
        } else {
            apply(0, outU.w);
        }
    }
}

} // namespace lgcr
