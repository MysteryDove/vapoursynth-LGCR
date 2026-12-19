// A host-independent, dense 4:2:0 reconstruction for cross builds. With
// --raw, emit only planar U/V floats for comparison with the scalar build.
#include "lgcr.h"
#include "cuda_v4.h"
#include "fit.h"
#include "fringe_common.h"
#include <cstdio>

using namespace lgcr;

// A fit error around 0.01 is accepted for area and rejected for triangle.
// Only a meaningful improvement should pick the stricter model.
static bool checkGuideTie() {
    double moments[27]{};
    float out[5]{};
    moments[2] = moments[5] = moments[9] = .25;
    moments[6] = .24875;
    moments[10] = moments[6] + 5e-15;
    if (!fitPatch<5, true>(moments, out) || out[0] <= 0.f) return false;
    moments[10] = moments[6] + 1e-5;
    return !fitPatch<5, true>(moments, out);
}

// Compare within one backend. The reference completes the entire base
// and computes all three tensor planes before applying any correction.
static bool checkTensorBands() {
    struct Case { int width, height, ry, dx, dy; };
    const Case cases[] = {
        {38, 1, 1, 0, 0}, {34, 9, 1, 0, 0}, {38, 10, 1, 0, 0},
        {66, 17, 1, 0, 0}, {520, 33, 1, 0, 0}, {70, 18, 2, 0, 0},
        {520, 34, 2, 0, 0}, {70, 17, 1, -5, 0}, {64, 18, 2, 0, 5}
    };
    for (const auto &c : cases) {
        const int w = c.width, h = c.height, cw = w / 2, ch = h / c.ry;
        const int ow = w + c.dx, oh = h + c.dy;
        const bool same = ow == w && oh == h;
        LGCRData d;
        d.outW = ow;
        d.outH = oh;
        d.area = true;
        d.shiftX = w == 520 ? 0. : -.5;
        d.shiftY = c.ry == 2 && w != 520 ? .5 : 0.;
        d.stretch = 3.25;
        d.sigma = .08;
        d.ms = d.qgate = 0;
        d.arMargin = -1;
        Plane y(w, h), u(cw, ch), v(cw, ch);
        for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i)
                y.at(i, j) = (32 + 128 * ((3*i + j) % 29 < 14) + (7*i + 13*j) % 37) / 256.f;
        const auto full = buildGuideMaps(y, y, cw, ch, 2, c.ry, d.shiftX, d.shiftY,
                                         nullptr, -1, nullptr, d.area);
        for (int j = 0; j < ch; ++j)
            for (int i = 0; i < cw; ++i) {
                u.at(i, j) = full.lc.at(i, j) * .5f - .25f;
                v.at(i, j) = -u.at(i, j) * .75f;
            }
        const auto ax = cachedChromaAxis(&d, w, ow, 2, d.shiftX);
        const auto ay = cachedChromaAxis(&d, h, oh, c.ry, d.shiftY);
        Plane baseU(ow, oh), baseV(ow, oh);
        plainChroma(&d, u, v, y, full, w, h, cw, ch, baseU, baseV);
        for (bool sparse : {false, true}) {
            d.sparse = sparse;
            auto fail = [&](const char *what, int x = -1, int row = -1) {
                std::fprintf(stderr, "tensor %s at (%d,%d), %dx%d -> %dx%d ry=%d sparse=%d\n",
                             what, x, row, w, h, ow, oh, c.ry, int(sparse));
                return false;
            };
            const auto maps = buildGuideMaps(y, y, cw, ch, 2, c.ry, d.shiftX, d.shiftY,
                                             nullptr, sparse ? d.sigma : -1, nullptr, d.area, same);
            if (maps.jxx.h != (same ? 0 : h) || maps.jxy.h != maps.jxx.h || maps.jyy.h != maps.jxx.h)
                return fail("storage");
            if (same && !sparse) {
                TensorRows rows;
                GuideMaps band;
                for (int j = 0; j < h; ++j) {
                    const int top = ay->lumaBilin.i0[j];
                    const int first = rows.prepare(y, band, top, nullptr, nullptr);
                    for (int k = top; k <= std::min(top + 1, h - 1); ++k)
                        for (auto field : {&GuideMaps::jxx, &GuideMaps::jxy, &GuideMaps::jyy})
                            if (k < first || k - first >= (band.*field).h ||
                                std::memcmp((full.*field).row(k), (band.*field).row(k - first),
                                            size_t(w) * sizeof(float)))
                                return fail("band", -1, k);
                }
            }
            SparseWorkset work;
            if (sparse) {
                if (maps.trustSeed != buildTrustMask(full, w, h, d.sigma, 0))
                    return fail("seed");
                // Force empty rows, a one-pixel tail, a band overlap and a
                // jump to the bottom edge independently of mask dilation.
                std::vector<uint8_t> mask(size_t(w) * h);
                for (int j : {0, 8, 9, h - 1}) {
                    if (j >= h || h == 1) continue;
                    auto *row = mask.data() + size_t(j) * w;
                    row[0] = row[w-1] = 1;
                    std::fill(row + 3, row + w - 7, uint8_t{1});
                }
                work = buildSparseWorkset(std::move(mask), w, h, ow, oh, *ax, *ay, cw, ch, false);
            }
            const auto *ws = sparse ? &work : nullptr;
            const auto *mask = sparse ? work.mask.data() : nullptr;
            auto af = buildAffineMaps(&d, y, u, v, cw, ch, 2, c.ry, nullptr, &full, ws);
            buildDetailMap(&d, y, cw, ch, 2, c.ry, af);
            Plane refU = baseU, refV = baseV, outU(ow, oh), outV(ow, oh);
            detailTransfer(&d, refU, refV, af, full, *ax, *ay, mask, w, h, ws);
            outU.fill(NAN);
            outV.fill(NAN);
            // Resized output must still interpolate the full source tensor.
            detailTransfer(&d, outU, outV, af, maps, *ax, *ay, mask, w, h, ws,
                           nullptr, &u, &v, same ? &y : nullptr);
            bool changed = false;
            for (int j = 0; j < oh; ++j)
                for (int i = 0; i < ow; ++i) {
                    if (!std::isfinite(outU.at(i, j)) || !std::isfinite(outV.at(i, j)) ||
                        std::memcmp(outU.row(j) + i, refU.row(j) + i, sizeof(float)) ||
                        std::memcmp(outV.row(j) + i, refV.row(j) + i, sizeof(float)))
                        return fail("output", i, j);
                    if (outU.at(i, j) != baseU.at(i, j) || outV.at(i, j) != baseV.at(i, j)) {
                        if (sparse && !mask[size_t(j * h / oh) * w + i * w / ow])
                            return fail("inactive pixel", i, j);
                        changed = true;
                    }
                }
            if (!changed && (!sparse || work.activeOutputPixels))
                return fail("missing correction");
        }
    }
    return true;
}

// A nearly neutral pre-BP pixel can differ by one rounding step across
// backends. Neither a sign change nor a signed zero should flip the guard.
static bool checkFringeGuard() {
    for (float before : {-.05f, -1e-9f, -0.f, 0.f, 1e-9f, .05f})
        for (float after : {-.1f, -.02f, 0.f, .02f, .1f})
            for (float w : {0.f, .6f, 1.f}) {
                const float guarded = after - fringeDelta(before, after, w, true, false);
                const float limit = std::copysign(std::min(std::abs(before), std::abs(after)), after);
                if (std::abs(guarded - ((1.f - w) * after + w * limit)) > 2e-8f) return false;
                if (fringeDelta(before, after, w, false, false) != 0.f) return false;
            }
    return true;
}

// Verify a single proposed subtraction against a dense area projection.
// This includes the first and last editable pixels of a narrow frame.
static bool checkFringeBudget() {
    constexpr int w = 12, h = 10;
    auto high = [](int x, int y) { return .001f * (3 * x - 2 * y); };
    auto low = [](int x, int y) { return .002f * (2 * x - y); };
    auto coverage = [](float distance) {
        return .5f * std::clamp(1.5f - std::abs(distance), 0.f, 1.f);
    };
    for (float sx : {-.5f, 0.f})
        for (float sy : {-.5f, 0.f, .5f})
            for (int y = 1; y < h - 1; ++y)
                for (int x = 1; x < w - 1; ++x)
                    for (float delta : {-.09f, .02f, .12f}) {
                        float expected = 1.f;
                        for (int j = 0; j < h / 2; ++j)
                            for (int i = 0; i < w / 2; ++i) {
                                float prediction = 0.f, change = 0.f;
                                for (int r = -1; r <= h; ++r)
                                    for (int c = -1; c <= w; ++c) {
                                        const float weight = coverage(c - (2*i + .5f + sx))
                                                           * coverage(r - (2*j + .5f + sy));
                                        prediction += weight * high(std::clamp(c, 0, w-1), std::clamp(r, 0, h-1));
                                        if (c == x && r == y) change += weight * delta;
                                    }
                                if (change == 0.f) continue;
                                const float error = prediction - low(i, j);
                                const float limit = std::abs(error) + 2.f / 255.f;
                                const float bound = (error + std::copysign(limit, change)) / change;
                                expected = std::min(expected, bound);
                            }
                        const float actual = fringeResidualScale(x, y, w, h, sx, sy, delta, high, low);
                        if (!(std::abs(expected - actual) < 1e-5f)) return false;
                    }
    return true;
}

// The predictor is only an upper bound. Compare against an exhaustive
// search on periodic ties, partial blocks, a pan and a change of motion.
static bool checkMotionSearch() {
    constexpr int w = 69, h = 55, block = 16;
    Plane cur(w, h), ref(w, h);
    for (int mode : {0, 1, 2}) {
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                cur.at(x, y) = (mode ? (11*x + 21*y + x*y) % 237 : (x + y) % 4) / 256.f;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int shift = mode == 2 && x > 40 ? -2 : 3;
                ref.at(x, y) = cur.at(x - shift, y + (mode ? 1 : 0));
            }
        for (int radius : {0, 1, 3, 6, 11}) {
            std::vector<int16_t> mx, my;
            std::vector<float> quality;
            int bw, bh;
            blockMatch(cur, ref, block, radius, .02f, mx, my, quality, bw, bh);
            for (int y = 0; y < h; y += block)
                for (int x = 0; x < w; x += block) {
                    const int nx = std::min(block, w-x), ny = std::min(block, h-y);
                    auto sad = [&](int dx, int dy) {
                        float cost = 0;
                        for (int j = 0; j < ny; j += 2)
                            for (int i = 0; i < nx; i += 2)
                                cost += std::abs(cur.at(x+i, y+j) - ref.at(x+i+dx, y+j+dy));
                        return cost;
                    };
                    const float zero = sad(0, 0);
                    float best = zero;
                    int u = 0, v = 0;
                    for (int dy = std::max(-radius, -y); dy <= std::min(radius, h-y-ny); ++dy)
                        for (int dx = std::max(-radius, -x); dx <= std::min(radius, w-x-nx); ++dx) {
                            const float cost = sad(dx, dy);
                            if (cost < best || (cost == best && std::abs(dx) + std::abs(dy) <
                                                               std::abs(u) + std::abs(v))) {
                                best = cost;
                                u = dx;
                                v = dy;
                            }
                        }
                    if (zero - best <= .1f * .02f * (((nx+1)/2) * ((ny+1)/2)))
                        u = v = 0;
                    const int index = y / block * bw + x / block;
                    if (mx[index] != u || my[index] != v || !std::isfinite(quality[index]))
                        return false;
                }
        }
    }
    return true;
}

int main(int argc, char **argv) {
    const bool raw = argc == 2 && !std::strcmp(argv[1], "--raw");
    if (!raw && !checkTensorBands()) return 5;
    if (!raw && (!checkFringeBudget() || !checkFringeGuard())) return 6;
    if (!raw && !checkGuideTie()) return 7;
    if (!raw && !checkMotionSearch()) return 8;
    // Check CUDA integer unpack even on hosts without a CUDA SDK. Include
    // the entire storage range, not only the nominal codes at each depth.
    for (int bits = 8; bits <= 16; ++bits) {
        const int peak = (1 << bits) - 1;
        const int limit = bits == 8 ? 255 : 65535;
        for (int code = 0; code <= limit; ++code)
            for (const float offset : {0.f, .5f}) {
                const float ref = float(std::fma(double(code), 1. / peak, -double(offset)));
                const float actual = normalizeCode(float(code) - offset * peak, float(peak), 1.f / peak);
                if (std::memcmp(&ref, &actual, sizeof(float))) {
                    std::fprintf(stderr, "unpack mismatch at %d bits, code %d, offset %g\n", bits, code, offset);
                    return 4;
                }
            }
    }
    int projected = 0;
    for (int w : {35, 96, 129}) {
        const int h = 47, W = w * 2, H = h * 2;
        Plane y(W, H), u(w, h), v(w, h);
        auto pattern = [](int x, int j) {
            return (32 + 96 * ((x + j / 2) % 41 < 22) + 48 * (j % 17 > 9) + (x * 3 + j * 7) % 23) / 255.f;
        };
        for (int j = 0; j < H; ++j)
            for (int x = 0; x < W; ++x)
                y.row(j)[x] = pattern(x, j);
        // Fuse explicitly so the scalar and SIMD tests get bit-identical inputs.
        for (int j = 0; j < h; ++j)
            for (int x = 0; x < w; ++x) {
                u.row(j)[x] = std::fma(pattern(2 * x, 2 * j), .6f, -.3f);
                v.row(j)[x] = .25f - pattern(2 * x + 1, 2 * j + 1) * .5f;
            }
        for (double sx : {-.5, 0.})
            for (double sy : {-.5, 0., .5}) {
                LGCRData d;
                d.outW = W;
                d.outH = H;
                d.shiftX = sx;
                d.shiftY = sy;
                d.algo = 7;
                d.sparse = false;
                d.kernel = Kernel::Spline36;
                d.area = d.adaptiveBP = true;
                d.bp = 1;
                d.bpKernel = BPKernel::Adaptive;
                auto gm = buildGuideMaps(y, y, w, h, 2, 2, sx, sy, nullptr, -1, nullptr, true);
                gm.ms = buildMutualGate(gm.lc, u, v, d.sigma);
                Plane a(W, H), b(W, H), activity;
                plainChroma(&d, u, v, y, gm, W, H, w, h, a, b);
                auto af = buildAffineMaps(&d, y, u, v, w, h, 2, 2, nullptr, &gm);
                buildDetailMap(&d, y, w, h, 2, 2, af, nullptr);
                auto ax = cachedChromaAxis(&d, W, W, 2, sx), ay = cachedChromaAxis(&d, H, H, 2, sy);
                detailTransfer(&d, a, b, af, gm, *ax, *ay, nullptr, 0, 0);
                refineCompetingModels(&activity, d, y, u, v, a, b, gm.lc, af, nullptr, nullptr);
                const auto m = estimateDegradation(d, y, u, v);
                if (m.gain > 0) {
                    backProject(m, activity, a, b, u, v, d, nullptr);
                    ++projected;
                }
                for (auto *plane : {&a, &b})
                    for (int j = 0; j < H; ++j) {
                        const float *row = plane->row(j);
                        for (int x = 0; x < W; ++x)
                            if (!std::isfinite(row[x]) || std::abs(row[x]) > .5f)
                                return 1;
                        if (raw && std::fwrite(row, sizeof(float), W, stdout) != size_t(W))
                            return 2;
                    }
            }
    }
    if (!raw)
        std::printf("lanes=%d, BP applied to %d/18 frames\n", NativeBackend::lanes, projected);
    return projected == 18 ? 0 : 3;
}
