#include "lgcr.h"

#include <algorithm>
#include <cassert>
#include <cmath>

using namespace lgcr;

namespace {

ChromaAxis makeAxis(int outputs, int source) {
    ChromaAxis axis;
    axis.n = outputs;
    axis.chromaBilin.n = outputs;
    axis.chromaBilin.i0.resize(outputs);
    axis.chromaBilin.f.resize(outputs);
    for (int x = 0; x < outputs; ++x) {
        const float position = (x + 0.5f) * source / outputs - 0.5f;
        const int raw = int(std::floor(position));
        axis.chromaBilin.i0[x] = source == 1 ? 0 : std::clamp(raw, 0, source - 2);
        axis.chromaBilin.f[x] = position - raw;
    }
    return axis;
}

void testAreaCenters() {
    Plane ramp(32, 24);
    for (int y = 0; y < ramp.h; ++y)
        for (int x = 0; x < ramp.w; ++x)
            ramp.row(y)[x] = float(x + 32 * y);
    for (double sx : {-0.5, 0.0})
        for (double sy : {-0.5, 0.0, 0.5}) {
            const Plane down = areaGuide(ramp, 16, 12, sx, sy, nullptr);
            for (int y = 1; y < 11; ++y)
                for (int x = 1; x < 15; ++x) {
                    const double expected = 2*x + 0.5 + sx + 32*(2*y + 0.5 + sy);
                    assert(std::abs(down.row(y)[x] - expected) < 1e-5);
                }
        }
}

void testGuideStrips() {
    FrameScratchAllocator scratch;
    for (int cw : {1, 3, 8, 19, 207}) {
        Plane y(2 * cw, 18);
        for (int j = 0; j < y.h; ++j)
            for (int i = 0; i < y.w; ++i)
                y.row(j)[i] = std::sin(.31f*i + .81f*j);
        for (double shift : {-.5, 0., .5}) {
            const Plane ref = areaGuide(y, cw, 9, shift, 0, nullptr);
            const Plane strip = areaGuide(y, cw, 9, shift, 0, &scratch, true);
            for (int j = 0; j < ref.h; ++j)
                for (int i = 0; i < cw; ++i)
                    assert(ref.at(i, j) == strip.at(i, j));

            // Affine pruning relies on this bound, including clipped ends.
            const auto taps = buildWeights(y.w, cw, Kernel::Bicubic, 0, .6, 2, shift);
            for (int i = 0; i < cw; ++i) {
                double norm = 0;
                for (int k = 0; k < taps.sup; ++k)
                    norm += std::abs(taps.w[i * taps.sup + k]);
                assert(norm < 1.23);
            }
        }
    }
}

#if LGCR_SIMD
void testP16GuideStrips() {
    FrameScratchAllocator scratch;
    // Cross strip boundaries with a padded input pitch, partial SIMD
    // vectors and a two-row tail that needs the last clamped Sobel row.
    for (int w : {2, 32, 70}) {
        const int pitch = w + 5;
        for (int h : {2, 8, 10, 22, 34}) {
            std::vector<uint16_t> pixels(pitch * h, 65535);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    pixels[y * pitch + x] = uint16_t((x / 9 + y / 8) % 2 * 55000 + x * 71 + y * 19);
            const auto *src = reinterpret_cast<const uint8_t *>(pixels.data());
            const ptrdiff_t stride = pitch * sizeof(uint16_t);
            Plane ref(w, h), actual(w, h);
            planeToFloat<uint16_t>(src, stride, ref, w, h, 1. / 65535, 0.);
            for (double sx : {-.5, 0.}) {
                actual.fill(-1.f);
                const auto want = buildGuideMaps(ref, ref, w/2, h/2, 2, 2, sx, 0,
                                                 nullptr, .01, &scratch, true, true, true);
                const auto got = buildP16GuideMaps(actual, src, stride, sx, .01, &scratch);
                assert(got.trustSeed == want.trustSeed);
                for (int y = 0; y < h; ++y)
                    assert(std::equal(ref.row(y), ref.row(y) + w, actual.row(y)));
                for (int y = 0; y < h/2; ++y)
                    assert(std::equal(want.lc.row(y), want.lc.row(y) + w/2, got.lc.row(y)));
            }
        }
    }
}
#endif

void testRegionalReduction() {
    Plane source(414, 206), tmp(207, 206), expected(207, 103), region(207, 103);
    for (int y = 0; y < source.h; ++y)
        for (int x = 0; x < source.w; ++x)
            source.row(y)[x] = std::sin(0.31f*x + 0.81f*y);
    const auto tx = buildWeights(source.w, tmp.w, Kernel::Lanczos, 3, 0, 3, -.5);
    const auto ty = buildWeights(source.h, expected.h, Kernel::Lanczos, 3, 0, 3, 0);
    resampleH(source, tmp, tx);
    resampleV(tmp, expected, ty);
    for (int left : {0, 94, 190}) {
        const int right = std::min(left+100, 207);
        tmp.fill(-100);
        region.fill(-100);
        resampleRegion(source, tmp, region, tx, ty, left, 46, right, 103);
        for (int y = 46; y < 103; ++y)
            for (int x = left; x < right; ++x)
                assert(region.row(y)[x] == expected.row(y)[x]);
    }
}

void testMaskAndSpans() {
    const int width = 8, height = 4, chromaWidth = 4, chromaHeight = 2;
    std::vector<uint8_t> mask(size_t(width) * height, 0);
    for (int x = 1; x < 4; ++x)
        mask[size_t(1) * width + x] = 1;
    for (int x = 5; x < 8; ++x)
        mask[size_t(3) * width + x] = 1;
    const ChromaAxis ax = makeAxis(width, chromaWidth);
    const ChromaAxis ay = makeAxis(height, chromaHeight);
    const SparseWorkset workset = buildSparseWorkset(
        mask, width, height, width, height, ax, ay, chromaWidth, chromaHeight);

    const SparseWorkset spansOnly = buildSparseWorkset(
        mask, width, height, width, height, ax, ay, chromaWidth, chromaHeight, false);
    assert(spansOnly.outputIndices.empty());
    assert(spansOnly.activeOutputPixels == workset.activeOutputPixels);
    assert(spansOnly.outputRowOffsets == workset.outputRowOffsets);
    assert(spansOnly.chromaMask == workset.chromaMask);
    assert(spansOnly.chromaRowOffsets == workset.chromaRowOffsets);
    assert(workset.activeOutputPixels == 6);
    assert(workset.outputSpans.size() == 2);
    assert(workset.outputSpans[0].begin == 1 && workset.outputSpans[0].end == 4);
    assert(workset.outputSpans[1].begin == 5 && workset.outputSpans[1].end == 8);
    assert(workset.outputRowOffsets[0] == 0 && workset.outputRowOffsets[1] == 0);
    assert(workset.outputRowOffsets[2] == 1 && workset.outputRowOffsets[4] == 2);
    assert(workset.outputIndexRowOffsets[0] == 0 &&
           workset.outputIndexRowOffsets[1] == 0);
    assert(workset.outputIndexRowOffsets[2] == 3 &&
           workset.outputIndexRowOffsets[4] == 6);
    assert(workset.outputIndices.front() == 9 && workset.outputIndices.back() == 31);
    assert(!workset.outputDenseFallback());
    assert(workset.activeChromaPixels == size_t(std::count(
        workset.chromaMask.begin(), workset.chromaMask.end(), uint8_t{1})));

    std::fill(mask.begin(), mask.end(), 1);
    const SparseWorkset dense = buildSparseWorkset(
        mask, width, height, width, height, ax, ay, chromaWidth, chromaHeight);
    assert(dense.outputDenseFallback());
    assert(dense.chromaDenseFallback());

    std::fill(mask.begin(), mask.end(), 0);
    std::fill(mask.begin(), mask.begin() + mask.size() / 2, 1);
    const SparseWorkset half = buildSparseWorkset(
        mask, width, height, width, height, ax, ay, chromaWidth, chromaHeight);
    assert(half.activeOutputPixels * 2 == mask.size());
    assert(half.outputDenseFallback());
}

void testTrustDilation() {
    GuideMaps maps;
    maps.jxx = Plane(9, 7);
    maps.jyy = Plane(9, 7);
    maps.jxx.fill(0.0f);
    maps.jyy.fill(0.0f);
    maps.jxx.at(4, 3) = 1.0f;
    const auto mask = buildTrustMask(maps, 9, 7, 0.1, 2);
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 9; ++x)
            assert(bool(mask[size_t(y) * 9 + x]) ==
                   (std::abs(x - 4) <= 2 && std::abs(y - 3) <= 2));
}

void testTrustWorkset() {
    auto sameSpan = [](SparseSpan a, SparseSpan b) {
        return a.begin == b.begin && a.end == b.end;
    };
    // Cover the delayed first and last rows and the 8-bit lifetime limit.
    constexpr int w = 70;
    const auto ax = makeAxis(w, w / 2);
    for (int h : {1, 34, 578}) {
        const int ch = (h + 1) / 2;
        const auto ay = makeAxis(h, ch);
        std::vector<uint8_t> seed(w * h);
        seed.front() = seed.back() = 1;
        seed[(h / 2) * w + w - 1] = 1;
        seed[(h / 2) * w + 31] = 1;
        for (int radius : {0, 1, 14, 127, 128, 320}) {
            const auto ref = buildSparseWorkset(dilateTrustMask(seed, w, h, radius, nullptr),
                                                w, h, w, h, ax, ay, w / 2, ch, false);
            const auto got = buildTrustWorkset(seed, w, h, radius, ax, ay, w / 2, ch);
            assert(got.mask.empty() && got.outputIndices.empty());
            assert(got.outputWidth == w && got.outputHeight == h);
            assert(got.chromaWidth == w / 2 && got.chromaHeight == ch);
            assert(got.activeOutputPixels == ref.activeOutputPixels);
            assert(got.activeChromaPixels == ref.activeChromaPixels);
            assert(got.outputRowOffsets == ref.outputRowOffsets);
            assert(got.outputIndexRowOffsets == ref.outputIndexRowOffsets);
            assert(got.chromaRowOffsets == ref.chromaRowOffsets);
            assert(got.chromaMask == ref.chromaMask);
            assert(std::equal(got.outputSpans.begin(), got.outputSpans.end(),
                              ref.outputSpans.begin(), ref.outputSpans.end(), sameSpan));
            assert(std::equal(got.chromaSpans.begin(), got.chromaSpans.end(),
                              ref.chromaSpans.begin(), ref.chromaSpans.end(), sameSpan));
        }
    }
}

void testFusedTrustSeed() {
    Plane y(9, 7);
    y.fill(0.0f);
    for (int py = 0; py < y.h; ++py)
        for (int px = 4; px < y.w; ++px)
            y.at(px, py) = 1.0f;
    const GuideMaps fused = buildGuideMaps(
        y, y, 9, 7, 1.0, 1.0, 0.0, 0.0, nullptr, 0.1);
    GuideMaps fallback = fused;
    fallback.trustSeed.clear();
    const auto fusedMask = buildTrustMask(fused, 9, 7, 0.1, 2);
    const auto fallbackMask = buildTrustMask(fallback, 9, 7, 0.1, 2);
    assert(fusedMask == fallbackMask);
}

void testMutualRoi() {
    constexpr int output = 16, chroma = 8;
    const ChromaAxis ax = makeAxis(output, chroma);
    const ChromaAxis ay = makeAxis(output, chroma);
    std::vector<uint8_t> mask(size_t(output) * output, 0);
    for (int y = 3; y < 13; ++y)
        for (int x = 6; x < 10; ++x)
            mask[size_t(y) * output + x] = 1;
    const SparseWorkset workset = buildSparseWorkset(
        mask, output, output, output, output, ax, ay, chroma, chroma);

    Plane lc(chroma, chroma), u(chroma, chroma), v(chroma, chroma);
    for (int y = 0; y < chroma; ++y)
        for (int x = 0; x < chroma; ++x) {
            const float edge = x >= 4 ? 1.0f : 0.0f;
            lc.at(x, y) = 0.2f + 0.3f * edge + 0.01f * y;
            u.at(x, y) = -0.2f + 0.4f * edge;
            v.at(x, y) = 0.25f - 0.35f * edge;
        }
    const Plane dense = buildMutualGate(lc, u, v, 0.01);
    const Plane sparse = buildMutualGate(
        lc, u, v, 0.01, workset.chromaMask.data(), chroma, &workset);
    for (int y = 0; y < chroma; ++y)
        for (int x = 0; x < chroma; ++x)
            if (workset.chromaMask[size_t(y) * chroma + x])
                assert(std::fabs(dense.at(x, y) - sparse.at(x, y)) <= 1e-6f);
}

void testWorkspaceBudget() {
    auto pool = std::make_shared<FrameWorkspacePool>(1024);
    {
        auto lease = pool->acquire(2);
        lease.get().sourceY.resizeDiscard(8, 8);
        assert(lease.get().retainedBytes() <= 1024);
    }
    {
        auto lease = pool->acquire(2);
        assert(lease.get().retainedBytes() != 0);
        lease.get().sourceY.resizeDiscard(64, 64);
        assert(lease.get().retainedBytes() > 1024);
    }
    {
        auto lease = pool->acquire(2);
        assert(lease.get().retainedBytes() == 0);
    }
}

void testSharedIdleBudget() {
    // Two workspaces fit in the pool even if the host advertises 32 workers.
    auto fill = [](FrameWorkspace &workspace) {
        workspace.sourceY.resizeDiscard(8, 8);
        auto temp = workspace.scratch.acquire(8, 8);
    };
    FrameWorkspace sample;
    fill(sample);
    const size_t bytes = sample.retainedBytes();
    auto pool = std::make_shared<FrameWorkspacePool>(2 * bytes);
    {
        auto a = pool->acquire(32);
        auto b = pool->acquire(32);
        auto c = pool->acquire(32);
        fill(a.get());
        fill(b.get());
        fill(c.get());
    }
    // The excess lease must not displace a reusable workspace with an empty one.
    auto a = pool->acquire(32);
    auto b = pool->acquire(32);
    auto c = pool->acquire(32);
    assert(a.get().retainedBytes() == bytes);
    assert(b.get().retainedBytes() == bytes);
    assert(c.get().retainedBytes() == 0);
}

void testWorkspaceReuseOrder() {
    auto fill = [](FrameWorkspace &workspace) {
        workspace.sourceY.resizeDiscard(16, 16);
        workspace.sourceU.resizeDiscard(8, 8);
    };
    FrameWorkspace sample;
    fill(sample);
    const size_t full = sample.retainedBytes();
    const size_t partial = sample.sourceU.retainedBytes();
    auto pool = std::make_shared<FrameWorkspacePool>(full + partial);
    {
        auto a = pool->acquire(2);
        auto b = pool->acquire(2);
        fill(a.get());
        fill(b.get());
    }
    // The last return lost its luma plane. Serial requests should reuse
    // the complete workspace even if the host still reports two workers.
    for (int i = 0; i < 3; ++i) {
        auto lease = pool->acquire(2);
        assert(lease.get().retainedBytes() == full);
    }
    {
        auto a = pool->acquire(2);
        auto b = pool->acquire(2);
        assert(a.get().retainedBytes() == full);
        assert(b.get().retainedBytes() == partial);
    }
    {
        auto a = pool->acquire(1);
        auto b = pool->acquire(1);
        assert(a.get().retainedBytes() == full);
        assert(b.get().retainedBytes() == 0);
        // A smaller lease returns before the larger one under the new limit.
        b.get().sourceU.resizeDiscard(8, 8);
    }
    auto a = pool->acquire(2);
    auto b = pool->acquire(2);
    assert(a.get().retainedBytes() == full);
    assert(b.get().retainedBytes() == 0);
}

void testScratchSizeClasses() {
    FrameScratchAllocator scratch;
    {
        Plane first = scratch.acquire(17, 9);
        assert(first.retainedBytes() >= size_t(17 * 9) * sizeof(float));
        assert(scratch.retainedBytes() == 0);
        first.fill(3.0f);
    }
    const size_t retained = scratch.retainedBytes();
    assert(retained != 0 && scratch.largestBytes() == retained);
    {
        Plane reused = scratch.acquire(17, 8);
        assert(scratch.retainedBytes() == 0);
        reused.fill(4.0f);
    }
    assert(scratch.retainedBytes() == retained);
    assert(scratch.releaseLargest());
    assert(scratch.retainedBytes() == 0);

    FrameWorkspace workspace;
    {
        Plane cached = workspace.scratch.acquire(64, 64);
    }
    assert(workspace.retainedBytes() != 0);
    workspace.trimTo(0);
    assert(workspace.retainedBytes() == 0);
}

} // namespace

int main() {
    testAreaCenters();
    testGuideStrips();
#if LGCR_SIMD
    testP16GuideStrips();
#endif
    testRegionalReduction();
    testMaskAndSpans();
    testTrustDilation();
    testTrustWorkset();
    testFusedTrustSeed();
    testMutualRoi();
    testWorkspaceBudget();
    testSharedIdleBudget();
    testWorkspaceReuseOrder();
    testScratchSizeClasses();
}
