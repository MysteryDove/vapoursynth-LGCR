#include "cuda_v4.h"
#include "bp_gain.h"
#include <cuda_runtime.h>

namespace lgcr {
namespace {
__device__ int bound(int i, int n) {
    return min(max(i, 0), n - 1);
}

constexpr int strip = 128;

// Process 26 LR columns (52 HR pixels) per warp. Lanes 1..26 own
// outputs. Lane 0 supplies the left halo. With six taps and an odd
// horizontal start, lane 26's last right tap comes from lane 31.
constexpr int pairsPerWarp = 26;
constexpr int pairsPerBlock = strip / 32 * pairsPerWarp;
template <int Taps>
__device__ float4 projectQuad(const float *src, int width, int height, int first, int y,
                              const BPOperator &f) {
    constexpr unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int sx = first + ((-f.x.start) >> 1) + 1 - Taps + lane;
    const int y0 = (y - f.y.start) / 2 + 1 - Taps;
    const int delta = f.y.start & 1;
    const float *wy = f.ty.weights + y * Taps;
    float a = 0, b = 0;
    if (unsigned(sx) < unsigned(width)) {
#pragma unroll
        for (int j = 0; j < Taps; ++j) {
            if (wy[j] != 0) a = fmaf(src[(y0 + j) * width + sx], wy[j], a);
            if (wy[j + Taps] != 0) b = fmaf(src[(y0 + delta + j) * width + sx], wy[j + Taps], b);
        }
    }
    const int i = bound(first + lane - 1, width);
    const int phase = i >= Taps && i + Taps < width ? (width & ~1) : i * 2;
    const float *wx = f.tx.weights + phase * Taps;
    const bool shifted = f.x.start & 1;
    float4 step{};
    float u = __shfl_up_sync(full, a, 1), v = __shfl_up_sync(full, b, 1);
#pragma unroll
    for (int k = 0; k < Taps; ++k) {
        const float r = __shfl_down_sync(full, a, k), t = __shfl_down_sync(full, b, k);
        if (wx[k] != 0) {
            step.x = fmaf(wx[k], u, step.x);
            step.z = fmaf(wx[k], v, step.z);
        }
        if (wx[Taps + k] != 0) {
            step.y = fmaf(wx[Taps + k], shifted ? r : u, step.y);
            step.w = fmaf(wx[Taps + k], shifted ? t : v, step.w);
        }
        u = r;
        v = t;
    }
    return step;
}

// One thread projects two adjacent HR columns in each plane. A negative
// odd filter start adds one unused leading column to keep float2 aligned.
// Both planes and every HR row start at an even float offset.
constexpr int bpPitch = strip + 16;
template <int Taps>
__device__ float2 projectChroma(const float *src, int width, int x, int y, BPOperator f, int planeSize,
                                float2 *columns) {
    const int offset = f.x.start & 1;
    const int first = int(blockIdx.x) * strip + ((f.x.start - offset) / 2);
    const int y0 = 2 * y + f.y.start;
    const float *wy = f.y.weights + y * Taps;
    const int w = width / 2;
    const auto *pairs = reinterpret_cast<const float2 *>(src);
    for (int k = threadIdx.x; k < strip - 1 + Taps / 2 + offset; k += strip) {
        const int sx = first + k;
        float2 a{}, b{};
        if (unsigned(sx) < unsigned(w)) {
#pragma unroll
            for (int j = 0; j < Taps; ++j) {
                if (wy[j] == 0) continue;
                const int p = (y0 + j) * w + sx;
                const float2 u = pairs[p], v = pairs[planeSize / 2 + p];
                a.x = fmaf(u.x, wy[j], a.x);
                a.y = fmaf(v.x, wy[j], a.y);
                b.x = fmaf(u.y, wy[j], b.x);
                b.y = fmaf(v.y, wy[j], b.y);
            }
        }
        columns[k] = a;
        columns[bpPitch + k] = b;
    }
    __syncthreads();
    float u = 0, v = 0;
    if (x < w) {
        const int phase = (x >= Taps && x + Taps < w) ? w / 2 : x;
        const float *wx = f.x.weights + phase * Taps;
#pragma unroll
        for (int i = 0; i < Taps; ++i) {
            if (wx[i] == 0) continue;
            const int j = i + offset;
            const auto c = columns[threadIdx.x + (j >> 1) + (j & 1) * bpPitch];
            u = fmaf(wx[i], c.x, u);
            v = fmaf(wx[i], c.y, v);
        }
    }
    __syncthreads();
    return make_float2(u, v);
}

// Four adjacent 32x4 tiles cover the same area as four stacked 128x1
// strips. Each tile can reuse one input sample in four vertical dot
// products without changing the tap order.
union BPTile {
    float2 stripColumns[2 * bpPitch];
    // The phase offset 48 maps the odd lanes to the other 16 banks.
    float column[4][2][96];
};

template <int Taps>
__device__ __forceinline__ float2 projectTile(const float *src, int w, int n, int x0, int y0,
                                              const BPOperator &f, BPTile &tile) {
    const int t = threadIdx.x, top = 2 * y0 + f.y.start;
    // Only complete, untruncated rows use this path. A fixed 2:1
    // lattice has identical coefficients for all four vertical windows.
    const float *wy = f.y.weights + y0 * Taps;
    constexpr int extra = Taps - 2;
    for (int pass = 0; pass < 2; ++pass) {
        if (pass && t >= 2 * extra) break;
        const int plane = pass ? int(t >= extra) : t / 64;
        const int k = pass ? 64 + t - plane * extra : t % 64;
        const int sx = 2 * x0 + f.x.start + k;
        float a = 0, b = 0, c = 0, d = 0;
        if (unsigned(sx) < unsigned(2 * w)) {
            const float *p = src + plane * (4 * n) + top * (2 * w) + sx;
#pragma unroll
            for (int j = 0; j < Taps + 6; ++j) {
                const float v = p[j * (2 * w)];
                if (j < Taps && wy[j] != 0) a = fmaf(v, wy[j], a);
                if (j >= 2 && j < Taps + 2 && wy[j - 2] != 0) b = fmaf(v, wy[j - 2], b);
                if (j >= 4 && j < Taps + 4 && wy[j - 4] != 0) c = fmaf(v, wy[j - 4], c);
                if (j >= 6 && wy[j - 6] != 0) d = fmaf(v, wy[j - 6], d);
            }
        }
        const int slot = k / 2 + (k & 1) * 48;
        tile.column[0][plane][slot] = a;
        tile.column[1][plane][slot] = b;
        tile.column[2][plane][slot] = c;
        tile.column[3][plane][slot] = d;
    }
    __syncthreads();
    const int lane = t & 31, x = x0 + lane;
    float2 out{};
    if (x < w) {
        const int phase = x >= Taps && x + Taps < w ? w / 2 : x;
        const float *wx = f.x.weights + phase * Taps;
#pragma unroll
        for (int i = 0; i < Taps; ++i) {
            if (wx[i] == 0) continue;
            const int slot = lane + i / 2 + (i & 1) * 48;
            out.x = fmaf(wx[i], tile.column[t / 32][0][slot], out.x);
            out.y = fmaf(wx[i], tile.column[t / 32][1][slot], out.y);
        }
    }
    __syncthreads();
    return out;
}

__global__ void residual(BPLaunch b, const float *data, float *ru, float *rv, const float *model,
                         const float *observed, int firstRow) {
    const int w = b.width, h = b.height, n = w * h;
    const int row = firstRow + blockIdx.y;
    // HR access spans [2*base-6,2*base+12] at most. All four
    // blocks in a group take the same branch, even at the bottom.
    const int base = row & ~3;
    const bool tiled = base >= 4 && base + 7 <= h && (b.sy == 0.f || b.sy == -.5f || b.sy == .5f);
    const int x0 = blockIdx.x * strip + (tiled ? (row & 3) * 32 : 0);
    if (x0 >= w) return;
    const int x = x0 + (tiled ? int(threadIdx.x & 31) : int(threadIdx.x));
    const int y = tiled ? base + int(threadIdx.x / 32) : row;
    const int p = y * w + x;
    __shared__ BPTile tile;
    if (model && model[2] <= 0) return;
    const float *u = observed, *v = u + n;
    float du = 0, dv = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i >= b.count) break;
        auto f = b.filters[i];
        if (model) {
            f.weight = i == 0 ? 1 - model[0] - model[1] : model[i - 1];
            if (f.weight <= 0) continue;
        }
        float2 prediction;
        if (tiled)
            prediction = f.x.taps == 12 ? projectTile<12>(data, w, n, x0, base, f, tile)
                                        : projectTile<4>(data, w, n, x0, base, f, tile);
        else
            prediction = f.x.taps == 12 ? projectChroma<12>(data, 2 * w, x, y, f, 4 * n, tile.stripColumns)
                                        : projectChroma<4>(data, 2 * w, x, y, f, 4 * n, tile.stripColumns);
        const float pu = prediction.x, pv = prediction.y;
        if (x < w) {
            du += f.weight * (u[p] - pu);
            dv += f.weight * (v[p] - pv);
        }
    }
    if (x >= w) return;
    float g = 1;
    if (b.attenuate) {
        const int l = x ? p - 1 : p, r = x + 1 < w ? p + 1 : p;
        const int t = y ? p - w : p, d = y + 1 < h ? p + w : p;
        const float prior = b.activity ? data[10 * n + p] : 0;
        auto gain = [&](auto local, auto bleed) {
            return residualGain<decltype(local)::value, decltype(bleed)::value>(
                model ? model[0] : b.lanczos, prior, du, dv, u[p], u[l], u[r], u[t], u[d], v[p], v[l], v[r],
                v[t], v[d]);
        };
        if (b.local)
            g = b.bleed ? gain(std::true_type{}, std::true_type{})
                        : gain(std::true_type{}, std::false_type{});
        else
            g = b.bleed ? gain(std::false_type{}, std::true_type{})
                        : gain(std::false_type{}, std::false_type{});
    }
    ru[p] = g * du;
    rv[p] = g * dv;
}

__device__ float2 blend(float2 a, float2 b, float t) {
    return make_float2(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y));
}

// The full pipeline writes directly to the output surfaces, so even a
// zero gain requires a store.
template <class T> struct Output {
    Surface uv[2];
    float peak;
    __device__ void operator()(int plane, int x, int y, float value) const {
        // Static indices keep the two surface descriptors in parameter
        // space instead of spilling the entire array to thread-local memory.
        unsigned char *data = plane ? uv[1].data : uv[0].data;
        const auto pitch = plane ? uv[1].pitch : uv[0].pitch;
        T *row = reinterpret_cast<T *>(data + y * pitch);
        if constexpr (sizeof(T) == 4)
            row[x] = value;
        else
            row[x] = T(fminf(peak, fmaxf(0.f, __fmaf_rn(value, peak, .5f * peak) + .5f)));
    }
};
template <typename T, bool SparseFinish>
__global__ void update(BPLaunch b, const float *data, const float *residuals, const float *model,
                       const float *observed, Output<T> dst, const unsigned *marked, float *projected,
                       int firstRow) {
    const int lane = threadIdx.x & 31;
    const int first = int(blockIdx.x * blockDim.x + threadIdx.x) / 32 * pairsPerWarp;
    const int w = b.width, h = b.height, n = w * h, j = firstRow + blockIdx.y, plane = blockIdx.z;
    if (first >= w) return;
    const int i = first + lane - 1, x = 2 * i, y = 2 * j;
    const bool output = lane > 0 && lane <= pairsPerWarp && i < w;
    const int p = plane * 2 * n + y * w + i;
    const auto *pairs = reinterpret_cast<const float2 *>(data);
    auto store = [&](float2 top, float2 bottom) {
        // The fringe correction needs both projected channels before
        // quantization. Stage only marked blocks, leaving their original
        // samples intact even when the float output aliases data.
        if constexpr (SparseFinish) {
            if (marked[j * gridDim.x + blockIdx.x]) {
                auto *out = reinterpret_cast<float2 *>(projected);
                out[p] = top;
                out[p + w] = bottom;
                return;
            }
        }
        dst(plane, x, y, top.x);
        dst(plane, x + 1, y, top.y);
        dst(plane, x, y + 1, bottom.x);
        dst(plane, x + 1, y + 1, bottom.y);
    };
    if (model && model[2] <= 0) {
        if (output) store(pairs[p], pairs[p + w]);
        return;
    }
    float4 step{};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (k >= b.count) break;
        auto f = b.filters[k];
        if (model) {
            f.weight = k == 0 ? 1 - model[0] - model[1] : model[k - 1];
            if (f.weight <= 0) continue;
        }
        const float *src = residuals + plane * n;
        const float4 c =
            f.tx.taps == 6 ? projectQuad<6>(src, w, h, first, y, f) : projectQuad<2>(src, w, h, first, y, f);
        step.x = fmaf(f.weight, c.x, step.x);
        step.y = fmaf(f.weight, c.y, step.y);
        step.z = fmaf(f.weight, c.z, step.z);
        step.w = fmaf(f.weight, c.w, step.w);
    }
    float2 z00{}, z01{}, z10{}, z11{};
    if (b.margin >= 0) {
        // Lane l needs the range at first+l-1, plus both adjacent ranges.
        // Load one column starting at first-2. Lanes 0..27 can gather
        // their three columns from lanes l..l+2 without another LR load.
        const float *src = observed + plane * n;
        const int col = bound(first + lane - 2, w);
        auto row = [&](int y) {
            const float a = src[bound(y, h) * w + col];
            const float b = __shfl_down_sync(0xffffffffu, a, 1);
            const float c = __shfl_down_sync(0xffffffffu, a, 2);
            return make_float2(fminf(fminf(1e30f, a), fminf(b, c)), fmaxf(fmaxf(-1e30f, a), fmaxf(b, c)));
        };
        auto merge = [](float2 a, float2 b) { return make_float2(fminf(a.x, b.x), fmaxf(a.y, b.y)); };
        const float2 a = row(j - 2), b0 = row(j - 1), c0 = row(j), d = row(j + 1), e = row(j + 2);
        const float2 mid = merge(merge(b0, c0), d);
        const float2 above = j == 0 ? mid : merge(a, merge(b0, c0));
        const float2 below = j == h - 1 ? mid : merge(merge(c0, d), e);
        auto edges = [&](float2 other, float fy, float2 &l, float2 &r) {
            const float2 c = blend(mid, other, fy);
            const auto left =
                make_float2(__shfl_up_sync(0xffffffffu, c.x, 1), __shfl_up_sync(0xffffffffu, c.y, 1));
            const auto right =
                make_float2(__shfl_down_sync(0xffffffffu, c.x, 1), __shfl_down_sync(0xffffffffu, c.y, 1));
            l = blend(c, i == 0 ? c : left, b.sx == 0 ? .25f : 0.f);
            r = blend(c, i == w - 1 ? c : right, b.sx == 0 ? .25f : .5f);
        };
        edges(above, b.sy == 0 ? .25f : (b.sy < 0 ? 0.f : .5f), z00, z01);
        edges(below, b.sy == 0 ? .25f : (b.sy < 0 ? .5f : 0.f), z10, z11);
    }
    if (!output) return;
    const float2 top = pairs[p], bottom = pairs[p + w];
    const float amount = model ? b.step * model[2] : b.step;
    auto apply = [&](float base, float t, float2 z) {
        const float value = fmaf(amount, t, base);
        if (b.margin >= 0)
            return fminf(fmaxf(base, z.y + b.margin), fmaxf(fminf(base, z.x - b.margin), value));
        return value;
    };
    const float2 u = make_float2(apply(top.x, step.x, z00), apply(top.y, step.y, z01));
    const float2 v = make_float2(apply(bottom.x, step.z, z10), apply(bottom.y, step.w, z11));
    store(u, v);
}
} // namespace
} // namespace lgcr
#include "cuda_v4.cuh"
#include "cuda_motion.cuh"
#include "cuda_fusion.cuh"
