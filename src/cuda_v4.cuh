// Included by cuda_bp.cu to keep the v4 pipeline and projection kernels in one translation unit.
#include <math_constants.h>
#include "cuda_v4.h"
#include "cuda_moments.cuh"
#include "fit.h"
#include "fringe_common.h"
#include <algorithm>
#include <type_traits>
namespace lgcr {
namespace {
struct Grid {
    int x, y, w, h, p;
    __device__ Grid(int width, int height)
        : x(blockIdx.x * blockDim.x + threadIdx.x), y(blockIdx.y * blockDim.y + threadIdx.y), w(width),
          h(height), p(y * w + x) {}
    __device__ bool outside() const { return x >= w || y >= h; }
};
__device__ float clip(float a, float l, float h) {
    return fminf(fmaxf(a, l), h);
}
__device__ float at(const float *s, int w, int h, int x, int y) {
    return s[bound(y, h) * w + bound(x, w)];
}
__device__ float median(float a, float b, float c) {
    return a + b + c - fminf(a, fminf(b, c)) - fmaxf(a, fmaxf(b, c));
}
// Every warp reads 2x64 full-resolution luma samples and both
// corresponding chroma strips. The caller computes the reciprocal once per frame.
template <class T> __global__ void unpack(V4Job j, float *d, float peak, float scale) {
    auto normalize = [&](float x) { return normalizeCode(x, peak, scale); };
    const int w = j.bp.width, h = j.bp.height, n = w * h;
    const int lane = threadIdx.x, x0 = 32 * blockIdx.x, x = x0 + lane;
    const int y = 8 * blockIdx.y + threadIdx.y;
    if (y >= h) return;

#pragma unroll
    for (int row = 0; row < 2; ++row) {
        const int r = y * 2 + row;
        const auto *src = reinterpret_cast<const T *>(j.src[0].data + r * j.src[0].pitch);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int col = 2 * x0 + lane + i * 32;
            if (col < 2 * w) {
                const T raw = src[col];
                j.luma[r * 2 * w + col] = sizeof(T) == 4 ? float(raw) : normalize(float(raw));
            }
        }
    }
    if (x < w) {
#pragma unroll
        for (int k = 1; k <= 2; ++k) {
            const auto *src = reinterpret_cast<const T *>(j.src[k].data + y * j.src[k].pitch);
            d[(7 + k) * n + y * w + x] =
                sizeof(T) == 4 ? float(src[x]) : normalize(float(src[x]) - .5f * peak);
        }
    }
}

template <class T> __global__ void pack(int w, int h, const float *d, Output<T> target) {
    Grid g(w, h);
    if (!g.outside()) target(blockIdx.z, g.x, g.y, d[blockIdx.z * w * h + g.p]);
}
// One warp tests a 64x64 output tile, x in [-32,95], y in [-16,96]
// with stride 16. A dilated seed covers 29 rows, so this cannot miss
// activity even at a clamped edge. With stretch <= 2 the longest path
// is a bilinear coefficient (3 HR) plus its mutual gradient (5 LR).
// Keep clearing skipped tiles since adjacent stencils prefetch the halo.
__global__ void markTiles(int w, int h, const unsigned *mask, unsigned *active) {
    const int lane = threadIdx.x, words = (w + 31) / 32;
    const int x = 2 * int(blockIdx.x) + (lane & 3) - 1;
    const int y = 64 * int(blockIdx.y) + 16 * (lane >> 2) - 16;
    const bool hit = unsigned(x) < unsigned(words) && mask[bound(y, h) * words + x];
    const unsigned selected = __any_sync(0xffffffffu, hit);
    if (lane == 0) active[blockIdx.y * gridDim.x + blockIdx.x] = selected;
}

// Let u=2^-24, M=max |partial|. The local residual r=s+w*x-t of
// a rounded FMA is <= 2uM. FastTwoSum(s,-t) gives s-t=d+e exactly,
// with |e| <= 2uM. The next FMA rounds r-e, of size <= 4uM.
// Rounding that FMA, adding e and then accumulating the residuals
// costs < 20 u^2 M per term (at most five). The original double sum
// tracks the exact prefixes to within 5*2^-52 M. Use 1024 u^2 M as
// guard. Replay whenever the resulting interval does not round uniquely.
// Unrestricted float input uses M >= 2^-88, so a subnormal rounding
// adds at most 2^-150 <= 2^-14 u^2 M; require gradual underflow.
template <int Count> __device__ __forceinline__ float guideTail(float head, const float *w, const float *x) {
    float s = head, err = 0, scale = fabsf(head);
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const float t = __fmaf_rn(w[i], x[i], s);
        const float d = __fsub_rn(s, t);
        const float e = fabsf(s) <= fabsf(t) ? __fsub_rn(s, __fadd_rn(t, d)) : __fsub_rn(__fsub_rn(s, d), t);
        err = __fadd_rn(err, __fadd_rn(e, __fmaf_rn(w[i], x[i], d)));
        scale = fmaxf(scale, fabsf(t));
        s = t;
    }
    // For unrestricted signed input, subnormal operations may add
    // absolute errors below 2^-149 each. A 2^-88 floor makes the
    // guard >= 2^-126, leaving ample room even at tiny magnitudes.
    // Reject large partial sums before relying on the |s - t| bound.
    const float guard = fmaxf(scale, 0x1p-88f) * 0x1p-38f;
    const float lo = __fadd_rn(s, __fadd_rd(err, -guard));
    const float hi = __fadd_rn(s, __fadd_ru(err, guard));
    // In particular for a two-term replay, issue no FP64 work on
    // warps whose rounding bounds are conclusive.
    const bool safe = scale <= 0x1p120f && fabsf(lo) <= 0x1p121f;
    if (__all_sync(__activemask(), safe && __float_as_uint(lo) == __float_as_uint(hi))) return lo;
    double exact = head;
#pragma unroll
    for (int i = 0; i < Count; ++i)
        exact += double(w[i]) * x[i];
    return float(exact);
}

// The 2:1 phase repeats throughout interior tiles. Each warp advances
// four rows spaced eight outputs (16 input rows) apart. Reuse each
// weight across all four rows and keep tap order within each row to
// avoid rounding changes that could switch the winning regression model.
__device__ __forceinline__ void verticalGuide(int w, int h, int x, int y0, int first,
                                              const ReduceRow *plan, const float tile[][32], float *dst) {
    const int lane = threadIdx.x, y = y0 + int(threadIdx.y);
    if (y0 >= 8 && y0 + 40 <= h) {
        const auto &a = plan[y0];
        const int r = a.start - first + 2 * int(threadIdx.y);
        float sums[4] = {};
#pragma unroll 4
        for (int i = 0; i < a.taps; ++i) {
#pragma unroll
            for (int k = 0; k < 4; ++k)
                sums[k] = fmaf(a.weight[i], tile[r + 16 * k + i][lane], sums[k]);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
            dst[(y + 8 * k) * w + x] = sums[k];
        return;
    }
    // Border stencils may be shifted or renormalized independently.
#pragma unroll 1
    for (int row = y; row < min(h, y0 + 32); row += 8) {
        const auto &a = plan[row];
        float sum = 0;
#pragma unroll 1
        for (int i = 0; i < a.taps; ++i)
            sum = fmaf(a.weight[i], tile[a.start - first + i][lane], sum);
        dst[row * w + x] = sum;
    }
}

// One CTA produces 32 x 32 guide pixels. Horizontal outputs live only in
// this tile. The clamped starts of consecutive vertical windows advance
// by at most two input rows, and the widest softened filter has 18 taps.
template <int X>
__device__ __forceinline__ void reduceGuideTile(float filtered[][32], int w, int h, int x, int y0,
                                                const ReduceRow *__restrict__ plan,
                                                const float *__restrict__ src, float *__restrict__ dst) {
    const int lane = threadIdx.x, end = min(h, y0 + 32);
    const auto *vertical = plan + w;
    const int first = vertical[y0].start;
    const int last = vertical[end - 1].start + vertical[end - 1].taps;
    if (x < w) {
        const auto &a = plan[x];
        const int left = a.start, width = 2 * w;
        // Cache the complete horizontal footprint in registers and apply
        // it to multiple rows, including any halo needed by this tile.
        const bool interior = left >= 0 && left + X <= width;
        // Away from the image edges all 2:1 centers have the same phase.
        // Cubic windows that end exactly at the right border may have
        // been shifted inward to fit. Keep their individual weights.
        const auto &center = plan[(left >= 0 && left + X < width && w >= 16) ? w / 2 : x];
        float weights[X];
#pragma unroll
        for (int i = 0; i < X; ++i)
            weights[i] = center.weight[i];
#pragma unroll 1
        for (int r = threadIdx.y; r < last - first; r += 8) {
            const float *row = src + bound(first + r, 2 * h) * width;
            double sum = 0;
            if (interior) {
                // Preserve the paired eight-lane FP32 reduction, rounding
                // before accumulating the remaining taps in FP64.
                constexpr int grouped = (X / 8) * 8;
                if constexpr (grouped != 0) {
                    float v[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = fmaf(weights[i], row[left + i], 0.f);
                        if constexpr (grouped == 16) v[i] = fmaf(weights[i + 8], row[left + i + 8], v[i]);
                    }
                    const float head = ((v[0] + v[4]) + (v[1] + v[5])) + ((v[2] + v[6]) + (v[3] + v[7]));
                    if constexpr (X >= 12) {
                        filtered[r][lane] =
                            guideTail<X - grouped>(head, weights + grouped, row + left + grouped);
                        continue;
                    }
                    sum = head;
                }
#pragma unroll
                for (int i = grouped; i < X; ++i)
                    sum += double(weights[i]) * row[left + i];
            } else {
#pragma unroll 1
                for (int i = 0; i < X; ++i)
                    sum += double(a.weight[i]) * row[bound(left + i, width)];
            }
            filtered[r][lane] = float(sum);
        }
    }
    __syncthreads();
    if (x >= w) return;
    verticalGuide(w, h, x, y0, first, vertical, filtered, dst);
}
// Every nonzero normalized integer sample has magnitude >= 2^-16.
// On [2^-16,8] and its signed reflection the floats lie on a 2^-39
// grid. Add 48 to round both signs to multiples of 2^-18. For a
// stencil with numerator mass <= 8 the high/low integer sums are
// <= 2^24 and <= 2^23, both exact in float, and the unsplit sum is
// <= 2^45, exact in double. Only the final merge rounds.
__device__ float splitGuide(float x) {
    return __fsub_rn(__fadd_rn(x, 48.f), 48.f);
}
__device__ bool guideGrid(float x) {
    const float a = fabsf(x);
    return a <= 8.f && (a == 0.f || a >= 0x1p-16f);
}
template <bool Centered>
__device__ __forceinline__ void guidePair(float area[][32], int w, int h, int x, int y0,
                                          const ReduceRow *__restrict__ plan,
                                          const float *__restrict__ src, float *__restrict__ dst) {
    const int lane = threadIdx.x, end = min(h, y0 + 32);
    auto *linear = area + 66;
    const auto *ay = plan + w, *by = ay + w + h;
    const int first = min(ay[y0].start, by[y0].start);
    const int last = max(ay[end - 1].start + ay[end - 1].taps, by[end - 1].start + 4);
    if (x < w) {
#pragma unroll 1
        for (int r = threadIdx.y; r < last - first; r += 8) {
            const float *row = src + bound(first + r, 2 * h) * (2 * w);
            const float *p = row + 2 * x;
            // The leading zero in the left-sited bilinear filter still
            // matters on NaN/Inf. Keep those samples on the table path.
            if (x > 0 && x + 1 < w && guideGrid(p[-1]) && guideGrid(p[0]) && guideGrid(p[1]) &&
                (Centered ? guideGrid(p[2]) : isfinite(p[-2]))) {
                const float a = p[-1], b = p[0], c = p[1];
                const float ah = splitGuide(a), bh = splitGuide(b), ch = splitGuide(c);
                if constexpr (Centered) {
                    const float d = p[2], dh = splitGuide(d);
                    const float hi = (ah + dh) + 3.f * (bh + ch);
                    const float lo = ((a - ah) + (d - dh)) + 3.f * ((b - bh) + (c - ch));
                    // Start at +0 as the original FP64 reduction does.
                    area[r][lane] = (__fadd_rn(0.f, b) + c) * .5f;
                    linear[r][lane] = (hi + lo) * .125f;
                } else {
                    const float hi = (ah + ch) + 2.f * bh;
                    const float lo = ((a - ah) + (c - ch)) + 2.f * (b - bh);
                    area[r][lane] = linear[r][lane] = (hi + lo) * .25f;
                }
            } else {
                const auto &ax = plan[x], &bx = plan[w + h + x];
                double a = 0, b = 0;
                for (int i = 0; i < ax.taps; ++i)
                    a += double(ax.weight[i]) * row[bound(ax.start + i, 2 * w)];
                for (int i = 0; i < 4; ++i)
                    b += double(bx.weight[i]) * row[bound(bx.start + i, 2 * w)];
                area[r][lane] = float(a);
                linear[r][lane] = float(b);
            }
        }
    }
    __syncthreads();
    if (x >= w) return;
    verticalGuide(w, h, x, y0, first, ay, area, dst);
    verticalGuide(w, h, x, y0, first, by, linear, dst + w * h);
}

// Launch the four blocks of each 32x32 tile together. They read overlapping
// luma spans and can reuse the same cache lines. The first block produces
// both short guides, the other three each apply one longer filter.
template <bool Centered>
__global__ void buildGuides(int w, int h, const ReduceRow *plan, const float *src, float *dst,
                            const unsigned *active) {
    // Two short stencils need 66 rows each. A long one needs at most 80.
    __shared__ float tile[2 * 66][32];
    const int column = int(blockIdx.x) / 4, k = int(blockIdx.x) % 4 + 1;
    const int x = column * 32 + threadIdx.x, y0 = int(blockIdx.y) * 32;
    if (active && !active[blockIdx.y * (gridDim.x / 4) + column]) {
        // Neighboring blocks may prefetch these values as halo samples.
        if (x < w) {
            for (int y = y0 + threadIdx.y; y < min(h, y0 + 32); y += 8) {
                dst[(k * h + y) * w + x] = 0;
                if (k == 1) dst[y * w + x] = 0;
            }
        }
        return;
    }
    if (k == 1) {
        guidePair<Centered>(tile, w, h, x, y0, plan, src, dst);
        return;
    }
    plan += k * (w + h);
    dst += k * w * h;
    if (k == 2)
        reduceGuideTile<8>(tile, w, h, x, y0, plan, src, dst);
    else if (k == 3)
        reduceGuideTile<Centered ? 12 : 13>(tile, w, h, x, y0, plan, src, dst);
    else
        reduceGuideTile<18>(tile, w, h, x, y0, plan, src, dst);
}

__device__ float2 sobel(const float *s, int w, int h, int x, int y) {
    x = bound(x, w);
    y = bound(y, h);
    auto a = [&](int i, int k) { return at(s, w, h, x + i, y + k); };
    return make_float2((a(1, -1) + 2 * a(1, 0) + a(1, 1) - a(-1, -1) - 2 * a(-1, 0) - a(-1, 1)) * .125f,
                       (a(-1, 1) + 2 * a(0, 1) + a(1, 1) - a(-1, -1) - 2 * a(0, -1) - a(1, -1)) * .125f);
}
struct Normal {
    float x, y, c;
};
__device__ Normal direction(float a, float b, float energy) {
    float r = sqrtf(a * a + b * b), c = r / (energy + 1e-12f);
    if (r <= 1e-20f) return {1, 0, c};
    float x = a >= 0 ? r + a : b, y = a >= 0 ? b : r - a, t = 1 / sqrtf(x * x + y * y);
    return {x * t, y * t, c};
}
// Fix the baseline contraction order across shared and direct Sobel
// kernels. A compiler-selected FMA on xx instead of yy changes the seed
// threshold and the direction near equal diagonal tensor entries.
template <bool EnergyOnly>
__device__ __forceinline__ Normal scaledDirection(float xx, float yy, float xy, float &energy) {
    constexpr float scale = 1.f / 9;
    const float x = __fmul_rn(xx, scale);
    energy = __fmaf_rn(yy, scale, x);
    if constexpr (EnergyOnly) return {};
    const float a = __fmaf_rn(-yy, scale, x);
    const float b = __fmaf_rn(xy, scale, __fmul_rn(xy, scale));
    return direction(a, b, energy);
}
template <class Read> __device__ float interpolate(Read read, int x, int y, float fx, float fy) {
    float a = read(x, y), b = read(x + 1, y), c = read(x, y + 1), d = read(x + 1, y + 1);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}
template <class Read> __device__ float sample(Read read, float x, float y) {
    // Bound only the indices for degenerate tensor directions or huge
    // stretch values. Compute fractions with the original coordinates.
    const int i = int(floorf(clip(x, -0x1p30f, 0x1p30f)));
    const int j = int(floorf(clip(y, -0x1p30f, 0x1p30f)));
    return interpolate(read, i, j, x - i, y - j);
}
// Each LR coefficient is sampled within [2*i-2,2*i+3] in each axis.
// A 29x29 dilated seed touching that box must cover one of its corners.
__device__ bool activeAt(const float *d, int w, int x, int y) {
    const auto *mask = reinterpret_cast<const unsigned *>(d);
    return (mask[y * ((w + 31) / 32) + x / 32] >> (x & 31)) & 1;
}
__device__ bool needed(const float *d, Grid g) {
    // At very large coordinates the rounded bilinear phase can advance
    // by an extra sample. Keep all coefficients if that can happen.
    if (g.w >= (1 << 23) || g.h >= (1 << 23)) return true;
    const auto *mask = d + 11 * g.w * g.h;
    const int w = 2 * g.w;
    int l = bound(g.x * 2 - 2, w), r = bound(g.x * 2 + 3, w);
    int a = max(0, g.y * 2 - 2), b = min(2 * g.h - 1, g.y * 2 + 3);
    return activeAt(mask, w, l, a) | activeAt(mask, w, r, a) | activeAt(mask, w, l, b) |
           activeAt(mask, w, r, b);
}
__global__ void mutual(int w, int h, const float *d, float *out, bool sparse, const float *inputs) {
    Grid g(w, h);
    const bool active = !g.outside() && (!sparse || needed(d, g));
    if (!__syncthreads_or(active)) return;
    const int n = w * h;
    // Samples along the normal extend by 3 pixels, plus one for bilinear
    // interpolation. Clamp the Sobel center first, exactly as in sobel().
    constexpr int side = 40, rows = 16;
    __shared__ float2 gradients[3][rows * side];
    const int x0 = int(blockIdx.x) * 32 - 4, y0 = int(blockIdx.y) * 8 - 4;
    for (int i = threadIdx.y * 32 + threadIdx.x; i < rows * side; i += 256) {
        const int x = x0 + i % side, y = y0 + i / side;
        gradients[0][i] = sobel(d + 17 * n, w, h, x, y);
        gradients[1][i] = sobel(inputs + 8 * n, w, h, x, y);
        gradients[2][i] = sobel(inputs + 9 * n, w, h, x, y);
    }
    __syncthreads();
    if (!active) return;
    float xx = 0, yy0 = 0, xy = 0;
#pragma unroll
    for (int r = -1; r <= 1; ++r) {
#pragma unroll
        for (int c = -1; c <= 1; ++c) {
            const auto v = gradients[0][(threadIdx.y + 4 + r) * side + threadIdx.x + 4 + c];
            xx += v.x * v.x;
            yy0 += v.y * v.y;
            xy += v.x * v.y;
        }
    }
    const float energy = xx + yy0;
    const Normal r = direction(xx - yy0, 2 * xy, energy);
    out[g.p] = 0;
    if (energy < 1e-10f || !isfinite(r.x) || !isfinite(r.y)) return;
    float sy = 0, sc = 0, my = 0, mc = 0, yy = 0, cc = 0;
    for (int k = -3; k <= 3; ++k) {
        // Floor in absolute image coordinates before switching to shared
        // offsets. Each of the three projections uses the same stencil.
        const float sx = g.x + k * r.x, sy0 = g.y + k * r.y;
        const int ix = int(floorf(sx)), iy = int(floorf(sy0));
        const int tx = min(unsigned(ix) - unsigned(x0), side - 2u);
        const int ty = min(unsigned(iy) - unsigned(y0), rows - 2u);
        const int p = ty * side + tx;
        auto grad = [&](int plane) {
            return interpolate(
                [&](int x, int y) {
                    const float2 t = gradients[plane][p + y * side + x];
                    return t.x * r.x + t.y * r.y;
                },
                0, 0, sx - ix, sy0 - iy);
        };
        float a = fabsf(grad(0)), u = grad(1), v = grad(2), b = sqrtf(u * u + v * v);
        sy += a;
        my += k * a;
        yy += a * a;
        sc += b;
        mc += k * b;
        cc += b * b;
    }
    if (sy < 1e-9f || sc < 1e-9f) return;
    float ratio = (sc * sc / (cc + 1e-12f)) / (sy * sy / (yy + 1e-12f) + 1e-6f);
    auto fade = [](float v) {
        v = clip(v, 0, 1);
        return v * v * (3 - 2 * v);
    };
    out[g.p] = fade((1.6f - ratio) / .4f) * fade((1 - fabsf(my / sy - mc / sc)) / .5f);
}

// Five 128-thread blocks fit at 96 registers per thread on SM 8.x
// and on SM 7.5 with CUDA 13. Let ptxas choose on Blackwell, where
// forcing five blocks spills registers. See test/cuda_resources.py.
__global__ void
#if (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 900) || (__CUDA_ARCH__ == 750 && __CUDACC_VER_MAJOR__ >= 13)
__launch_bounds__(128, 5)
#endif
regress(V4Job j, float *d) {
    int w = j.bp.width, h = j.bp.height, n = w * h;
    // One warp evaluates 28 fits. The outer lanes supply two columns of
    // halo. Compute column moments once, then exchange them in registers.
    Grid g(w, h);
    const int lane = threadIdx.x;
    g.x = int(blockIdx.x) * 28 + lane - 2;
    g.p = g.y * w + g.x;
    constexpr unsigned warp = 0xffffffffu;
    if (g.y >= h) return;
    bool output = lane >= 2 && lane < 30 && g.x < w;
    if (j.sparse) {
        output = output && needed(d, g);
        if (!__any_sync(warp, output)) return;
    }
    // See fitPatch for the moment layout. Each lane owns one column.
    double a[27] = {};
    float loU = 1e30f, hiU = -1e30f, loV = loU, hiV = hiU;
    // The affine fallback needs three guides. The model selector also
    // needs the two soft guides and the three sharp/soft cross terms.
    auto add = [&](int p, auto full) {
        const double u = j.inputs[8 * n + p], v = j.inputs[9 * n + p];
        a[0] += u;
        a[1] += v;
        a[2] += u * u;
        a[3] += v * v;
        constexpr int guides = decltype(full)::value ? 5 : 3;
#pragma unroll
        for (int k = 0; k < guides; ++k) {
            const double z = d[(17 + k) * n + p];
            int b = 4 + 4 * k;
            a[b] += z;
            a[b + 1] += z * z;
            a[b + 2] += z * u;
            a[b + 3] += z * v;
            if (k == 3) {
                a[24] += double(d[17 * n + p]) * z;
                a[25] += double(d[18 * n + p]) * z;
            }
            if (k == 4) a[26] += double(d[19 * n + p]) * z;
        }
    };
    const int top = max(0, g.y - 2), bottom = min(h - 1, g.y + 2);
    SplitSum sums[5] = {};
    bool canSplit = true;
    const bool inside = g.x >= 0 && g.x < w;
    ProductSum products[16] = {};
    if (inside) {
        for (int y = top; y <= bottom; ++y) {
            const int p = y * w + g.x;
            const float u = j.inputs[8 * n + p], v = j.inputs[9 * n + p];
            loU = fminf(u, loU);
            hiU = fmaxf(u, hiU);
            loV = fminf(v, loV);
            hiV = fmaxf(v, hiV);
            canSplit &= sums[0].add(u);
            canSplit &= sums[1].add(v);
            products[2].add(u, u);
            products[3].add(v, v);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float z = d[(17 + k) * n + p];
                canSplit &= sums[k + 2].add(z);
                products[5 + 4 * k].add(z, z);
                products[6 + 4 * k].add(z, u);
                products[7 + 4 * k].add(z, v);
            }
        }
    }
    auto sumFiveColumns = [&](auto c) {
        const auto pair = c + __shfl_down_sync(warp, c, 1);
        const auto left = __shfl_up_sync(warp, pair, 2);
        const auto right = __shfl_down_sync(warp, pair, 1);
        return left + c + right;
    };
    // A single exceptional column affects neighboring fits. Use FP64
    // across the warp for out-of-range samples or a small regularizer.
    if (__all_sync(warp, canSplit && j.eps >= 1e-6)) {
#pragma unroll
        for (int i = 2; i < 16; ++i)
            if (i % 4) a[i] = products[i].acrossFive();
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const int i = k < 2 ? k : 4 * (k - 1);
            const int hi = int(sumFiveColumns(sums[k].coarse));
            const int lo = int(sumFiveColumns(sums[k].fine));
            const long long units = (1ll << 23) * hi + lo;
            // A 25-sample sum has magnitude below 50. Biasing by 384
            // keeps it in [256, 512), where doubles are spaced 2^-44 apart.
            a[i] = __longlong_as_double(0x4078000000000000ll + units) - 384.;
        }
    } else {
        // Keep the exceptional path compact. Unrolling its loads can
        // raise register usage for every warp, even on the fast path.
        if (inside)
#pragma unroll 1
            for (int y = top; y <= bottom; ++y)
                add(y * w + g.x, std::false_type{});
#pragma unroll
        for (int k = 0; k < 16; ++k)
            a[k] = sumFiveColumns(a[k]);
    }
    auto extreme = [&](float value, bool high) {
        float v = value;
#pragma unroll
        for (int k = -2; k <= 2; ++k) {
            float other = __shfl_sync(warp, value, lane + k);
            v = high ? fmaxf(v, other) : fminf(v, other);
        }
        return v;
    };
    loU = extreme(loU, false);
    loV = extreme(loV, false);
    hiU = extreme(hiU, true);
    hiV = extreme(hiV, true);
    bool compete = false;
    if (output) {
        const int count = (bottom - top + 1) * (min(w - 1, g.x + 2) - max(0, g.x - 2) + 1);
        const double f = count == 25 ? 1. / 25 : 1. / count;
        double mu = a[0] * f, mv = a[1] * f;
        // Fix the contraction side of each covariance. In a flat patch
        // fma(-mu, z, E[UZ]) can differ from fma(sumUZ, f, -mu*z)
        // by the whole covariance when the regularizer is very small.
        auto cov = [&](int i, double x, double y) { return __fma_rn(a[i], f, -__dmul_rn(x, y)); };
        const double vc = fmax(0., cov(2, mu, mu)) + fmax(0., cov(3, mv, mv));
        float su[3], sv[3];
        double q[3];
        const double chroma = vc + j.eps, invC = fitReciprocal(chroma);
        // fitPatch rejects vc <= 1e-10 or error >= .04 for all
        // three sharp fits. An accepted fit must therefore recover
        // more than .96 * vc - 4e-11 of the chroma variance.
        // Screen only complete, bounded windows. The compensated sum
        // error is below 2^-40 times the sum of absolute products. At
        // RMS <= 1.6, allow 3e-12 absolute error in each covariance and
        // variance. The divisor is at least 1e-6. Leave additional room
        // at both cutoffs and recompute all finalists in FP64.
        const bool bounded = count == 25 && a[2] + a[3] <= 64.;
        const double required = .958 * vc - 4.5e-11;
        bool possible = false;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            int i = 4 + 4 * k;
            double z = a[i] * f, vz = fmax(0., cov(i + 1, z, z));
            double s = vz + j.eps;
            double u = cov(i + 2, z, mu), v = cov(i + 3, z, mv);
            const double power = __fma_rn(u, u, __dmul_rn(v, v));
            const float2 slope = slopePair(u, v, s, power, chroma, invC, q[k]);
            su[k] = clip(slope.x, -16, 16);
            sv[k] = clip(slope.y, -16, 16);
            possible |= !(a[i + 1] <= 64. && power < required * (vz + 1e-6));
        }
        compete = !bounded || (!(vc <= 9.5e-11) && possible);
        const double m = fmax(q[0], fmax(q[1], q[2]));
        const double r = m > 1e-9 ? fmin(q[0], fmin(q[1], q[2])) * fitReciprocal(m) : 0;
        float *t = d + g.p;

        t[23 * n] = median(su[0], su[1], su[2]);
        t[24 * n] = median(sv[0], sv[1], sv[2]);
        t[25 * n] = float((q[0] + q[1] + q[2]) * (1. / 3) * r * (vc / (vc + j.threshold / 16.)));
        t[26 * n] = loU;
        t[27 * n] = hiU;
        t[28 * n] = loV;
        t[29 * n] = hiV;
        t[30 * n] = fmaxf(hiU - loU, hiV - loV);
        if (!compete)
#pragma unroll
            for (int k = 0; k < 5; ++k)
                t[(31 + k) * n] = 0;
    }
    // Keep the halo lanes live through both reductions. Every retained
    // center needs its own column and the two on each side.
    const unsigned candidates = __ballot_sync(warp, compete);
    if (candidates) {
        const unsigned columns =
            candidates | (candidates << 1) | (candidates >> 1) | (candidates << 2) | (candidates >> 2);
        // The hard model selector can switch filters on tiny differences.
        // Recompute the sparse surviving fits entirely in binary64.
#pragma unroll
        for (int i = 0; i < 16; ++i)
            a[i] = 0.;
        if (inside && ((columns >> lane) & 1u)) {
            for (int y = top; y <= bottom; ++y)
                add(y * w + g.x, std::true_type{});
        }
#pragma unroll
        for (int i = 0; i < 27; ++i)
            a[i] = sumFiveColumns(a[i]);
    }
    if (!compete) return;
    float *t = d + g.p;
    // Affine windows truncate at the boundary. The competing fit replicates it.
    if (g.x < 2 || g.y < 2 || g.x + 2 >= w || g.y + 2 >= h) {
        // Enumerate only missing samples, preserving row-major order.
        const int left = max(0, 2 - g.x);
        const int right = max(0, g.x + 3 - w);
#pragma unroll 1
        for (int y = g.y - 2; y <= g.y + 2; ++y) {
            const int row = bound(y, h) * w;
            const bool full = y < 0 || y >= h;
            const int missing = full ? 5 : left + right;
#pragma unroll 1
            for (int i = 0; i < missing; ++i) {
                const int x = full ? bound(g.x + i - 2, w) : (i < left ? 0 : w - 1);
                add(row + x, std::true_type{});
            }
        }
    }
    float coeff[5] = {};
    fitPatch<5, true>(RegisterMoments{a}, coeff);
    for (int k = 0; k < 5; ++k)
        t[(31 + k) * n] = coeff[k];
}

// A radius-14 dilation covers 29 consecutive pixels per axis. Probe the
// ends and midpoint of each tile plus an eight-pixel halo (tangent,
// bilinear lookup, smoothing and rounding). The largest gap is 24.
// Each warp sees the same result for a 32x32 spline tile. A smoothing
// warp needs only two rows of probes for its 30x8 strip.
template <int Height>
__device__ bool needsDetail(const float *mask, int w, int h, int x0, int y0) {
    const int lane = threadIdx.x;
    const int x = bound(x0 - 8 + 24 * (lane & 3), w);
    const int y = bound(y0 - 8 + 24 * (lane >> 2), h);
    const bool probe = lane < (Height == 8 ? 8 : 12) && (lane & 3) < 3;
    return __any_sync(0xffffffffu, probe && activeAt(mask, w, x, y));
}

// Each warp expands one row. A 32-pixel span of a 2x expansion can
// move the six-tap window by at most 16 places. Load its union once,
// including the three-guide median for the detail plane.
template <bool Detail> __global__ void splineTile(V4Job j, float *d, bool sparse) {
    constexpr int span = 16 + 6;
    __shared__ float value[span][32], low[span][32], high[span][32];
    const int w = j.bp.width, h = j.bp.height, n = w * h, W = 2 * w;
    const int lane = threadIdx.x, x0 = int(blockIdx.x) * 32, x = x0 + lane;
    // A centered or top-sited odd row and the following even row have
    // the same six source rows. Bottom siting pairs even with odd.
    const int y0 = int(blockIdx.y) * 32 - int(j.bp.sy <= 0);
    if constexpr (Detail) {
        if (sparse && !needsDetail<32>(d + 11 * n, W, 2 * h, x0, y0)) {
            for (int r = y0 + threadIdx.y; r < y0 + 32; r += 8)
                if (x < W && unsigned(r) < unsigned(2 * h)) d[23 * n + r * W + x] = 0;
            return;
        }
    }
    // At 2x, a centered vertical phase repeats in pairs and uses
    // six active taps. Centered and left horizontal siting have the
    // same window starts; for left even x only tap zero is inactive.
    // Use the two phase records of this tile. Border blocks and other
    // sitings continue to use the actual per-pixel descriptors below.
    if (j.bp.sy == 0.f && (j.bp.sx == -.5f || j.bp.sx == 0.f) && j.bp.margin >= 0.f && x0 >= 8 &&
        x0 + 64 <= W && y0 >= 8 && y0 + 42 <= 2 * h) {
        const int k = blockIdx.z;
        const int left = x0 / 2 - 3, top = y0 / 2 - 2;
        const int offset = (lane + 1) >> 1;
        const auto &ax = j.up[x0 + (lane & 1)];
        const auto &a = j.up[W + y0], &b = j.up[W + y0 + 1];
#pragma unroll 1
        for (int r = threadIdx.y; r < 21; r += 8) {
            const int p = (top + r) * w + left + lane;
            float t;
            if constexpr (Detail)
                t = median(d[17 * n + p], d[18 * n + p], d[19 * n + p]);
            else
                t = j.inputs[(8 + k) * n + p];
            float sum = 0, lo = 1e30f, hi = -1e30f;
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const float v = __shfl_sync(0xffffffffu, t, offset + i);
                if (i || (ax.active & 1)) {
                    sum = fmaf(v, ax.weight[i], sum);
                    lo = fminf(lo, v);
                    hi = fmaxf(hi, v);
                }
            }
            value[r][lane] = sum;
            low[r][lane] = lo;
            high[r][lane] = hi;
        }
        __syncthreads();
        const float da = a.sum * ax.sum, db = b.sum * ax.sum;
        // Two successive vertical windows share five of six source rows.
        // Keep their FMA chains in tap order and reuse the shared loads.
        const int r = 2 * threadIdx.y;
        const float first = value[r][lane];
        float u = fmaf(first, a.weight[0], 0.f), v = fmaf(first, b.weight[0], 0.f);
        float s = 0, t = 0, lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 1; i < 6; ++i) {
            const float q = value[r + i][lane];
            u = fmaf(q, a.weight[i], u);
            v = fmaf(q, b.weight[i], v);
            s = fmaf(q, a.weight[i - 1], s);
            t = fmaf(q, b.weight[i - 1], t);
            lo = fminf(lo, low[r + i][lane]);
            hi = fmaxf(hi, high[r + i][lane]);
        }
        const float last = value[r + 6][lane];
        s = fmaf(last, a.weight[5], s);
        t = fmaf(last, b.weight[5], t);
        const int p = (y0 + 2 * r) * W + x;
        auto write = [&](int i, int dst, float a0, float b0) {
            const float l = fminf(lo, low[i][lane]) - j.bp.margin;
            const float h = fmaxf(hi, high[i][lane]) + j.bp.margin;
            a0 = clip(a0 / da, l, h);
            b0 = clip(b0 / db, l, h);
            if constexpr (Detail) {
                d[23 * n + dst] = j.luma[dst] - a0;
                d[23 * n + dst + W] = j.luma[dst + W] - b0;
            } else {
                d[k * 4 * n + dst] = a0;
                d[k * 4 * n + dst + W] = b0;
            }
        };
        write(r, p, u, v);
        write(r + 6, p + 2 * W, s, t);
        return;
    }
    const auto &ax = j.up[min(x, W - 1)];
    const auto *vertical = j.up + W;
    const int top = vertical[max(y0, 0)].start;
    const int left = __shfl_sync(0xffffffffu, ax.start, 0);
    const int offset = ax.start - left;
    const int k = blockIdx.z;
    const int inputX = min(left + lane, w - 1);
    const bool limit = j.bp.margin >= 0;
#pragma unroll 1
    for (int r = threadIdx.y; r < span; r += 8) {
        const int p = min(top + r, h - 1) * w + inputX;
        float t;
        if constexpr (Detail)
            t = median(d[17 * n + p], d[18 * n + p], d[19 * n + p]);
        else
            t = j.inputs[(8 + k) * n + p];
        float sum = 0, lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            // Every lane participates, even for inactive taps at the edges.
            float v = __shfl_sync(0xffffffffu, t, offset + i);
            if (ax.active & (1 << i)) {
                sum = fmaf(v, ax.weight[i], sum);
                if (limit) {
                    lo = fminf(lo, v);
                    hi = fmaxf(hi, v);
                }
            }
        }
        value[r][lane] = sum;
        if (limit) {
            low[r][lane] = lo;
            high[r][lane] = hi;
        }
    }
    __syncthreads();
    if (x >= W) return;
    auto write = [&](int y, float sum, float lo, float hi, float weight) {
        sum /= weight * ax.sum;
        if (limit) sum = clip(sum, lo - j.bp.margin, hi + j.bp.margin);
        const int p = y * W + x;
        if constexpr (Detail)
            d[23 * n + p] = j.luma[p] - sum;
        else
            d[k * 4 * n + p] = sum;
    };
#pragma unroll 1
    for (int y = y0 + 2 * int(threadIdx.y); y < min(y0 + 32, 2 * h); y += 16) {
        const auto &a = vertical[max(0, y)], &b = vertical[min(2 * h - 1, y + 1)];
        if (a.active == 63 && b.active == 63 && a.start == b.start) {
            float u = 0, v = 0, lo = 1e30f, hi = -1e30f;
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int r = a.start - top + i;
                float t = value[r][lane];
                u = fmaf(t, a.weight[i], u);
                v = fmaf(t, b.weight[i], v);
                if (limit) {
                    lo = fminf(lo, low[r][lane]);
                    hi = fmaxf(hi, high[r][lane]);
                }
            }
            if (y >= 0) write(y, u, lo, hi, a.sum);
            if (y + 1 < 2 * h) write(y + 1, v, lo, hi, b.sum);
        } else {
#pragma unroll 1
            for (int row = max(y, 0); row < min(y + 2, 2 * h); ++row) {
                const auto &ay = vertical[row];
                float sum = 0, lo = 1e30f, hi = -1e30f;
#pragma unroll
                for (int i = 0; i < 6; ++i) {
                    if (!(ay.active & (1 << i))) continue;
                    const int r = ay.start - top + i;
                    sum = fmaf(value[r][lane], ay.weight[i], sum);
                    if (limit) {
                        lo = fminf(lo, low[r][lane]);
                        hi = fmaxf(hi, high[r][lane]);
                    }
                }
                write(row, sum, lo, hi, ay.sum);
            }
        }
    }
}
// Slide the three horizontally filtered rows in registers. Each warp
// owns 30 columns plus one source lane of halo on either side.
__global__ void smoothDetail(int w, int h, const float *__restrict__ s, float *__restrict__ dst,
                             const float *mask, bool clear) {
    const int lane = threadIdx.x, x = int(blockIdx.x) * 30 + lane - 1;
    const int y0 = (blockIdx.y * 8 + threadIdx.y) * 8;
    if (y0 >= h) return;
    if (mask && !needsDetail<8>(mask, w, h, int(blockIdx.x) * 30, y0)) {
        // Integer fringe detection reuses every output word as an atomic tag.
        if (clear && lane && lane < 31 && x < w)
            for (int i = y0; i < min(y0 + 8, h); ++i)
                dst[i * w + x] = 0;
        return;
    }
    const int cx = bound(x, w);
    auto horizontal = [&](int y) {
        const float mid = s[bound(y, h) * w + cx];
        const float left = __shfl_up_sync(0xffffffffu, mid, 1);
        const float right = __shfl_down_sync(0xffffffffu, mid, 1);
        return .25f * left + .5f * mid + .25f * right;
    };
    float top = horizontal(y0 - 1), center = horizontal(y0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int y = y0 + i;
        float bottom = horizontal(y + 1);
        if (lane && lane < 31 && x < w && y < h) dst[y * w + x] = .25f * top + .5f * center + .25f * bottom;
        top = center;
        center = bottom;
    }
}
// One 32x8 block shares the 34x10 Sobel neighborhood. Boundary
// duplicates are clamped before taking the derivatives, as in sobel().
__device__ __forceinline__ Normal tileNormal(const float *s, Grid g, float &energy) {
    __shared__ float2 gradients[10][34];
    const int x0 = int(blockIdx.x) * 32 - 1, y0 = int(blockIdx.y) * 8 - 1;
    for (int i = threadIdx.y * 32 + threadIdx.x; i < 340; i += 256) {
        const int y = i / 34, x = i % 34;
        gradients[y][x] = sobel(s, g.w, g.h, x0 + x, y0 + y);
    }
    __syncthreads();
    float xx = 0, yy = 0, xy = 0;
#pragma unroll
    for (int y = 0; y < 3; ++y) {
#pragma unroll
        for (int x = 0; x < 3; ++x) {
            const auto v = gradients[threadIdx.y + y][threadIdx.x + x];
            xx += v.x * v.x;
            yy += v.y * v.y;
            xy += v.x * v.y;
        }
    }
    return scaledDirection<false>(xx, yy, xy, energy);
}
// Eight warps produce 8*28 = 7*32 pixels. Each lane owns a Sobel
// column, with two halo lanes on either side for both stencils.
constexpr int seedRows = 4;
__global__ void tensor(V4Job j, float *d) {
    const int w = 2 * j.bp.width, h = 2 * j.bp.height, n = w * h / 4;
    const float *s = j.luma;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int x = (blockIdx.x * 8 + warp) * 28 + lane - 2, y0 = blockIdx.y * seedRows;
    float xx[seedRows] = {}, yy[seedRows] = {};
    constexpr unsigned full = 0xffffffffu;
    // For a halo center at -1 or w, duplicate the nearest valid
    // Sobel value, not a derivative of the replicated halo.
    const int left = max(0, lane - 1 - (x >= w));
    const int right = min(31, lane + 1 + (x < 0));
    auto load = [&](int y) {
        const float v = at(s, w, h, x, y);
        return make_float3(__shfl_sync(full, v, left), v, __shfl_sync(full, v, right));
    };
    auto a = load(y0 - 2), b = load(y0 - 1);
    float2 last{};
#pragma unroll
    for (int i = 0; i < seedRows + 2; ++i) {
        auto c = load(y0 + i);
        const auto bottom = i == 0 && y0 == 0 ? load(1) : c;
        const auto v = y0 + i > h
                           ? last
                           : make_float2((a.z + 2 * b.z + bottom.z - a.x - 2 * b.x - bottom.x) * .125f,
                                         (bottom.x + 2 * bottom.y + bottom.z - a.x - 2 * a.y - a.z) * .125f);
        a = b;
        b = c;
        last = v;
        const float2 l = make_float2(__shfl_up_sync(full, v.x, 1), __shfl_up_sync(full, v.y, 1));
        const float2 r = make_float2(__shfl_down_sync(full, v.x, 1), __shfl_down_sync(full, v.y, 1));
#pragma unroll
        for (int row = 0; row < seedRows; ++row) {
            if (row <= i && i <= row + 2) {
                xx[row] = __fmaf_rn(l.x, l.x, xx[row]);
                yy[row] = __fmaf_rn(l.y, l.y, yy[row]);
                xx[row] = __fmaf_rn(v.x, v.x, xx[row]);
                yy[row] = __fmaf_rn(v.y, v.y, yy[row]);
                xx[row] = __fmaf_rn(r.x, r.x, xx[row]);
                yy[row] = __fmaf_rn(r.y, r.y, yy[row]);
            }
        }
    }
    __shared__ unsigned flags[8][seedRows];
#pragma unroll
    for (int i = 0; i < seedRows; ++i) {
        float e;
        scaledDirection<true>(xx[i], yy[i], 0, e);
        const unsigned bits = __ballot_sync(full, x < w && e > j.threshold);
        if (!lane) flags[warp][i] = (bits >> 2) & 0x0fffffffu;
    }
    __syncthreads();
    const int tid = warp * 32 + lane, word = tid % 7, row = tid / 7;
    const int words = (w + 31) / 32, dest = blockIdx.x * 7 + word;
    if (row < seedRows && y0 + row < h && dest < words) {
        const int shift = word * 4;
        const unsigned v = (flags[word][row] >> shift) | (flags[word + 1][row] << (28 - shift));
        reinterpret_cast<unsigned *>(d + 23 * n)[(y0 + row) * words + dest] = v;
    }
}
// Vertical OR on 32 pixels at once. Each warp has a one-word halo for
// the horizontal step. The distance to the nearest set bit in a neighbor
// gives the number of pixels that spill across the word boundary.
__global__ void dilateMask(int words, int h, const unsigned *seeds, unsigned *out) {
    int x = int(blockIdx.x) * 30 + threadIdx.x - 1, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= h) return;
    unsigned v = 0;
    if (unsigned(x) < unsigned(words)) {
#pragma unroll
        for (int k = -14; k <= 14; ++k)
            v |= seeds[bound(y + k, h) * words + x];
    }
    const unsigned prev = __shfl_up_sync(0xffffffffu, v, 1), next = __shfl_down_sync(0xffffffffu, v, 1);
    if (!threadIdx.x || threadIdx.x == 31 || x >= words) return;
    v |= v >> 1 | v << 1;
    v |= v >> 2 | v << 2;
    v |= v >> 4 | v << 4;
    v |= v >> 7 | v << 7;
    const unsigned left = (1u << max(0, 14 - __clz(prev))) - 1;
    const unsigned right = (1u << max(0, 14 - __clz(__brev(next)))) - 1;
    out[y * words + x] = v | left | __brev(right);
}
__device__ float agreement(const float *s, Grid g) {
    float u = 0, v = 0, l = 0;
    for (int j = -4; j <= 4; ++j)
#pragma unroll 3
        for (int i = -4; i <= 4; ++i) {
            int x = bound(g.x + i, g.w), y = bound(g.y + j, g.h);
            float a = (at(s, g.w, g.h, x + 1, y) - at(s, g.w, g.h, x - 1, y)) *
                      (x == 0 || x == g.w - 1 ? 1.f : .5f);
            float b = (at(s, g.w, g.h, x, y + 1) - at(s, g.w, g.h, x, y - 1)) *
                      (y == 0 || y == g.h - 1 ? 1.f : .5f);
            u += a;
            v += b;
            l += sqrtf(a * a + b * b);
        }
    return clip((sqrtf(u * u + v * v) / (l + 81e-6f) - .75f) / .20f, 0, 1);
}
#include "cuda_bm.cuh"

// The usual path fuses both corrections. BM needs the complete detail
// result as immutable input before the competing fit can refine it.
template <bool Detail, bool Refine>
__device__ __forceinline__ void correct(V4Job j, float *d) {
    int w = j.bp.width, h = j.bp.height, n = w * h;
    Grid g(2 * w, 2 * h);
    const bool active = !g.outside() && (!j.sparse || activeAt(d + 11 * n, g.w, g.x, g.y));
    if constexpr (Detail) {
        if (!__syncthreads_or(active)) return;
    }
    float energy;
    const auto normal = Detail ? tileNormal(j.luma, g, energy) : Normal{};
    if constexpr (!Detail) {
        // Finish BM in the same pass that reads its result. The sparse mask
        // controls only the competing fit, so normalize every covered pixel.
        if (g.outside()) return;
        bm::Accumulator(d, n).apply(d, g.p, 4 * n);
    }
    if (!active) return;
    // buildBilinAxis has already clamped each index to [0, size-2].
    // A singleton axis repeats its only sample for both taps.
    const auto &x = j.up[g.x], &y = j.up[g.w + g.y];
    const int p = y.i * w + x.i, sx = w > 1, sy = h > 1 ? w : 0;
    const float fx = x.fraction, fy = y.fraction;
    auto lr = [&](int k) {
        const float *s = d + k * n + p;
        return interpolate([&](int i, int r) { return s[i * sx + r * sy]; }, 0, 0, fx, fy);
    };
    float *u = d + g.p, *v = u + 4 * n;
    float lu = lr(26), hu = lr(27), lv = lr(28), hv = lr(29), m = j.bp.margin;
    if constexpr (Detail) {
        float gain = (1 - j.q * (1 - lr(25))) * j.strength;
        if (j.ms > 0) gain *= 1 - j.ms * (1 - lr(36));
        float c = normal.c, s = 1 + j.stretch * c, dx = -s * normal.y, dy = s * normal.x;
        auto detail = [&](int x, int y) { return at(d + 37 * n, 2 * w, 2 * h, x, y); };
        float a = detail(g.x, g.y);
        float t = .25f * sample(detail, g.x + dx, g.y + dy) + .5f * a + .25f * sample(detail, g.x - dx, g.y - dy);
        float det = a + (t - a) * c, cap = .5f * lr(30);
        auto inject = [&](float base, float slope, float lo, float hi) {
            float value = base + clip(gain * slope * det, -cap, cap);
            return m >= 0 ? clip(value, fminf(base, lo - m), fmaxf(base, hi + m)) : value;
        };
        *u = inject(*u, lr(23), lu, hu);
        *v = inject(*v, lr(24), lv, hv);
    }
    if constexpr (!Refine) return;
    float conf = lr(31);
    if (conf <= 0) return;
    float weight = agreement(j.luma, g);
    if (weight <= 0) return;
    auto delta = [&](float base, int i) {
        return j.strength / .8f * clip(j.luma[g.p] * lr(i) + lr(i + 2) - conf * base, -.15f, .15f);
    };
    float du = delta(*u, 32), dv = delta(*v, 33), power = du * du + dv * dv;
    weight = fminf(weight, .08f / (sqrtf(power) + 1e-8f));
    auto limit = [&](float base, float dc, float lo, float hi) {
        if (m >= 0 && dc != 0)
            weight = fminf(weight, fmaxf(0, (dc > 0 ? hi - base : base - lo) + m) / (fabsf(dc) + 1e-8f));
    };
    limit(*u, du, lu, hu);
    limit(*v, dv, lv, hv);
    atomicMax(reinterpret_cast<unsigned *>(d + 10 * n + (g.y / 2) * w + g.x / 2),
              __float_as_uint(weight * weight * power));
    *u += weight * du;
    *v += weight * dv;
}
__global__ void transfer(V4Job j, float *d) {
    correct<true, true>(j, d);
}
__global__ void transferBeforeBM(V4Job j, float *d) {
    correct<true, false>(j, d);
}
__global__ void refineAfterBM(V4Job j, float *d) {
    correct<false, true>(j, d);
}

// Reuse the smoothed detail buffer after transfer. For integer video every
// word is a finite float or a nonnegative BM weight. Both sort at or below
// -infinity's bit pattern as unsigned integers. Encode confidence above it
// in 23 bits so atomicMax can merge overlapping lobes without a frame clear.
constexpr unsigned fringeTag = 0xff800000u;
constexpr float fringeScale = 8388607.f;

// Keep room for three blocks on SM 75–89. The regional fit otherwise
// uses 88–93 registers. Blackwell already needs fewer without a bound.
__global__ void
#if __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 900
__launch_bounds__(256, 3)
#endif
markFringe(FringeView view, unsigned *mask, unsigned *marked, int blocks) {
    Grid g(view.width, view.height);
    if (g.x < fringeRadius || g.y < fringeRadius || g.x >= view.width - fringeRadius ||
        g.y >= view.height - fringeRadius)
        return;
    auto record = [&](int x, int y, float weight) {
        const unsigned q = __float2uint_rn(fminf(1.f, weight) * fringeScale);
        atomicMax(mask + y * view.width + x, fringeTag + q);
        // Use the emitted pixel, since a lobe can cross a block boundary.
        if (marked) atomicExch(marked + (y / 2) * blocks + x / (2 * pairsPerBlock), 1u);
    };
    inspectFringe(view, g.x, g.y, false, record);
    inspectFringe(view, g.x, g.y, true, record);
}

template <class T>
__global__ void finishFringe(int w, int h, const float *before, const float *after, const unsigned *mask,
                             const unsigned *marked, bool guard, bool suppress, Output<T> dst, int firstRow) {
    // Match the projection grid. Without BP, this kernel also packs
    // unmarked regions and there is no separate projection buffer.
    const int row = firstRow + blockIdx.y;
    if (marked && !marked[row * gridDim.x + blockIdx.x]) return;
    const int x = 2 * (blockIdx.x * pairsPerBlock + threadIdx.x);
    if (threadIdx.x >= pairsPerBlock || x >= w) return;
    const int y = 2 * row;
    auto finish = [&](int col, int row) {
        const int p = row * w + col, q = p + w * h;
        const float u = after[p], v = after[q];
        float delta = 0.f;
        if (mask[p] > fringeTag) {
            const float weight = float(mask[p] - fringeTag) * (1.f / fringeScale);
            delta = fringeDelta(.5f * (before[p] + before[q]), .5f * (u + v), weight, guard, suppress);
        }
        dst(0, col, row, u - delta);
        dst(1, col, row, v - delta);
    };
    finish(x, y);
    finish(x + 1, y);
    finish(x, y + 1);
    finish(x + 1, y + 1);
}

#include "cuda_estimate.cuh"

constexpr int maxGridY = 65535;

// Preserve four-row residual tiles across launch boundaries. All residual
// strips must finish before any update can read the neighboring rows.
template <class Launch> void launchStrips(int height, Launch launch) {
    constexpr int rows = maxGridY & ~3;
    for (int start = 0; start < height; start += rows)
        launch(start, std::min(rows, height - start));
}
} // namespace

const char *checkCudaV4(int height, bool sparse) {
    // The sparse tensor and dense transfer have the tightest remaining
    // height limits. BP and fringe use multiple launches for tall images.
    if (height > maxGridY * (sparse ? seedRows : 8))
        return "LGCR: frame height exceeds the CUDA grid limit";
    // All spatial and temporal kernels share one CUDA image. Enumerating
    // a device alone does not guarantee a loadable cubin or PTX target.
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, residual) != cudaSuccess) {
        cudaGetLastError();
        return "LGCR: resident frames require a CUDA device compatible with this build";
    }
    return nullptr;
}

bool launchV4(void *native, V4Job j, float *d) {
    auto s = static_cast<cudaStream_t>(native);
    int w = j.bp.width, h = j.bp.height, n = w * h, W = 2 * w, H = 2 * h;
    dim3 block(32, 8);
    auto grid = [](int x, int y, int z = 1) { return dim3((x + 31) / 32, (y + 7) / 8, z); };
    auto front = j.frontStream ? static_cast<cudaStream_t>(j.frontStream) : s;
    // Storage in units of w*h floats. Bank 0 always reads UV at 8..9.
    // Bank 0 uses 13..16 for Y. Bank 1 uses 41..42 for UV followed
    // by 43..46 for Y. Only the resident pipeline can use both banks.
    // HR output 0..7 and activity 10 live until BP. Mask 11..12 becomes
    // residuals. Guides 17..21 and tile flags 22 remain live through detail.
    // Seed bits, then temporary detail, reuse 23..26 before affine 23..30,
    // competing model 31..35 and mutual 36. Smoothed detail uses 37..40.
    const int uv = j.inputBank ? 41 : 8;
    j.inputs = d + (uv - 8) * n;
    j.luma = d + (j.inputBank ? 43 : 13) * n;
    if (j.inputBank) j.statistics = static_cast<unsigned char *>(j.statistics) + statsBytes;
    auto *model = static_cast<float *>(j.statistics);
    auto dispatch = [&](auto func) {
        if (j.bits == 32)
            func(float{});
        else if (j.bits == 8)
            func(uint8_t{});
        else
            func(uint16_t{});
    };
    const int peak = j.bits == 32 ? 1 : (1 << j.bits) - 1;
    if (!j.directFloat)
        dispatch([&](auto type) {
            unpack<decltype(type)><<<grid(w, h), block, 0, front>>>(j, j.inputs, peak, 1.f / peak);
        });
    // The exported planes are no longer read after unpack.
    if (j.readSemaphore) {
        auto sem = static_cast<cudaExternalSemaphore_t>(j.readSemaphore);
        cudaExternalSemaphoreSignalParams signal{};
        signal.params.fence.value = j.readValue;
        if (cudaSignalExternalSemaphoresAsync(&sem, &signal, 1, s) != cudaSuccess) return false;
    }

    // Spatial reconstruction only needs the unpacked bank. A stream wait
    // captures the current event record, so we can reuse the same event
    // below to publish the model while the spatial kernels read YUV.
    auto ready = static_cast<cudaEvent_t>(j.modelEvent);
    if (j.frontStream &&
        (cudaEventRecord(ready, front) != cudaSuccess || cudaStreamWaitEvent(s, ready) != cudaSuccess))
        return false;
    if (j.adaptive && !blind::estimate(j, j.inputs, front)) return false;
    if (j.modelEvent && j.adaptive) {
        if (cudaMemcpyAsync(j.modelOut, j.statistics, 3 * sizeof(float), cudaMemcpyDeviceToHost, front) !=
                cudaSuccess ||
            cudaEventRecord(ready, front) != cudaSuccess)
            return false;
    }

    const dim3 downGrid((w + 31) / 32, (h + 31) / 32);
    if (j.sparse) {
        tensor<<<dim3((W + 223) / 224, (H + seedRows - 1) / seedRows), block, 0, s>>>(j, d);
        const int words = (W + 31) / 32;
        dilateMask<<<dim3((words + 29) / 30, (H + 7) / 8), block, 0, s>>>(
            words, H, reinterpret_cast<unsigned *>(d + 23 * n), reinterpret_cast<unsigned *>(d + 11 * n));
    }
    auto *active = j.sparse && w < (1 << 23) && h < (1 << 23) && j.stretch <= 2.f
                       ? reinterpret_cast<unsigned *>(d + 22 * n)
                       : nullptr;
    if (active) markTiles<<<downGrid, 32, 0, s>>>(W, H, reinterpret_cast<unsigned *>(d + 11 * n), active);
    const dim3 guides(4 * downGrid.x, downGrid.y);
    if (j.bp.sx == 0)
        buildGuides<true><<<guides, block, 0, s>>>(w, h, j.down, j.luma, d + 17 * n, active);
    else
        buildGuides<false><<<guides, block, 0, s>>>(w, h, j.down, j.luma, d + 17 * n, active);
    dim3 tiles((W + 31) / 32, (H + 31 + int(j.bp.sy <= 0)) / 32, 2);
    splineTile<false><<<tiles, block, 0, s>>>(j, d, active != nullptr);
    tiles.z = 1;
    splineTile<true><<<tiles, block, 0, s>>>(j, d, active != nullptr);
    smoothDetail<<<dim3((W + 29) / 30, (H + 63) / 64), block, 0, s>>>(
        W, H, d + 23 * n, d + 37 * n, active ? d + 11 * n : nullptr, j.bits != 32 && (j.fringe || j.fringeBP));
    if (j.ms > 0) mutual<<<grid(w, h), block, 0, s>>>(w, h, d, d + 36 * n, j.sparse, j.inputs);
    regress<<<dim3((w + 27) / 28, (h + 3) / 4), dim3(32, 4), 0, s>>>(j, d);
    if (cudaMemsetAsync(d + 10 * n, 0, n * sizeof(float), s) != cudaSuccess) return false;
    if (j.bmSigma > 0 && W >= 8 && H >= 8) {
        transferBeforeBM<<<grid(W, H), block, 0, s>>>(j, d);
        if (!bm::run(s, d, j)) return false;
        refineAfterBM<<<grid(W, H), block, 0, s>>>(j, d);
    } else {
        transfer<<<grid(W, H), block, 0, s>>>(j, d);
    }
    const bool project = j.bp.step > 0;
    const bool fringe = (j.fringe || (j.fringeBP && project)) && W > 2 * fringeRadius && H > 2 * fringeRadius;
    // Dedicated host slots reuse 17..20 for integer output. Stage the
    // projected UV pairs in 26..33 and keep 36 for BP block flags.
    // BM can replace 37..39 with Q26 weights, leaving detail in 40.
    const int blocks = (w + pairsPerBlock - 1) / pairsPerBlock;
    auto *mask = reinterpret_cast<unsigned *>(d + 37 * n);
    auto *marked = project ? reinterpret_cast<unsigned *>(d + 36 * n) : nullptr;
    float *projected = d + 26 * n;
    if (fringe) {
        if (marked && cudaMemsetAsync(marked, 0, blocks * h * sizeof(unsigned), s) != cudaSuccess) return false;
        // Unrestricted float inputs may contain NaNs with arbitrary payloads.
        if (j.bits == 32 && cudaMemsetAsync(mask, 0, 4 * n * sizeof(unsigned), s) != cudaSuccess) return false;
        const FringeView view{W, H, j.luma, d, d + 4 * n, j.inputs + 8 * n, j.inputs + 9 * n,
                              W, W, W, w, w, j.bp.sx, j.bp.sy};
        markFringe<<<grid(W, H), block, 0, s>>>(view, mask, marked, blocks);
    }

    // BP is the first consumer of the model. Join before releasing the bank.
    if (j.frontStream && cudaStreamWaitEvent(s, ready) != cudaSuccess) return false;
    if (project) {
        launchStrips(h, [&](int start, int rows) {
            residual<<<dim3((w + strip - 1) / strip, rows), strip, 0, s>>>(
                j.bp, d, d + 11 * n, d + 12 * n, model, j.inputs + 8 * n, start);
        });
        dispatch([&](auto type) {
            Output<decltype(type)> dst{{j.dst[1], j.dst[2]}, float(peak)};
            // Infer the sample type from dst. NVCC with MSVC loses the
            // outer generic lambda parameter inside nested launches.
            launchStrips(h, [&](int start, int rows) {
                auto apply = [&](auto sparse) {
                    update<decltype(sparse)::value><<<dim3(blocks, rows, 2), strip, 0, s>>>(
                        j.bp, d, d + 11 * n, model, j.inputs + 8 * n, dst, marked, projected, start);
                };
                if (fringe)
                    apply(std::true_type{});
                else
                    apply(std::false_type{});
            });
        });
    }
    if (fringe) {
        dispatch([&](auto type) {
            Output<decltype(type)> dst{{j.dst[1], j.dst[2]}, float(peak)};
            launchStrips(h, [&](int start, int rows) {
                finishFringe<<<dim3(blocks, rows), strip, 0, s>>>(
                    W, H, d, project ? projected : d, mask, marked, j.fringeBP, j.fringe, dst, start);
            });
        });
    } else if (!project && !j.directFloat) {
        dispatch([&](auto type) {
            Output<decltype(type)> dst{{j.dst[1], j.dst[2]}, float(peak)};
            pack<<<grid(W, H, 2), block, 0, s>>>(W, H, d, dst);
        });
    }
    if (j.frontStream && cudaEventRecord(static_cast<cudaEvent_t>(j.consumed), s) != cudaSuccess)
        return false;
    if (model && !j.modelEvent &&
        cudaMemcpyAsync(j.modelOut, model, 3 * sizeof(float), cudaMemcpyDeviceToHost, s) != cudaSuccess)
        return false;
    return cudaGetLastError() == cudaSuccess;
}
} // namespace lgcr
