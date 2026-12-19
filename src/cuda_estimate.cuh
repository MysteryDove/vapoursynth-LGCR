// Device-side version of degradation.cpp. Keep patch order deterministic,
// including the tie break when searching a cell for the strongest edge.
namespace blind {
using namespace estimator;
struct Cell {
    int x, y;
    Patch a, b;
    float energy;
};
struct Candidate {
    Patch p;
    float energy;
};
struct Quality {
    int strong, weak, otherStrong, otherWeak;
    double curvature, energy;
    __device__ void add(const Quality &q) {
        strong += q.strong;
        weak += q.weak;
        otherStrong += q.otherStrong;
        otherWeak += q.otherWeak;
        curvature += q.curvature;
        energy += q.energy;
    }
};
// The patch reduction sums three kernel costs and their support.
// The spectral reduction sums four squared finite differences.
struct Sum4 {
    double v[4];
    __device__ void add(const Sum4 &other) {
        for (int i = 0; i < 4; ++i) v[i] += other.v[i];
    }
};
// The quality grid covers at most 96 samples per axis. The band
// grid samples up to 128 lines per axis in each chroma plane.
constexpr int qualityCols = 6, qualityRows = 12, bandLines = 128;
constexpr int qualityCount = qualityCols * qualityRows * 2, bandCount = bandLines * 4;
struct Stats {
    float model[3];
    int samples, hits;
    Cell cells[400];
    Candidate candidates[400][21];
    Sum4 costs[400];
    Sum4 bands[bandCount];
    Quality quality[qualityCount];
};
static_assert(sizeof(Stats) <= statsBytes);
static_assert(v4Planes * sizeof(float) % alignof(Stats) == 0);
static_assert(frontPlanes * sizeof(float) % alignof(Stats) == 0);

// Lanes 0 through 5 compute the moments and lanes 0 through 24 subtract
// the fit. Accumulate the moments and energy in the original patch order.
__device__ float detrendWarp(float &value) {
    constexpr unsigned warp = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    double term = 0;
#pragma unroll
    for (int i = 0; i < 25; ++i) {
        float p = __shfl_sync(warp, value, i);
        const int x = i % 5 - 2, y = i / 5 - 2;
        float k = lane == 0   ? 1
                  : lane == 1 ? x
                  : lane == 2 ? y
                  : lane == 3 ? x * x - 2
                  : lane == 4 ? y * y - 2
                              : x * y;
        term += p * k;
    }
    const double dc = __shfl_sync(warp, term, 0), dx = __shfl_sync(warp, term, 1),
                 dy = __shfl_sync(warp, term, 2), xx = __shfl_sync(warp, term, 3),
                 yy = __shfl_sync(warp, term, 4), xy = __shfl_sync(warp, term, 5);
    const int x = lane % 5 - 2, y = lane / 5 - 2;
    value -= float(dc / 25 + (dx * x + dy * y) / 50 + (xx * (x * x - 2) + yy * (y * y - 2)) / 70 +
                   xy * x * y / 100);
    float energy = 0;
#pragma unroll
    for (int i = 0; i < 25; ++i) {
        float p = __shfl_sync(warp, value, i);
        energy += p * p;
    }
    return energy;
}
__global__ void selectCells(int w, int h, const float *u, const float *v, Stats *stats, int sx, int sy) {
    int index = blockIdx.x, t = threadIdx.x, x0 = 3 + index % 20 * sx, y0 = 3 + index / 20 * sy;
    Cell &c = stats->cells[index];
    if (x0 > w - 8 || y0 > h - 8) {
        if (!t) c.energy = 0;
        return;
    }
    int nx = (sx + 3) / 4, ny = (sy + 3) / 4;
    float best = 0;
    int pos = 0;
    if (sx > 3 || sy > 3)
        for (int i = t; i < nx * ny; i += 128) {
            int x = x0 + 4 * (i % nx), y = y0 + 4 * (i / nx);
            if (x > w - 8 || y > h - 8) continue;
            auto contrast = [&](const float *p) {
                p += y * w + x;
                float a = p[2 * w + 4] - p[2 * w], b = p[4 * w + 2] - p[2];
                return a * a + b * b;
            };
            float m = contrast(u) + contrast(v);
            if (m > best) {
                best = m;
                pos = i;
            }
        }
    __shared__ float values[128];
    __shared__ int indices[128];
    values[t] = best;
    indices[t] = pos;
    for (int n = 64; n; n /= 2) {
        __syncthreads();
        if (t < n &&
            (values[t + n] > values[t] || (values[t + n] == values[t] && indices[t + n] < indices[t]))) {
            values[t] = values[t + n];
            indices[t] = indices[t + n];
        }
    }
    __syncthreads();
    if (t < 64) {
        const int i = t % 32;
        const int x = x0 + 4 * (indices[0] % nx), y = y0 + 4 * (indices[0] / nx);
        const int p = (y + i / 5) * w + x + i % 5;
        float raw = i < 25 ? (t < 32 ? u : v)[p] : 0;
        float energy = detrendWarp(raw);
        if (!t) {
            c.x = x;
            c.y = y;
        }
        if (i < 25) (t < 32 ? c.a : c.b)[i] = raw;
        if (!i) values[t / 32] = energy;
    }
    __syncthreads();
    if (!t) c.energy = values[0] + values[1];
}
__global__ void candidates(int w, int h, const float *y, const BlurFilter *bank, Stats *stats) {
    int i = blockIdx.x, k = blockIdx.y, t = threadIdx.x;
    auto &c = stats->cells[i];
    if (c.energy < .0025f) return;
    auto &fx = bank[2 * k], &fy = bank[2 * k + 1];
    __shared__ float tmp[5][39];
    int r = t / 5, x = t % 5;
    if (r >= fy.first && r <= fy.last + 8) {
        float v = 0;
        for (int a = fx.first; a <= fx.last; ++a)
            v += fx.w[a] * at(y, w, h, 2 * (c.x + x) + a - radius, 2 * c.y + r - radius);
        tmp[x][r] = v;
    }
    __syncthreads();
    if (t >= 32) return;
    float v = 0;
    if (t < 25) {
        for (int a = fy.first; a <= fy.last; ++a)
            v += fy.w[a] * tmp[x][2 * r + a];
    }
    auto &result = stats->candidates[i][k];
    float energy = detrendWarp(v);
    if (!t) result.energy = energy;
    if (t < 25) result.p[t] = v * (1.f / sqrtf(energy + 1e-12f));
}

// Each of the 21 candidate filters has one lane. Adjacent blur
// levels exchange the two ordered dot products in registers.
__global__ void scores(Stats *stats) {
    constexpr unsigned warp = 0xffffffffu;
    int index = blockIdx.x, lane = threadIdx.x;
    auto &c = stats->cells[index];
    auto *out = stats->costs[index].v;
    // Rejected cells still participate in the final reduction.
    if (lane < 4) out[lane] = 0;
    if (c.energy < .0025f) return;
    const int id = min(lane, 20);
    auto *z = stats->candidates[index] + id;
    double u = 0, v = 0, dot = 0;
#pragma unroll
    for (int k = 0; k < 25; ++k) {
        float p = z->p[k];
        u += p * c.a[k];
        v += p * c.b[k];
        dot += p * __shfl_up_sync(warp, p, 1);
    }
    double pu = __shfl_up_sync(warp, u, 1), pv = __shfl_up_sync(warp, v, 1);
    double e = u * u + v * v;
    if (id % 7) {
        double aa = pu * pu + pv * pv, ab = pu * u + pv * v, first = ab - aa * dot, second = ab - e * dot;
        if (first > 0 && second > 0) {
            double t = first / (first + second), a = pu + t * (u - pu), b = pv + t * (v - pv),
                   len = 1 - 2 * t * (1 - t) * (1 - dot);
            if (len > 1e-6) e = fmax(e, (a * a + b * b) / len);
        }
    }
    double err = fmin(1., fmax(0., 1 - e / c.energy));
    double minimum = err;
#pragma unroll
    for (int k = 1; k < 7; ++k)
        minimum = fmin(minimum, __shfl_down_sync(warp, err, k));
    // Keep the three group minima in registers. Indexing a local array
    // by lane can force the compiler to allocate a stack frame.
    const double area = __shfl_sync(warp, minimum, 0);
    const double lanczos = __shfl_sync(warp, minimum, 7);
    const double triangle = __shfl_sync(warp, minimum, 14);
    const double best = fmin(area, fmin(lanczos, triangle));
    if (best >= .25 || !__any_sync(warp, z->energy >= .0025f)) return;
    double weight = fminf(1, c.energy / .015f) * (1 - best) * (1 - best) / (1 + best / .015);
    if (lane == 3) out[3] = weight;
    if (lane < 3) {
        const double cost = lane == 0 ? area : (lane == 1 ? lanczos : triangle);
        out[lane] = weight * fmin(2., log((cost + .0001) / (best + .0001)));
    }
}
// Match the fixed reduction order of the Vulkan estimator. Each block
// publishes one partial sum instead of contending on frame-wide atomics.
template <class T> __device__ void sum128(T *totals, int t, T value) {
    totals[t] = value;
    for (int stride = 64; stride; stride >>= 1) {
        __syncthreads();
        if (t < stride) totals[t].add(totals[t + stride]);
    }
}

__device__ Quality sampleQuality(int w, int h, const float *u, int dx, int dy) {
    int r = blockIdx.y * blockDim.y + threadIdx.y, y = r * dy;
    int x = (blockIdx.x * blockDim.x + threadIdx.x) * dx + 4 * (r % (dx / 4));
    if (x + 5 >= w || y + 5 >= h) return {};
    const float *p = u + blockIdx.z * w * h + y * w + x;
    Quality q{};
    for (int shift = 0; shift < 2; ++shift) {
        float b[3][4];
        for (int j = 0; j < 4; ++j) {
            auto *s = p + j * w + 2 * shift * (w + 1);
            float a = s[0] - s[3], d = s[1] - s[2];
            b[0][j] = 2 * a + d;
            b[1][j] = (s[0] - s[1]) + (s[3] - s[2]);
            b[2][j] = a - 2 * d;
        }
        int strong = 0, weak = 0;
        auto count = [&](float v) {
            strong += fabsf(v) > 22.5f / 255;
            weak += fabsf(v) > 5.5f / 255;
        };
        for (int k = 0; k < 3; ++k) {
            auto *s = b[k];
            float a = s[0] - s[3], d = s[1] - s[2];
            if (k) count(2 * a + d);
            count((s[0] - s[1]) + (s[3] - s[2]));
            count(a - 2 * d);
        }
        (shift ? q.otherStrong : q.strong) = strong;
        (shift ? q.otherWeak : q.weak) = weak;
    }
    double e = 0, c = 0;
    for (int j = 1; j <= 4; ++j)
        for (int i = 1; i <= 4; ++i) {
            auto *s = p + j * w + i;
            float a = *s - s[-1], b = *s - s[-w], lap = a + b + (*s - s[1]) + (*s - s[w]);
            e += a * a + b * b;
            c += lap * lap;
        }
    q.energy = e;
    q.curvature = c;
    return q;
}
__global__ void quality(int w, int h, const float *u, Stats *stats, int dx, int dy) {
    __shared__ Quality totals[128];
    const int t = threadIdx.y * blockDim.x + threadIdx.x;
    sum128(totals, t, sampleQuality(w, h, u, dx, dy));
    const int index = blockIdx.x + qualityCols * (blockIdx.y + qualityRows * blockIdx.z);
    if (!t) stats->quality[index] = totals[0];
}
__global__ void lobes(int w, int h, const float *u, Stats *stats) {
    Grid g(w, h);
    int i = blockIdx.z ? g.y : g.x, step = blockIdx.z ? w : 1;
    if (g.outside() || i < 2 || i >= (blockIdx.z ? h : w) - 3) return;
    u += g.p;
    const float *v = u + w * h;
    float a = u[step] - u[0], b = v[step] - v[0], e = a * a + b * b;
    if (e <= .04f * .04f) return;
    for (int k = -1; k <= 1; k += 2) {
        auto delta = [&](const float *s, int n) { return s[(n + 1) * step] - s[n * step]; };
        float x = delta(u, k), y = delta(v, k), p = delta(u, 2 * k), q = delta(v, 2 * k), r = p * a + q * b;
        if (x * x + y * y >= .2f * e || p * p + q * q >= .1f * e || fabsf(r) >= .15f * e) continue;
        atomicAdd(&stats->samples, 1);
        if (x * a + y * b < -.05f * e && r > 0) atomicAdd(&stats->hits, 1);
    }
}
// A block owns one sampled row or column. Keep the four difference
// orders together and normalize each line before combining orientations.
__global__ void band(int w, int h, const float *u, Stats *stats) {
    const int slot = blockIdx.y, line = blockIdx.x, t = threadIdx.x;
    const bool vertical = slot & 1;
    const int n = vertical ? h : w, count = vertical ? w : h, step = vertical ? w : 1;
    const int j = line * max(1, count / 64);
    Sum4 sum{};
    if (j < count) {
        const float *s = u + (slot / 2) * w * h + j * (vertical ? 1 : w);
        for (int i = t; i < n - 2; i += 128) {
            float v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
                v[k] = i + k < n ? s[(i + k) * step] : 0;
#pragma unroll
            for (int k = 1; k <= 7; ++k) {
#pragma unroll
                for (int r = 0; r < 8 - k; ++r)
                    v[r] = v[r + 1] - v[r];
                if ((k == 2 || k == 3 || k >= 6) && i + k < n)
                    sum.v[k < 6 ? k - 2 : k - 4] += double(v[0]) * v[0];
            }
        }
    }
    __shared__ Sum4 totals[128];
    sum128(totals, t, sum);
    if (!t) {
        auto &partial = stats->bands[slot * bandLines + line];
        for (int k = 0; k < 4; ++k) {
            const int order = k < 2 ? k + 2 : k + 4;
            partial.v[k] = totals[0].v[k] / (n - order);
        }
    }
}
__global__ void decide(Stats *s, bool frame, bool softGate) {
    const int tid = threadIdx.x;
    __shared__ Sum4 costs[128], bands[128];
    __shared__ Quality quality[128];
    Sum4 cellSum{}, bandSum{};
    Quality qualitySum{};
    for (int i = tid; i < 400; i += 128) cellSum.add(s->costs[i]);
    if (frame || softGate)
        for (int i = tid; i < qualityCount; i += 128) qualitySum.add(s->quality[i]);
    if (softGate)
        for (int i = tid; i < bandCount; i += 128) bandSum.add(s->bands[i]);
    sum128(costs, tid, cellSum);
    sum128(quality, tid, qualitySum);
    sum128(bands, tid, bandSum);
    if (tid) return;
    const auto &q = quality[0];
    const auto *cost = costs[0].v;
    const double support = cost[3];
    if (support <= 0) return;
    float l = (cost[0] - cost[1]) / support, t = (cost[0] - cost[2]) / support;
    auto sat = [](float x) { return clip(x, 0, 1); };
    double rough = q.curvature / (q.energy + 1e-10);
    float gain = fmin(1., support / 2) * (.92f + .08f * sat(fmaxf(fabsf(l), t) / .035f));
    if (frame) {
        float ratio = (q.strong + 8.f) / (q.otherStrong + 8.f), detail = (q.weak + 8.f) / (q.otherWeak + 8.f);
        gain *= sat((ratio - .51f) / .27f) * sat(1 - sat(1.7 - rough) * sat((.68f - detail) / .20f) / .55f);
        if (gain <= 0) return;
    }
    float tri = sat((t - fmaxf(l, 0) - .02f) / .05f), fit = sat(.18f + l / .12f) * fmaxf(0, 1 - 2 * tri);
    float lobe = s->samples && fit < 1
                     ? sat((float(s->hits) / s->samples - .045f) / .03f) * sat(s->samples / 128.f)
                     : 0;
    float lanc = fit + (1 - fit) * lobe;
    tri *= 1 - lobe;
    if (softGate) {
        float risk = sat((1.1f - float(rough)) / .30f) * sat((l + .075f) / .04f);
        const auto *energy = bands[0].v;
        double mid = energy[1] / (energy[0] + 1e-12), tail = energy[3] / (energy[2] + 1e-12);
        if (risk > 0 && lanc < .68f && mid >= .65 && mid <= 1.9)
            risk *= sat((.65 + mid * (2.26 - .47 * mid) + .085 - tail) / .06);
        lanc += risk * fmaxf(0, .68f - lanc);
        tri *= 1 - risk;
    }
    s->model[0] = lanc;
    s->model[1] = tri;
    s->model[2] = gain;
}
bool estimate(V4Job j, const float *d, cudaStream_t stream) {
    int w = j.bp.width, h = j.bp.height, n = w * h;
    auto *s = static_cast<Stats *>(j.statistics);
    if (cudaMemsetAsync(s, 0, offsetof(Stats, cells), stream) != cudaSuccess) return false;
    if (w < 11 || h < 11) return true;
    auto *u = d + 8 * n;
    selectCells<<<400, 128, 0, stream>>>(w, h, u, u + n, s, std::max(3, (w + 9) / 20),
                                         std::max(3, (h + 9) / 20));
    candidates<<<dim3(400, 21), 224, 0, stream>>>(2 * w, 2 * h, j.luma, j.bank, s);
    scores<<<400, 32, 0, stream>>>(s);
    int dx = 4 * std::max(1, w / 192), dy = 4 * std::max(1, h / 192);
    if (j.frameGate || j.softGate)
        quality<<<dim3(qualityCols, qualityRows, 2), dim3(16, 8), 0, stream>>>(w, h, u, s, dx, dy);
    lobes<<<dim3((w + 31) / 32, (h + 7) / 8, 2), dim3(32, 8), 0, stream>>>(w, h, u, s);
    if (j.softGate) band<<<dim3(bandLines, 4), 128, 0, stream>>>(w, h, u, s);
    decide<<<1, 128, 0, stream>>>(s, j.frameGate, j.softGate);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace blind
