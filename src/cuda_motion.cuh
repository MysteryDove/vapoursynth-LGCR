// Included by cuda_bp.cu. Block matching and validation share the same
// decimated luma samples and run on the caller's stream.
#pragma once
#include "cuda_temporal.h"
#include <climits>
#include <cuda_runtime.h>

namespace lgcr {
namespace temporal_motion {

constexpr int samples = temporalBlock / 2;
constexpr unsigned full = 0xffffffffu;
// A 13x13 search needs seven horizontal pairs per row (91 lanes).
constexpr int pairCount = 7, pairThreads = 96, pairPitch = 32 + pairCount;

// Split a 28-pixel row by bit 1 of x. Each half keeps adjacent pairs
// together, so offsets 0,1,4,5,8,9,12 become consecutive banks 0..6.
__device__ constexpr int pairColumn(int x) {
    return (x / 4) * 2 + x % 2 + (x / 2 % 2) * 14;
}

template <class T>
__device__ float code(Surface p, int x, int y) {
    return float(reinterpret_cast<const T *>(p.data + y * p.pitch)[x]);
}

template <class T>
__device__ float luma(Surface p, int x, int y, float peak, float scale) {
    const float v = code<T>(p, x, y);
    return sizeof(T) == 4 ? v : normalizeCode(v, peak, scale);
}

using Score = unsigned long long;

__device__ Score warpMin(Score value) {
#if __CUDA_ARCH__ >= 800
    // Native 32-bit reductions select the cost, then only its tie-break keys.
    const unsigned cost = unsigned(value >> 32);
    const unsigned best = __reduce_min_sync(full, cost);
    return (Score(best) << 32) | __reduce_min_sync(full, cost == best ? unsigned(value) : ~0u);
#else
#pragma unroll
    for (int step = 16; step; step >>= 1)
        value = min(value, __shfl_xor_sync(full, value, step));
    return value;
#endif
}

template <class T>
__device__ T warpSum(T value) {
#pragma unroll
    for (int step = 16; step; step >>= 1)
        value += __shfl_down_sync(full, value, step);
    return value;
}

// One CTA per reference and 16x16 block. A lane owns one or two displacements,
// preserving the CPU's row-major SAD order even for nearly tied matches.
template <class T, bool Cached, bool Paired = false>
__global__ void search(const __grid_constant__ TemporalJob job, int bw, float peak, float scale) {
    extern __shared__ float tile[];
    __shared__ float center[samples * samples];
    __shared__ Score winners[8];
    __shared__ float sad0;
    const int tid = threadIdx.x, lane = tid % 32;
    const int ref = blockIdx.y;
    const int x = (int(blockIdx.x) % bw) * temporalBlock;
    const int y = (int(blockIdx.x) / bw) * temporalBlock;
    const int w = Paired ? temporalBlock : min(temporalBlock, job.width - x);
    const int h = min(temporalBlock, job.height - y);
    const int r = Paired ? 6 : job.search, side = 2 * r + 1;
    const int threads = Paired ? pairThreads : int(blockDim.x);
    const float count = float(((w + 1) / 2) * ((h + 1) / 2));
    const float margin = .1f * job.tolerance * count;
    const Surface cur = job.center.plane[0], other = job.refs[ref].plane[0];
    const int u = 2 * (tid % samples), v = 2 * (tid / samples);
    bool different = false;
    if (tid < samples * samples && u < w && v < h) {
        const float a = luma<T>(cur, x + u, y + v, peak, scale);
        center[tid] = a;
        different = a != luma<T>(other, x + u, y + v, peak, scale);
    }

    int dx = 0, dy = 0;
    float cost = 0.f;
    if (__syncthreads_or(different)) {
        // A pitch congruent to the number of lanes per candidate row maps
        // consecutive displacements to distinct shared-memory banks.
        const int pitch = Paired ? pairPitch : 32 + side;
        if constexpr (Cached) {
            for (int j = tid / 32; j < temporalBlock + 2 * r; j += threads / 32) {
                const int sy = y + j - r;
                for (int i = lane; i < temporalBlock + 2 * r; i += 32) {
                    const int sx = x + i - r;
                    const int col = Paired ? pairColumn(i) : i;
                    if (unsigned(sx) < unsigned(job.width) && unsigned(sy) < unsigned(job.height))
                        tile[j * pitch + col] = luma<T>(other, sx, sy, peak, scale);
                    else if constexpr (Paired)
                        tile[j * pitch + col] = 0.f; // A discarded partner may still read the halo.
                }
            }
            __syncthreads();
        }
        Score best = ~Score(0);
        auto consider = [&](int a, int b, int k, float sad) {
            if (!a && !b) sad0 = sad;
            // Nonnegative float bits sort by SAD. Ties prefer shorter
            // Manhattan distance, then the earlier row-major candidate.
            const unsigned key = ((abs(a) + abs(b)) << 16) | k;
            best = min(best, (Score(__float_as_uint(sad)) << 32) | key);
        };
        if constexpr (Paired) {
            // Shifts two pixels apart share seven samples per row. Each
            // accumulator still visits the center samples in CPU order.
            // The last lane of each row owns just the final +6 displacement.
            const int row = tid / pairCount, col = tid % pairCount;
            const int first = (col / 2) * 4 + col % 2;
            const int a = first - r, b = row - r;
            if (row < side && y + b >= 0 && y + b <= job.height - h) {
                float left = 0.f, right = 0.f;
                for (int j = 0; j < h; j += 2) {
                    const float *line = tile + (row + j) * pitch + col;
                    float prev = line[0];
#pragma unroll
                    for (int i = 0; i < samples; ++i) {
                        const float c = center[(j / 2) * samples + i];
                        const float next = line[pairColumn(2 * i + 2)];
                        left += fabsf(c - prev);
                        right += fabsf(c - next);
                        prev = next;
                    }
                }
                const int k = row * side + first;
                if (x + a >= 0 && x + a <= job.width - w)
                    consider(a, b, k, left);
                if (first + 2 < side && x + a + 2 >= 0 && x + a + 2 <= job.width - w)
                    consider(a + 2, b, k + 2, right);
            }
        } else {
            for (int k = tid; k < side * side; k += threads) {
                const int a = k % side - r, b = k / side - r;
                if (x + a < 0 || y + b < 0 || x + a > job.width - w || y + b > job.height - h)
                    continue;
                float sad = 0.f;
                for (int j = 0; j < h; j += 2) {
#pragma unroll
                    for (int i = 0; i < temporalBlock; i += 2) {
                        if (i < w) {
                            const float z = Cached ? tile[(j + b + r) * pitch + i + a + r]
                                                   : luma<T>(other, x + a + i, y + b + j, peak, scale);
                            sad += fabsf(center[(j / 2) * samples + i / 2] - z);
                        }
                    }
                }
                consider(a, b, k, sad);
            }
        }
        best = warpMin(best);
        if (!lane) winners[tid / 32] = best;
        __syncthreads();
        if (tid >= 32) return;
        best = warpMin(tid < threads / 32 ? winners[tid] : ~Score(0));
        const float minimum = __uint_as_float(unsigned(best >> 32));
        cost = sad0;
        if (sad0 - minimum > margin) {
            const int k = int(best & 0xffff);
            dx = k % side - r;
            dy = k / side - r;
            cost = minimum;
        }
    }
    if (tid >= 32) return;

    // Validate on the original codes. The signed chroma bias lets errors
    // on opposite sides of an edge cancel while rejecting a change in hue.
    double sum = 0., sum2 = 0.;
    float y2 = 0.f, du = 0.f, dv = 0.f;
    __shared__ float3 residuals[samples * samples];
    auto accumulate = [&](float3 delta) {
        y2 += delta.x * delta.x;
        du += delta.y;
        dv += delta.z;
    };
#pragma unroll
    for (int i = tid; i < samples * samples; i += 32) {
        const int a = 2 * (i % samples), b = 2 * (i / samples);
        if (a < w && b < h) {
            const double z = center[i];
            sum += z;
            sum2 += z * z;
            auto delta = [&](int p) {
                return code<T>(job.center.plane[p], x + a, y + b) -
                       code<T>(job.refs[ref].plane[p], x + a + dx, y + b + dy);
            };
            const float3 d = make_float3(delta(0), delta(1), delta(2));
            residuals[i] = d;
            accumulate(d);
        }
    }
    __syncwarp();
    sum = warpSum(sum);
    sum2 = warpSum(sum2);
    y2 = warpSum(y2);
    du = warpSum(du);
    dv = warpSum(dv);
    if (lane) return;

    const float t = job.tolerance;
    // A full block has 64 samples. Scaling by a power of two is exact
    // and avoids two double-precision divisions on the common path.
    constexpr double fullCount = samples * samples;
    const double mean = count == fullCount ? sum * (1. / fullCount) : sum / count;
    const double moment = count == fullCount ? sum2 * (1. / fullCount) : sum2 / count;
    const float var = float(fmax(0., moment - mean * mean));
    const float sad = cost / count;
    const float match = 1.f / (1.f + sad * sad * (1.f / (t * t)));
    const float noiseVariance = __fmul_rn(.25f * t, t);
    float conf = match * (var / (var + noiseVariance));
    if (!dx && !dy) conf = fmaxf(conf, .9f);
    if (conf >= .05f) {
        const float gate = 1.f / (peak * fminf(.03f, t));
        auto validate = [&]() {
            const float bias = fmaxf(fabsf(du), fabsf(dv)) / count;
            const float error = gate * gate * fmaxf(y2 / count, 4.f * bias * bias);
            return conf * fminf(1.f, fmaxf(0.f, 2.f - 6.f * error));
        };
        float valid = validate();
        // A tiny change near the cutoff can discard an entire block.
        // Replay only those borderline sums in the CPU's sample order.
        if (fabsf(valid - .05f) < 5e-5f) {
            y2 = du = dv = 0.f;
#pragma unroll 1
            for (int b = 0; b < h; b += 2) {
#pragma unroll 1
                for (int a = 0; a < w; a += 2)
                    accumulate(residuals[(b / 2) * samples + a / 2]);
            }
            valid = validate();
        }
        conf = valid;
    }
    job.vectors[size_t(ref) * gridDim.x + blockIdx.x] = {int16_t(dx), int16_t(dy), conf};
    if (x && y && x + temporalBlock < job.width && y + temporalBlock < job.height && conf >= .05f)
        atomicAdd(job.matched + ref, 1u);
}

} // namespace temporal_motion

bool launchTemporalSearch(void *native, const TemporalJob &job) {
    if (!job.count) return true;
    if (job.count < 0 || job.count > maxTemporalRefs || job.width <= 0 || job.height <= 0 ||
        job.search < 0 || job.search > 64)
        return false;
    const int bw = (job.width - 1) / temporalBlock + 1;
    const int bh = (job.height - 1) / temporalBlock + 1;
    if (bw > INT_MAX / bh) return false;
    auto stream = static_cast<cudaStream_t>(native);
    if (cudaMemsetAsync(job.matched, 0, job.count * sizeof(unsigned), stream) != cudaSuccess)
        return false;
    const dim3 grid(bw * bh, job.count);
    const int peak = job.bits == 32 ? 1 : (1 << job.bits) - 1;
    const int r = job.search;
    const int threads = r <= 3 ? 64 : r <= 6 ? 192 : 256;
    auto run = [&](auto type) {
        using T = decltype(type);
        // Wide searches would exceed the portable shared-memory limit.
        if (r <= 32) {
            // Standard widths have no short horizontal block. Keep the
            // partial last row for heights such as 1080.
            const bool paired = r == 6 && job.width % temporalBlock == 0;
            const int pitch = paired ? temporal_motion::pairPitch : 33 + 2 * r;
            const size_t bytes = pitch * (temporalBlock + 2 * r) * sizeof(float);
            if (paired)
                temporal_motion::search<T, true, true><<<grid, temporal_motion::pairThreads, bytes, stream>>>(
                    job, bw, peak, 1.f / peak);
            else
                temporal_motion::search<T, true><<<grid, threads, bytes, stream>>>(job, bw, peak, 1.f / peak);
        } else {
            temporal_motion::search<T, false><<<grid, threads, 0, stream>>>(job, bw, peak, 1.f / peak);
        }
    };
    if (job.bits == 32) run(float{});
    else if (job.bits == 8) run(uint8_t{});
    else run(uint16_t{});
    return cudaGetLastError() == cudaSuccess;
}
} // namespace lgcr
