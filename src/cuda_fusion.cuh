// Included by cuda_bp.cu. Fusion works in native code values, just like
// the CPU temporal pass after the spatial reconstruction has been packed.
#pragma once
#include "cuda_temporal.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <type_traits>

namespace lgcr {
namespace temporal_fusion {

template<class T>
__device__ T *row(const Surface &s, int y) {
    return reinterpret_cast<T *>(s.data + y * s.pitch);
}

template<class T>
__device__ float3 sample(const TemporalFrame &frame, int x, int y) {
    return make_float3(float(row<T>(frame.plane[0], y)[x]),
                       float(row<T>(frame.plane[1], y)[x]),
                       float(row<T>(frame.plane[2], y)[x]));
}

template<class T>
__device__ T pack(float value) {
    if constexpr (std::is_same_v<T, float>) return value;
    else return T(value + .5f);
}

// One CTA covers one motion block. The motion search has already rejected
// out-of-frame displacements, including the partial last row and column.
// Keep the descriptors in parameter space even for a variable radius.
template<class T, bool SinglePair>
__global__ void fuse(const __grid_constant__ TemporalJob job, int blocks, int tested, float scale) {
    const int bx = blockIdx.x, by = blockIdx.z * gridDim.y + blockIdx.y;
    const int x = bx * temporalBlock + threadIdx.x, y = by * temporalBlock + threadIdx.y;
    if (x >= job.width || y >= job.height) return;

    const int index = by * gridDim.x + bx;
    const float3 c = sample<T>(job.center, x, y);

    float du = 0.f, dv = 0.f, weights = 0.f;
    auto accumulate = [&](int a, int b, float temporalWeight) {
        const bool pair = a != b;
        const auto left = job.vectors[size_t(a) * blocks + index];
        const auto right = job.vectors[size_t(b) * blocks + index];
        const float conf = fminf(left.confidence, right.confidence);
        if (conf < .05f || (pair && (left.dx != -right.dx || left.dy != -right.dy))) return;

        // Equal-distance references have the same temporal weight. Taking
        // the lower match count first gives the weaker of the two scene gates.
        const int matched = int(min(job.matched[a], job.matched[b]));
        const float miss = float(tested - matched) / (tested + 16);
        const float weight = temporalWeight * fminf(1.f, fmaxf(0.f, 1.5f - 7.f * miss));
        if (weight == 0.f) return;

        const float3 l = sample<T>(job.refs[a], x + left.dx, y + left.dy);
        const float3 r = pair ? sample<T>(job.refs[b], x + right.dx, y + right.dy) : l;
        const float lu = l.y - c.y, lv = l.z - c.z;
        const float ru = r.y - c.y, rv = r.z - c.z;
        const float luma = fmaxf(fabsf(l.x - c.x), fabsf(r.x - c.x));
        const float chroma = fmaxf(fmaxf(fabsf(lu), fabsf(lv)), fmaxf(fabsf(ru), fabsf(rv)));
        const float diff = fmaxf(fabsf(lu - ru), fabsf(lv - rv));
        // Either odd component changes the 4:2:0 phase. A lone reference
        // at a scene boundary has no corroborating sample, so halve its vote.
        const bool odd = pair && ((left.dx | left.dy) & 1);
        const float q = scale * fmaxf(.7f * luma, fmaxf((odd ? .24f : .5f) * chroma,
                                                       (odd ? 1.3f : .8f) * diff));
        const float gate = fmaxf(0.f, 1.f - (q * q) * (q * q));
        const float norm = conf * weight * (pair ? 1.f : .5f);
        const float w = norm * (gate * gate);
        du += w * (lu + ru);
        dv += w * (lv + rv);
        weights += 2.f * w;
    };
    if constexpr (SinglePair) {
        accumulate(0, 1, .5f);
    } else {
        for (int i = 0; i < job.count;) {
            const int a = i++;
            const int distance = job.refs[a].distance;
            const int b = i < job.count && job.refs[i].distance == distance ? i++ : a;
            accumulate(a, b, 1.f - float(distance) / (job.radius + 1));
        }
    }
    const float norm = 1.f / (1.f + weights);
    row<T>(job.dst[1], y)[x] = pack<T>(c.y + du * norm);
    row<T>(job.dst[2], y)[x] = pack<T>(c.z + dv * norm);
}

} // namespace temporal_fusion

bool launchTemporalFusion(void *native, const TemporalJob &job) {
    const int bw = 1 + (job.width - 1) / temporalBlock;
    const int bh = 1 + (job.height - 1) / temporalBlock;
    // Both complete and partial border blocks are excluded by validateMotion.
    const int tested = std::max(0, bw - 2) * std::max(0, bh - 2);
    const int peak = job.bits == 32 ? 1 : (1 << job.bits) - 1;
    const float scale = 1.f / (peak * std::min(.03f, job.tolerance));
    // Split very tall images over z to stay within the y grid limit.
    const dim3 grid(bw, std::min(bh, 65535), 1 + (bh - 1) / 65535);
    const dim3 block(temporalBlock, temporalBlock);
    auto stream = static_cast<cudaStream_t>(native);
    auto dispatch = [&](auto type) {
        using T = decltype(type);
        if (job.radius == 1 && job.count == 2)
            temporal_fusion::fuse<T, true><<<grid, block, 0, stream>>>(job, bw * bh, tested, scale);
        else
            temporal_fusion::fuse<T, false><<<grid, block, 0, stream>>>(job, bw * bh, tested, scale);
    };
    if (job.bits == 32) dispatch(float{});
    else if (job.bits == 8) dispatch(uint8_t{});
    else dispatch(uint16_t{});
    return cudaGetLastError() == cudaSuccess;
}

} // namespace lgcr
