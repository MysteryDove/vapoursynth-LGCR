#pragma once
#include "cuda_bp.h"
#include "degradation.h"
#include <cstdint>
#include <cstddef>
#include <cmath>

namespace lgcr {
// The centered code and peak are exactly representable in binary32.
// Correct the rounded quotient with its FMA residual. For all supported
// code values (exhaustively tested in test_v4), this rounds to the same
// float as multiplying by the binary64 reciprocal before subtracting 1/2.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float normalizeCode(float x, float peak, float reciprocal) {
    const float q = x * reciprocal;
    return fmaf(fmaf(-q, peak, x), reciprocal, q);
}

struct ReduceRow {
    int start, taps;
    float weight[18];
};
struct ExpandRow {
    int start, active, i;
    float weight[6], sum, fraction;
};
struct Surface {
    unsigned char *data;
    size_t pitch;
};
struct V4Job {
    BPLaunch bp;
    const ReduceRow *down;
    const ExpandRow *up;
    float strength, stretch, ms, q, threshold, bmSigma;
    double eps;
    bool sparse, directFloat, fringe, fringeBP;
    int bits;
    bool adaptive, frameGate, softGate;
    const estimator::BlurFilter *bank;
    void *statistics;
    float *modelOut;
    // With two streams, modelEvent marks the completed host copy of the
    // estimate. The main stream records consumed after its last bank read.
    void *modelEvent;
    void *frontStream;
    void *consumed;
    float *inputs;
    float *luma;
    unsigned inputBank;
    void *readSemaphore;
    uint64_t readValue;
    Surface src[3], dst[3];
};
// Count storage in low-resolution float planes. Round 41 planes up to 42
// to align the FP64 estimator even when the pixel count is odd. Overlapping
// frames need six more planes for the second input bank unless the output
// can hold normalized Y directly.
constexpr int v4Planes = 42;
constexpr int frontPlanes = 6;
constexpr size_t statsBytes = 2u << 20;
bool launchV4(void *stream, V4Job job, float *data);
} // namespace lgcr
