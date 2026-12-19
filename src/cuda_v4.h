#pragma once
#include "cuda_bp.h"
#include "gpu_tables.h"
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
    // The front stream records modelEvent after unpack and again after
    // copying model properties. The main stream releases the bank via consumed.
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
// frames need six more planes for the second input bank.
constexpr int v4Planes = 42;
constexpr int frontPlanes = 6;
constexpr size_t statsBytes = 2u << 20;
const char *checkCudaV4(int height, bool sparse);
bool launchV4(void *stream, V4Job job, float *data);
} // namespace lgcr
