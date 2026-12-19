#pragma once

#include "cuda_v4.h"
#include <cstdint>

namespace lgcr {

constexpr int maxTemporalRefs = 16;
constexpr int temporalBlock = 16;

struct TemporalFrame {
    Surface plane[3];
    int distance;  // Absolute frame offset, equal for a symmetric pair.
};

struct TemporalVector {
    int16_t dx, dy;
    float confidence;
};

// All input planes are reconstructed 4:4:4 in the source bit depth.
// References are sorted by distance, keeping opposite offsets adjacent.
struct TemporalJob {
    int width, height, bits, search, radius, count;
    float tolerance;
    TemporalFrame center, refs[maxTemporalRefs];
    Surface dst[3];
    TemporalVector *vectors;  // [reference][block y][block x]
    unsigned *matched;        // One count of reliable interior blocks per reference.
};

bool launchTemporalSearch(void *stream, const TemporalJob &job);
bool launchTemporalFusion(void *stream, const TemporalJob &job);

} // namespace lgcr
