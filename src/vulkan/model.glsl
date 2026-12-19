// The estimator scratch is shared across submissions on one queue.
// Only pc.stats (Lanczos, Triangle, gain) stays with each cached frame.
#include "common.glsl"

struct ModelCell {
    int x, y;
    float u[25], v[25], energy;
};

struct ModelCandidate {
    float values[25], energy;
};

// Independent workgroups produce partial sums. This avoids requiring
// floating-point atomics or a particular subgroup size.
layout(buffer_reference, std430, buffer_reference_align = 8) buffer ModelStats {
    uint samples, hits;
    ModelCell cells[400];
    ModelCandidate candidates[400][21];
    dvec4 costs[400];
    ivec4 counts[144];
    dvec2 roughness[144];
    dvec4 bands[512];
};
#define model ModelStats(pc.io.scratch)

vec2 observedUV(int p) {
    int n = pc.w * pc.h;
    return vec2(pc.d.v[8*n + p], pc.d.v[9*n + p]);
}
