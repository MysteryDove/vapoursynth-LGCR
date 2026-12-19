#pragma once

namespace lgcr {
struct BPAxis {
    const float *weights;
    int start, taps;
};
struct BPOperator {
    BPAxis x, y, tx, ty;
    float weight;
};
struct BPLaunch {
    int width, height; // chroma input
    float step, margin, sx, sy, lanczos;
    bool attenuate, local, bleed, activity;
    BPOperator filters[3];
    int count;
};
} // namespace lgcr
