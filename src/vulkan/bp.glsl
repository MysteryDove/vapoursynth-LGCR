#include "common.glsl"

vec2 readChroma(int i) {
    int n = pc.w*pc.h;
    return vec2(pc.d.v[i], pc.d.v[4*n+i]);
}

vec2 readObserved(int i) {
    int n = pc.w*pc.h;
    return vec2(pc.d.v[8*n+i], pc.d.v[9*n+i]);
}

// The filter table is ordered Area, Lanczos, Triangle. Both projections
// must use the same mixture, including at truncated apertures.
vec3 bpMixture() {
    float l = pc.stats.v[0], t = pc.stats.v[1];
    return vec3(1.0 - l - t, l, t);
}
