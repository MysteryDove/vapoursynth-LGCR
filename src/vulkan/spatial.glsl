// Scratch offsets are in low-resolution planes, including full-resolution
// surfaces such as Y (13..16) and the two reconstructed channels (0..7).
#include "common.glsl"

int planeSize() { return pc.w * pc.h; }
ivec2 lowSize() { return ivec2(pc.w, pc.h); }
ivec2 highSize() { return lowSize() * 2; }
int wordPitch() { return (2 * pc.w + 31) / 32; }

// GLSL.std.450 Fma can be lowered to separate instructions. For
// this uniform input both 1 +/- x are exact, but their product rounds
// to one. A split multiply-add would lose the entire -x^2 residual.
bool nativeFma() {
    precise float x = float(256 + (pc.w & 255)) * 1.1920928955078125e-7;
    precise float tiny = x * x;
    precise float residual = fma(1.0 + x, 1.0 - x, -1.0);
    precise float up = 1.0 + tiny, down = 1.0 - tiny;
    return residual == -tiny && up == 1.0 && down == 1.0;
}

int pixelIndex(ivec2 p, int width) {
    return p.y * width + p.x;
}
float readClamped(int offset, ivec2 p, ivec2 size) {
    return pc.d.v[offset + pixelIndex(clamp(p, ivec2(0), size - 1), size.x)];
}

float middle(float a, float b, float c) {
    precise float m = a + b + c - min(a, min(b, c)) - max(a, max(b, c));
    return m;
}

bool selected(ivec2 p) {
    int i = 11 * planeSize() + p.y * wordPitch() + p.x / 32;
    return (U32(pc.d).v[i] & (1u << (p.x & 31))) != 0u;
}

// Workgroup-uniform test in full-resolution pixels. A radius-14 dilation
// makes each occupied vertical run at least 29 pixels long unless it meets
// an image boundary. Test both ends and leave at most 28 rows between
// probes. Whole neighboring words cover the horizontal halo (up to 32).
bool activeTile(int width, int height, int halo) {
    if ((pc.flags & SPARSE) == 0u || max(pc.w, pc.h) >= (1 << 23)) return true;
    int pitch = wordPitch();
    int x = int(gl_WorkGroupID.x) * (width / 32);
    int y = int(gl_WorkGroupID.y) * height - halo;
    int span = height + 2 * halo - 1;
    int steps = (span + 27) / 28;
    uint bits = 0u;
    int pad = int(halo > 0);
    for (int i = 0; i <= steps; ++i) {
        int row = clamp(y + i * span / steps, 0, 2 * pc.h - 1);
        int base = 11 * planeSize() + row * pitch;
        for (int j = -pad; j < width / 32 + pad; ++j)
            bits |= U32(pc.d).v[base + clamp(x + j, 0, pitch - 1)];
    }
    return bits != 0u;
}

// For stretch <= 4 the tangent reaches at most five pixels. Allow one
// more each for bilinear interpolation, smoothing and rounding. Wider
// tangents keep the full detail image and its input guides.
bool needsDetailTile() {
    return pc.stretch > 4 || activeTile(32, 32, 8);
}

bool needsCoefficient(ivec2 p) {
    if ((pc.flags & SPARSE) == 0u || max(pc.w, pc.h) >= (1 << 23)) return true;
    // The radius-14 dilation covers a corner of this footprint whenever
    // it touches any output pixel interpolating the coefficient.
    ivec2 lo = max(ivec2(0), 2 * p - 2);
    ivec2 hi = min(highSize() - 1, 2 * p + 3);
    return selected(lo) || selected(hi) || selected(ivec2(lo.x, hi.y)) || selected(ivec2(hi.x, lo.y));
}

vec2 sobel(int offset, ivec2 p, ivec2 size) {
    // At the border, replicate the derivative at the nearest center.
    p = clamp(p, ivec2(0), size - 1);
    float a = readClamped(offset, p + ivec2(-1, -1), size);
    float b = readClamped(offset, p + ivec2( 0, -1), size);
    float c = readClamped(offset, p + ivec2( 1, -1), size);
    float d = readClamped(offset, p + ivec2(-1,  0), size);
    float e = readClamped(offset, p + ivec2( 1,  0), size);
    float f = readClamped(offset, p + ivec2(-1,  1), size);
    float g = readClamped(offset, p + ivec2( 0,  1), size);
    float h = readClamped(offset, p + ivec2( 1,  1), size);
    precise vec2 result = vec2(c + 2 * e + h - a - 2 * d - f,
                               f + 2 * g + h - a - 2 * b - c) * 0.125;
    return result;
}

vec3 direction(float a, float b, float energy) {
    float r = sqrt(fma(a, a, b * b));
    float coherence = r / (energy + 1e-12);
    if (r <= 1e-20) return vec3(1, 0, coherence);
    vec2 axis = a >= 0 ? vec2(r + a, b) : vec2(b, r - a);
    return vec3(axis * inversesqrt(fma(axis.x, axis.x, axis.y * axis.y)), coherence);
}

float bilinear(float a, float b, float c, float d, vec2 f) {
    float v = fma(b - a, f.x, a);
    v = fma(c - a, f.y, v);
    return fma((a - b - c + d) * f.x, f.y, v);
}
