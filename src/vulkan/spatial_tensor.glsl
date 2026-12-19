// The seed and detail passes use the same 3x3 structure tensor. Cache
// the Sobel halo for an entire 32x8 tile before rejecting inactive lanes.
shared vec2 tensorGrad[10 * 34];

vec3 tensorMoments() {
    ivec2 base = ivec2(gl_WorkGroupID.xy) * ivec2(32, 8) - 1;
    for (int i = int(gl_LocalInvocationIndex); i < 340; i += 256) {
        ivec2 p = base + ivec2(i % 34, i / 34);
        tensorGrad[i] = sobel(13 * planeSize(), p, highSize());
    }
    barrier();
    int pos = int(gl_LocalInvocationID.y) * 34 + int(gl_LocalInvocationID.x);
    precise vec3 moments = vec3(0);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            vec2 d = tensorGrad[pos + 34 * y + x];
            moments = fma(d.xyx, d.xyy, moments);
        }
    }
    return moments;
}
