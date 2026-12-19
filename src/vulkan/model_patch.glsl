// One 5x5 patch per set of 32 local indices. Use shared memory so the
// same ordering works with either 32- or 64-lane subgroups.
shared float patchValue[2][25];
shared double moments[2][6];

float detrend(float raw, int planes, out float energy) {
    int lane = int(gl_LocalInvocationIndex) % 32;
    int plane = int(gl_LocalInvocationIndex) / 32;
    bool valid = plane < planes && lane < 25;
    if (valid) patchValue[plane][lane] = raw;
    barrier();

    // Remove the orthogonal basis 1, x, y, x²-2, y²-2, xy. Accumulating
    // moments in double precision preserves very weak transitions.
    if (valid && lane < 6) {
        double sum = 0.0lf;
        for (int i = 0; i < 25; ++i) {
            int x = i % 5 - 2, y = i / 5 - 2;
            int k = lane == 0 ? 1 : lane == 1 ? x : lane == 2 ? y :
                    lane == 3 ? x*x - 2 : lane == 4 ? y*y - 2 : x*y;
            sum += patchValue[plane][i] * k;
        }
        moments[plane][lane] = sum;
    }
    barrier();
    float value = 0.0;
    if (valid) {
        int x = lane % 5 - 2, y = lane / 5 - 2;
        double fit = moments[plane][0] / 25 +
                     (moments[plane][1]*x + moments[plane][2]*y) / 50 +
                     (moments[plane][3]*(x*x - 2) + moments[plane][4]*(y*y - 2)) / 70 +
                     moments[plane][5]*x*y / 100;
        value = raw - float(fit);
        patchValue[plane][lane] = value;
    }
    barrier();
    energy = 0.0;
    if (valid) {
        for (int i = 0; i < 25; ++i) {
            float p = patchValue[plane][i];
            energy = fma(p, p, energy);
        }
    }
    return value;
}
