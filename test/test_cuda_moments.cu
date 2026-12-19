// Exercise the actual device helpers independently of the picture tests.
// A single changed slope near a rounding boundary can be hard to find in
// the final image after the confidence gate and output quantization.
#include "../src/cuda_moments.cuh"
#include <cstdio>

namespace lgcr::tests {

__device__ float sample(unsigned &state, unsigned exponent) {
    state = 1664525u * state + 1013904223u;
    return __uint_as_float((state & 0x807fffffu) | (exponent << 23));
}

__global__ void check(unsigned *failures) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned state = i ^ 0x31415926u;
    unsigned errors = 0;

    SplitSum sum{};
    double reference = 0;
    for (int j = 0; j < 25; ++j) {
        const float x = sample(state, 106 + (i + j) % 22);
        if (!sum.add(x)) errors |= 1;
        reference = __dadd_rn(reference, x);
    }
    const double recovered = int(sum.coarse) * 0x1p-21 + int(sum.fine) * 0x1p-44;
    if (reference != recovered || !sum.add(-0.f) || sum.add(0x1.fffffep-22f) || sum.add(-2.f))
        errors |= 1;

    // Compare the actual compensated 5x5 reduction with a binary64
    // reference. Scale by absolute products so cancellation is covered.
    ProductSum column{};
    double exact = 0., magnitude = 0.;
    for (int row = 0; row < 5; ++row) {
        const float a = sample(state, 106 + (i + row) % 22);
        const float b = sample(state, 106 + (i / 22 + 3 * row) % 22);
        column.add(a, b);
        exact += double(a) * b;
        magnitude += fabs(double(a) * b);
    }
    const int lane = threadIdx.x & 31;
    double total = 0., scale = 0.;
    for (int k = -2; k <= 2; ++k) {
        total += __shfl_sync(0xffffffffu, exact, lane + k);
        scale += __shfl_sync(0xffffffffu, magnitude, lane + k);
    }
    const double dot = column.acrossFive();
    if (lane >= 2 && lane < 30 && !(fabs(dot - total) <= 0x1p-40 * scale)) errors |= 2;

    // Include both signed zeros and all normal exponent pairs.
    float x = sample(state, 1 + i % 254);
    float y = sample(state, 1 + (i / 254) % 254);
    if (i == 0) x = -0.f;
    if (i == 1) y = 0.f;
    const double product = __dadd_rn(0., __dmul_rn(x, y));
    const double numerator = __dadd_rn(product, __dmul_rn(x, x));
    if (FitMoment{numerator} / 25 != __ddiv_rn(numerator, 25.)) errors |= 4;

    // Generate adjacent-float midpoints across the subnormal and normal
    // ranges. Rounding the two covariances can place slopes on either side.
    const unsigned bits = ((i % 254) << 23) | (state & 0x7fffffu);
    const double mid = (double(__uint_as_float(bits)) + __uint_as_float(bits + 1)) * .5;
    const double s = 1. + double(i) / 65537.;
    const double u = mid * s, v = -double(x);
    const double power = u * u + v * v;
    const double chroma = (i & 1) ? 1. : (power / s) * 1e9;
    double q;
    const float2 slopes = slopePair(u, v, s, power, chroma, fitReciprocal(chroma), q);
    if (__float_as_uint(slopes.x) != __float_as_uint(float(__ddiv_rn(u, s))) ||
        __float_as_uint(slopes.y) != __float_as_uint(float(__ddiv_rn(v, s))))
        errors |= 8;
    const double direct = fmin(1., __ddiv_rn(power, s * chroma));
    if ((q > 1e-9) != (direct > 1e-9)) errors |= 16;
    // Exercise the whole accepted denominator range, including discarded
    // low mantissa bits of the seed. Bound the final reciprocal residual.
    const double den = __hiloint2double(((723 + i % 600) << 20) | (state & 0xfffff), ~state);
    if (!(fabs(__fma_rn(-den, fitReciprocal(den), 1.)) <= 0x1p-51)) errors |= 32;
    if (errors) atomicOr(failures, errors);
}
} // namespace lgcr::tests

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    unsigned *device = nullptr;
    unsigned failures = 0;
    if (cudaMalloc(&device, sizeof(failures)) != cudaSuccess) return 1;
    cudaError_t status = cudaMemset(device, 0, sizeof(failures));
    if (status == cudaSuccess) {
        lgcr::tests::check<<<1024, 256>>>(device);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpy(&failures, device, sizeof(failures), cudaMemcpyDeviceToHost);
    cudaFree(device);
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA moment test failed with %s\n", cudaGetErrorString(status));
        return 1;
    }
    const char *names[] = {"split sum", "patch products", "patch mean", "rounded slope", "confidence cutoff",
                           "refined reciprocal"};
    for (int i = 0; i < 6; ++i)
        if (failures & (1u << i)) std::fprintf(stderr, "Mismatch in %s\n", names[i]);
    return failures != 0;
}
