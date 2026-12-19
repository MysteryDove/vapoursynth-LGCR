// Included inside lgcr's device namespace. One warp owns a reference patch,
// its ordered matches and both chroma planes. All coordinates are full size.
namespace bm {
constexpr unsigned mask = 0xffffffffu;
constexpr float scale = 0.7071067811865475f;
constexpr int warps = 4;

// A pixel can receive four matches from each of at most 4x4 anchors
// (three regular starts plus a clamped tail per axis). Both DC terms
// survive, so each weight is at most 1/3. Signed Q26 weights and Q28
// weighted corrections therefore fit in 32 bits for |correction| <= 1/4.
// Integer atomics make the result independent of the warp schedule.
constexpr float weightScale = 0x1p26f;
constexpr float deltaScale = 0x1p28f;

struct Accumulator {
    int *u, *v, *weight;

    __device__ __host__ Accumulator(float *data, int n) {
        int *storage = reinterpret_cast<int *>(data);
        u = storage + 17 * n;
        v = storage + 21 * n;
        weight = storage + 36 * n;
    }

    __device__ void apply(float *data, int i, int pixels) const {
        if (weight[i] == 0) return;
        const float gain = (.65f * weightScale / deltaScale) / float(weight[i]);
        data[i] += gain * float(u[i]);
        data[pixels + i] += gain * float(v[i]);
    }
};

// One lane per candidate in the CPU matcher's 5x5 scan. Clamped duplicates
// keep only their first occurrence. Ties must be resolved before sorting.
__device__ float distance(const float *luma, const float *chroma, int w, int pixels,
                          int a, int b) {
    float cost = 0;
#pragma unroll
    for (int y = 0; y < 8; y += 2) {
#pragma unroll
        for (int x = 0; x < 8; x += 2) {
            int p = a + y * w + x, q = b + y * w + x;
            float l = luma[p] - luma[q];
            float u = chroma[p] - chroma[q];
            float v = chroma[p + pixels] - chroma[q + pixels];
            cost += fmaf(l, l, .25f * fmaf(u, u, __fmul_rn(v, v)));
        }
    }
    return cost * (1.f / 16);
}

__device__ float warpMin(float cost) {
#if __CUDA_ARCH__ >= 800
    // Nonnegative costs have the same ordering as their unsigned bits.
    return __uint_as_float(__reduce_min_sync(mask, __float_as_uint(cost)));
#else
#pragma unroll
    for (int i = 16; i; i /= 2)
        cost = fminf(cost, __shfl_xor_sync(mask, cost, i));
    return cost;
#endif
}

// Exchange samples along x (lane bits 0..2) or across patches (bits 3..4).
// Keep the same level-by-level rounding and detail slots as the CPU Haar.
__device__ __forceinline__ float exchange(float value, int gap) {
    const float other = __shfl_xor_sync(mask, value, gap);
    const int index = gap < 8 ? threadIdx.x % 8 : threadIdx.x / 8;
    const int step = gap < 8 ? gap : gap / 8;
    if (index % step) return value;
    return __fmul_rn((threadIdx.x & gap) ? other - value : value + other, scale);
}

template <bool Inverse>
__device__ __forceinline__ void columns(float (&v)[8]) {
#pragma unroll
    for (int level = 0; level < 3; ++level) {
        const int gap = Inverse ? 4 >> level : 1 << level;
#pragma unroll
        for (int i = 0; i < 8; i += 2 * gap) {
            float a = v[i], b = v[i + gap];
            v[i] = __fmul_rn(a + b, scale);
            v[i + gap] = __fmul_rn(a - b, scale);
        }
    }
}

__device__ __forceinline__ int filter(const float *src, int w, int start, int count,
                                      float threshold, float (&out)[8]) {
    const int lane = threadIdx.x, k = lane / 8, x = lane % 8;
    float values[8];
#pragma unroll
    for (int y = 0; y < 8; ++y) {
        float v = src[start + y * w + x];
        values[y] = exchange(exchange(exchange(v, 1), 2), 4);
    }
    columns<false>(values);
    int retained = 0;
#pragma unroll
    for (int y = 0; y < 8; ++y) {
        float v = exchange(values[y], 8);
        if (count == 4) v = exchange(v, 16);
        if ((lane || y) && fabsf(v) < threshold)
            v = 0;
        else if (k < count)
            ++retained;
        if (count == 4) v = exchange(v, 16);
        values[y] = exchange(v, 8);
    }
    columns<true>(values);
#pragma unroll
    for (int y = 0; y < 8; ++y) {
        const float filtered = exchange(exchange(exchange(values[y], 4), 2), 1);
        const float a = src[start + y * w + x];
        const float b = __shfl_xor_sync(mask, a, 8);
        float lo = fminf(a, b), hi = fmaxf(a, b);
        if (count == 4) {
            lo = fminf(lo, __shfl_xor_sync(mask, lo, 16));
            hi = fmaxf(hi, __shfl_xor_sync(mask, hi, 16));
        }
        // The inverse Haar row L1 norms are below 2, 2 and 1.71.
        // Discarded coefficients are below .0324, so their contribution
        // is below .222. Guard the integer conversion for out-of-range input.
        out[y] = clip(clip(filtered, lo, hi) - a, -.25f, .25f);
    }
    return retained;
}

__global__ void gather(const float *luma, const float *chroma, int w, int h, float limit, float threshold,
                       Accumulator sum) {
    const int lane = threadIdx.x;
    const int col = blockIdx.x * warps + threadIdx.y;
    const int row = blockIdx.y;
    if (col * 8 >= w || row * 8 >= h) return;
    const int ax = min(col * 8, w - 8), ay = min(row * 8, h - 8);
    const int x = lane % 5, y = lane / 5;
    const int left = ax + 4 * x - 8, top = ay + 4 * y - 8;
    const int bx = bound(left, w - 7), by = bound(top, h - 7);
    const int p = by * w + bx;
    float cost = CUDART_INF_F;
    if (lane < 25 && (!x || bx != bound(left - 4, w - 7)) && (!y || by != bound(top - 4, h - 7))) {
        const float score = distance(luma, chroma, w, w * h, ay * w + ax, p);
        if (score <= limit) cost = score;
    }
    // Lanes 0..3 own the sorted starting offsets. Use a ballot to preserve
    // scan order for equal costs, including groups on a constant plane.
    const int eligible = __popc(__ballot_sync(mask, cost < CUDART_INF_F));
    if (eligible < 2) return;
    const int count = eligible >= 4 ? 4 : 2;
    int selected = p;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= count) break;
        const float best = warpMin(cost);
        const int winner = __ffs(__ballot_sync(mask, cost == best)) - 1;
        const int match = __shfl_sync(mask, p, winner);
        if (lane == i) selected = match;
        if (lane == winner) cost = CUDART_INF_F;
    }
    const int start = __shfl_sync(mask, selected, lane / 8);
    float du[8], dv[8];
    int kept = filter(chroma, w, start, count, threshold, du);
    kept += filter(chroma + w * h, w, start, count, threshold, dv);
#if __CUDA_ARCH__ >= 800
    kept = __reduce_add_sync(mask, kept);
#else
#pragma unroll
    for (int i = 16; i; i /= 2)
        kept += __shfl_xor_sync(mask, kept, i);
#endif
    const float weight = 1.f / (1 + kept);
    const float wx = weight * (.25f * min(lane % 8 + 1, 8 - lane % 8));
    if (lane / 8 >= count) return;
#pragma unroll
    for (int y = 0; y < 8; ++y) {
        const int j = start + w * y + lane % 8;
        const float amount = wx * (.25f * min(y + 1, 8 - y));
        atomicAdd(sum.u + j, __float2int_rn(deltaScale * amount * du[y]));
        atomicAdd(sum.v + j, __float2int_rn(deltaScale * amount * dv[y]));
        atomicAdd(sum.weight + j, __float2int_rn(weightScale * amount));
    }
}

bool run(cudaStream_t stream, float *data, V4Job job) {
    const int w = 2 * job.bp.width, h = 2 * job.bp.height, n = w * h / 4;
    // The guides, affine slopes and mutual gate are dead after detail
    // transfer. Retain the mask, clamp bounds (26..29) and fits (31..35).
    Accumulator sum(data, n);
    if (cudaMemsetAsync(sum.u, 0, 8 * n * sizeof(int), stream) != cudaSuccess ||
        cudaMemsetAsync(sum.weight, 0, 4 * n * sizeof(int), stream) != cudaSuccess)
        return false;
    const float limit = fmaxf(4e-5f, 4.f * job.bmSigma * job.bmSigma);
    const float threshold = 2.7f * fminf(.012f, fmaxf(.002f, .6f * job.bmSigma));
    const int cols = (w + 7) / 8, rows = (h + 7) / 8;
    const dim3 grid((cols + warps - 1) / warps, rows);
    gather<<<grid, dim3(32, warps), 0, stream>>>(job.luma, data, w, h, limit, threshold, sum);
    return cudaGetLastError() == cudaSuccess;
}
} // namespace bm
