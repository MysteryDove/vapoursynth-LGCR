#include "lgcr.h"
#if LGCR_ENABLE_CUDA
#include "cuda_v4.h"
#include "gpu_copy.h"
#include "gpu_plan.h"
#include "cuda_classic.h"
#include "cuda_storage.h"
#include <cuda_runtime_api.h>
#include <condition_variable>
#include <limits>
#include <cstdlib>
#ifdef LGCR_GPU_IO
#include "cuda_interop.h"
#include "cuda_imports.h"
#endif

namespace lgcr {
namespace {
struct Slot {
    int device = -1;
    float *estimate = nullptr;
    unsigned char *download = nullptr;
    bool triedPinning = false;
    cudaStream_t stream = nullptr;
#ifdef LGCR_GPU_IO
    Reservation reservation;
#endif
    CudaStorage samples, plan;
    V4Job cached{};
#ifdef LGCR_GPU_IO
    Imports imports;
    FrameTimeline timeline;
#endif
    ~Slot() {
        if (stream) {
#ifdef LGCR_GPU_IO
            if (reservation.token) cudaStreamSynchronize(stream);
#endif
            cudaStreamDestroy(stream);
            if (estimate) cudaFreeHost(estimate);
            if (download) cudaFreeHost(download);
        }
    }
    // Each filter has fixed geometry. Pin at most one 4K float UV pair
    // per slot, and keep the pageable path if the driver declines.
    unsigned char *downloadBuffer(size_t bytes) {
        constexpr size_t maxPinnedBytes = 64u << 20;
        if (!triedPinning && bytes <= maxPinnedBytes) {
            triedPinning = true;
            if (cudaMallocHost(reinterpret_cast<void **>(&download), bytes) != cudaSuccess) {
                download = nullptr;
                cudaGetLastError();
            }
        }
        return download;
    }

    bool prepare(const LGCRData &d, int w, int h) {
        int current;
        if (cudaGetDevice(&current) != cudaSuccess) return false;
        if (!stream) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
            device = current;
        } else if (current != device) {
            // An existing plan, timeline and stream all belong to this device.
            // Reject cross-device reuse before any data transfer is enqueued.
            return false;
        }
        auto &b = cached.bp;
        if (b.width == w && b.height == h && b.sx == d.shiftX && b.sy == d.shiftY) return true;
#ifdef LGCR_GPU_IO
        // An earlier frame on this stream can still be reading the old plan.
        if (d.resident && b.width && cudaStreamSynchronize(stream) != cudaSuccess) return false;
#endif
        b.width = 0;
        GpuSamplingPlan sampling;
        if (!sampling.prepare(d, w, h)) return false;
        const auto &down = sampling.down;
        const auto &up = sampling.up;
        const auto &bank = sampling.bank;
        const size_t a = down.size() * sizeof(ReduceRow), c = up.size() * sizeof(ExpandRow);
        const size_t count = sampling.count;
        const auto &tables = sampling.tables;
        std::vector<float> weights;
        weights.reserve(count);
        const size_t planBytes = a + c + count * sizeof(float) + sizeof(bank);
#ifdef LGCR_GPU_IO
        if (d.resident && planBytes > plan.bytes)
            reservation.resize(reservation.declared + planBytes - plan.bytes);
#endif
        if (!plan.reserve(planBytes)) return false;
        auto add = [&](const WeightTable &t) {
            BPAxis result{reinterpret_cast<float *>(plan.p + a + c) + weights.size(), t.start[0], t.sup};
            weights.insert(weights.end(), t.w.begin(), t.w.end());
            return result;
        };
        for (int k = 0; k < 3; ++k) {
            auto *t = tables.data() + 4 * k;
            b.filters[k] = {add(t[0]), add(t[1]), add(t[2]), add(t[3]), 0};
        }
        auto *bankPtr = plan.p + a + c + count * sizeof(float);
        cached.bank = reinterpret_cast<const estimator::BlurFilter *>(bankPtr);
        const bool uploaded =
            cudaMemcpyAsync(bankPtr, bank, sizeof(bank), cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(plan.p, down.data(), a, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(plan.p + a, up.data(), c, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
            cudaMemcpyAsync(plan.p + a + c, weights.data(), weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice, stream) == cudaSuccess;
        if (cudaStreamSynchronize(stream) != cudaSuccess || !uploaded) return false;
        cached.down = reinterpret_cast<ReduceRow *>(plan.p);
        cached.up = reinterpret_cast<ExpandRow *>(plan.p + a);
        b.width = w;
        b.height = h;
        b.sx = d.shiftX;
        b.sy = d.shiftY;
        return true;
    }
};
}
struct CudaV4 {
    ClassicIO classic;
    // Host frames overlap transfers on three slots. Resident slots each
    // own a complete workspace, so grow that pool only on demand.
    Slot slots[3];

    // In the default host pipeline, each slot owns its I/O buffers. Under
    // the lock, each stream waits for the previous use of shared scratch
    // and records its own completion before downloading the output.
    CudaStorage work;
    std::mutex submit;
    cudaEvent_t done = nullptr;
    int workDevice = -1;
    ~CudaV4() {
        if (done) cudaEventDestroy(done);
    }
    bool compute(cudaStream_t stream, int device, V4Job &job, size_t bytes) {
        std::lock_guard lock(submit);
        if (!done) {
            if (cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) return false;
            workDevice = device;
        }
        if (workDevice != device) return false;
        if (bytes > work.bytes && (cudaEventSynchronize(done) != cudaSuccess || !work.reserve(bytes)))
            return false;
        if (job.adaptive) job.statistics = work.p + bytes - statsBytes;
        if (cudaStreamWaitEvent(stream, done) != cudaSuccess) return false;
        if (launchV4(stream, job, reinterpret_cast<float *>(work.p)) &&
            cudaEventRecord(done, stream) == cudaSuccess)
            return true;
        // A partial submission has no completion event. Drain the stream
        // before releasing the lock so the next slot can safely reuse work.
        cudaStreamSynchronize(stream);
        return false;
    }
    std::mutex mutex;
    std::condition_variable available;
    const unsigned configured = [] {
        const char *n = std::getenv("LGCR_CUDA_SLOTS");
        if (!n || n[0] < '1' || n[0] > '3' || n[1]) return 0u;
        return (1u << (n[0] - '0')) - 1;
    }();
    unsigned freeSlots;
    explicit CudaV4(bool resident) : freeSlots(configured ? configured : (resident ? 1u : 7u)) {}

    struct Lease {
        CudaV4 &pool;
        unsigned index;
        explicit Lease(CudaV4 &p) : pool(p) { acquire(); }
        Lease(const Lease &) = delete;
        ~Lease() { release(); }
        void acquire() {
            std::unique_lock lock(pool.mutex);
            pool.available.wait(lock, [&] { return pool.freeSlots != 0; });
            index = 0;
            while (!(pool.freeSlots & (1u << index)))
                ++index;
            pool.freeSlots &= ~(1u << index);
        }
        void release() {
            if (index == 3) return;
            {
                std::lock_guard lock(pool.mutex);
                pool.freeSlots |= 1u << index;
                index = 3;
            }
            pool.available.notify_one();
        }
#ifdef LGCR_GPU_IO
        // A second 4K workspace costs about 384 MiB. Check only at its
        // first use, after the primary workspace is already accounted for.
        static bool fits(const VSAPI *api, VSCore *core, size_t scratch) {
            if (scratch > (size_t{512} << 20)) return false;
            // Respect the host's cache limit even on a mostly empty device.
            VSVulkanCoreInfo info{};
            char error[256]{};
            const auto *vk = api->getVulkanAPI();
            if (!vk || vk->getVulkanCoreInfo(core, &info, error, sizeof(error))) return false;
            if (info.limit - info.allocated < 2 * int64_t(scratch)) return false;
            size_t freeBytes, totalBytes;
            if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess) {
                // Do not carry a failed optional probe into the next launch.
                cudaGetLastError();
                return false;
            }
            return scratch <= freeBytes / 8;
        }
        Slot *prepareResident(const LGCRData &d, const VSAPI *api, VSCore *core, size_t scratch,
                              bool adaptive) {
            for (;;) {
                Slot &slot = pool.slots[index];
                const bool first = !slot.samples.p && !pool.configured;
                const bool optional = first && index == 1;
                if (!optional || fits(api, core, scratch)) {
                    const size_t total = std::max(scratch, slot.samples.bytes) + slot.plan.bytes;
                    const bool ready = slot.reservation.attach(api, core, total) &&
                                       slot.prepare(d, d.outW / 2, d.outH / 2) &&
                                       slot.samples.reserve(scratch);
                    slot.reservation.resize(slot.samples.bytes + slot.plan.bytes);
                    if (ready) {
                        if (first && index == 0 && adaptive && !d.trad && gpuAsyncEnabled() &&
                            slot.reservation.exportSemaphores) {
                            std::lock_guard lock(pool.mutex);
                            pool.freeSlots |= 2u;
                            pool.available.notify_one();
                        }
                        return &slot;
                    }
                    if (!optional) return nullptr;
                    const auto error = cudaGetLastError();
                    if (error != cudaSuccess && error != cudaErrorMemoryAllocation) return nullptr;
                }
                // Retire the optional slot by never returning its bit. No
                // frame was submitted, so this request can use the primary.
                acquire();
            }
        }
#endif
    };
};
const char *setupCudaV4(LGCRData &d) {
    const size_t n = size_t(d.outW / 2) * (d.outH / 2);
    if (n > INT32_MAX / (v4Planes + frontPlanes))
        return "LGCR: frame exceeds the CUDA workspace indexing limit";
    if (const char *error = checkCudaV4(d.outH, d.sparse)) return error;
    d.cudaV4 = std::make_shared<CudaV4>(d.resident);
    return nullptr;
}

bool reconstructCuda(const LGCRData &d, const VSFrame *src, VSFrame *dst, const VSAPI *api, VSCore *core,
                     BPEstimate &model, bool &async, unsigned char *packed444) {
    async = false;
    const int w = d.outW / 2, h = d.outH / 2;
    const size_t n = size_t(w) * h;
    const auto &fmt = d.viOut.format;
    const size_t unit = fmt.bytesPerSample;
    // TRecon registers its uploads on cache misses and its output at fusion.
    const unsigned pinned = d.resident || packed444 ? 0 : d.cudaV4->classic.prepare(core, api, src, dst);
    const bool pipeline = !d.resident && !d.cudaV4->configured;
    CudaV4::Lease lease(*d.cudaV4);
    auto *slot = &d.cudaV4->slots[lease.index];
    const bool adaptive = d.bp > 0 && d.bpKernel == BPKernel::Adaptive;
    const size_t planes = v4Planes + (d.resident && adaptive ? frontPlanes : 0);
    const size_t scratch = planes * n * sizeof(float) + (adaptive ? (d.resident ? 2 : 1) * statsBytes : 0);
    const size_t stagingBytes = packed444 ? 0 : 8 * n * unit;
#ifdef LGCR_GPU_IO
    if (d.resident) {
        slot = lease.prepareResident(d, api, core, scratch, adaptive);
        if (!slot) return false;
    } else
#endif
    if (!slot->prepare(d, w, h) || !slot->samples.reserve(pipeline ? stagingBytes : scratch))
        return false;
    V4Job j = slot->cached;
    auto &b = j.bp;
    b.margin = float(d.arMargin);
    b.step = float(d.bp) * model.gain;
    b.lanczos = model.lanczos;
    b.attenuate = d.adaptiveBP;
    b.activity = true;
    b.local = d.bpKernel == BPKernel::Adaptive && d.bpLocal;
    b.bleed = d.bpKernel == BPKernel::Adaptive && d.bpBleed;
    float mix[] = {1 - model.lanczos - model.triangle, model.lanczos, model.triangle};
    for (int i = 0; i < 3; ++i)
        if (mix[i] > 0) {
            b.filters[b.count] = slot->cached.bp.filters[i];
            b.filters[b.count++].weight = mix[i];
        }
    j.bits = fmt.bitsPerSample;
    j.ms = d.ms;
    j.strength = d.strength;
    j.q = d.qgate;
    j.stretch = d.stretch;
    j.eps = d.reg * d.reg;
    // A positive sigma can square to zero in FP32. Keep the chroma
    // variance regularizer nonzero even on a constant plane.
    j.threshold = std::max(float(d.sigma * d.sigma), std::numeric_limits<float>::min());
    j.bmSigma = d.bm ? float(d.sigma) : 0.f;
    j.fringe = d.fringe;
    j.fringeBP = d.fringeBP;
    j.sparse = d.sparse;
    float estimate[3]{};
    if (adaptive) {
        j.adaptive = true;
        j.frameGate = d.bpFrame;
        j.softGate = d.bpSoft;
        if (!pipeline) j.statistics = slot->samples.p + planes * n * sizeof(float);
        constexpr unsigned outputs = (1u << 3) | (1u << 4);
        // Keep the model copy nonblocking while holding the submission lock.
        const bool pinnedOutput = pipeline || (pinned & outputs) == outputs;
        if (pinnedOutput && !slot->estimate &&
            cudaMallocHost(reinterpret_cast<void **>(&slot->estimate), sizeof(estimate)) != cudaSuccess)
            cudaGetLastError();
        j.modelOut = pinnedOutput && slot->estimate ? slot->estimate : estimate;
        b.count = 3;
        for (int k = 0; k < 3; ++k)
            b.filters[k] = slot->cached.bp.filters[k];
    }
    auto stream = slot->stream;
    // An explicitly configured host slot can transfer normalized floats
    // directly. For integer samples, the guides share storage with the
    // staging buffer between unpack and the final output writes.
    j.directFloat = !packed444 && !pipeline && !d.resident && unit == sizeof(float);
    auto *data = slot->samples.p;
    // Unpack finishes reading Y, U and V before the final output kernels
    // reuse the same staging buffer for full-resolution U and V.
    // TRecon keeps native Y in the first plane of its device cache. Once
    // unpack finishes, its two small inputs can be replaced by 4:4:4 U/V.
    auto *staging = packed444 ? packed444 : (pipeline ? data : data + 17 * n * sizeof(float));
    // Classic registers reusable VS pages directly. Leave it on that path
    // even during the first use, when registration is still deferred.
    auto *download = pipeline && !packed444 && !d.cudaV4->classic.available(core, api)
                         ? slot->downloadBuffer(stagingBytes) : nullptr;
#ifdef LGCR_GPU_IO
    std::unique_lock<std::mutex> readback;
#endif
    auto enqueue = [&]() {
#ifdef LGCR_GPU_IO
        if (d.resident) {
            const auto *vk = api->getVulkanAPI();
            auto &cache = slot->imports;
            cache.begin(stream, d.trad > 0);
            for (int k = 0; k < 3; ++k) {
                j.src[k].pitch = api->getStride(src, k);
                if (!cache.map(slot->reservation, src, k, j.src[k], j.src[k].pitch * (k ? h : 2 * h)))
                    return false;
                if (k == 0) continue; // The shared output Y stays with the core.
                j.dst[k].pitch = api->getStride(dst, k);
                if (!cache.map(slot->reservation, dst, k, j.dst[k], j.dst[k].pitch * 2 * h)) return false;
            }
            if (!slot->timeline.begin(vk, core, slot->reservation.exportSemaphores, stream, src, j,
                                      readback))
                return false;
        } else
#endif
        {
            for (int k = 0; k < 3; ++k) {
                const size_t pitch = unit * (k ? w : 2 * w);
                auto *raw = j.directFloat ? data + (k ? 7 + k : 13) * n * sizeof(float)
                                          : staging + (k ? 3 + k : 0) * n * unit;
                j.src[k] = {raw, pitch};
                const auto *input = api->getReadPtr(src, k);
                const size_t stride = api->getStride(src, k);
                const int rows = k ? h : 2 * h;
                // A linear upload avoids the per-row DMA cost on pinned
                // Classic frames. Never pack row padding into the image.
                const auto status = stride == pitch
                    ? cudaMemcpyAsync(raw, input, pitch * rows, cudaMemcpyHostToDevice, stream)
                    : cudaMemcpy2DAsync(raw, pitch, input, stride, pitch, rows, cudaMemcpyHostToDevice, stream);
                if (status != cudaSuccess) return false;
            }
            auto *output = packed444 ? packed444 + 4 * n * unit : (j.directFloat ? data : staging);
            j.dst[1] = {output, unit * 2 * w};
            j.dst[2] = {output + 4 * n * unit, unit * 2 * w};
        }
        if (pipeline) {
            if (!d.cudaV4->compute(stream, slot->device, j, scratch)) return false;
        } else if (!launchV4(stream, j, reinterpret_cast<float *>(slot->samples.p))) {
            return false;
        }
        // The host pipeline packs U and V contiguously. Stage only this
        // larger transfer to avoid an extra CPU copy of all input planes.
        if (download)
            return cudaMemcpyAsync(download, j.dst[1].data, stagingBytes, cudaMemcpyDeviceToHost, stream) ==
                   cudaSuccess;
        if (!d.resident && !packed444)
            for (int k = 1; k <= 2; ++k)
                if (cudaMemcpy2DAsync(api->getWritePtr(dst, k), api->getStride(dst, k), j.dst[k].data,
                                      j.dst[k].pitch, j.dst[k].pitch, 2 * h, cudaMemcpyDeviceToHost,
                                      stream) != cudaSuccess)
                    return false;
        return true;
    };
    bool ok = enqueue();
#ifdef LGCR_GPU_IO
    if (ok && (j.readSemaphore || j.modelEvent)) {
        async = slot->timeline.publish(stream, src, dst, j, lease);
        ok = async;
    }
#endif
    // Drain partial submissions too, before the caller releases either frame.
    if (!async) {
        if (j.frontStream) cudaStreamSynchronize(static_cast<cudaStream_t>(j.frontStream));
        if (cudaStreamSynchronize(stream) != cudaSuccess || !ok) return false;
    }
    if (download) {
        const size_t pitch = unit * 2 * w;
        for (int k = 1; k <= 2; ++k)
            copyRows(api->getWritePtr(dst, k), api->getStride(dst, k), download + (k - 1) * 4 * n * unit,
                     pitch, pitch, 2 * h);
    }
    if (adaptive) model = {j.modelOut[0], j.modelOut[1], j.modelOut[2]};
    return true;
}
} // namespace lgcr
#endif
