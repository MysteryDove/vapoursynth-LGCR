#include "temporal.h"

#if LGCR_ENABLE_CUDA
#include "cuda_classic.h"
#include "cuda_storage.h"
#include "cuda_temporal.h"
#ifdef LGCR_GPU_IO
#include "cuda_imports.h"
#include "cuda_interop.h"
#endif

#include <condition_variable>
#include <mutex>

namespace lgcr {
namespace {

struct TemporalSlot {
    cudaStream_t stream = nullptr;
    CudaStorage scratch;
    ~TemporalSlot() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
    static size_t requiredBytes(const TemporalJob &job, int refs) {
        const size_t blocks = size_t(1 + (job.width - 1) / temporalBlock) *
                              (1 + (job.height - 1) / temporalBlock);
        return refs * (blocks * sizeof(TemporalVector) + sizeof(unsigned));
    }
    bool prepare(TemporalJob &job, int refs, size_t outputBytes) {
        if (!stream && cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        const size_t bytes = outputBytes + requiredBytes(job, refs);
        // The output planes have an even number of samples on both axes.
        if (!scratch.reserve(bytes)) return false;
        job.vectors = reinterpret_cast<TemporalVector *>(scratch.p + outputBytes);
        job.matched = reinterpret_cast<unsigned *>(scratch.p + bytes - refs * sizeof(unsigned));
        return true;
    }
};

// Only host input needs this cache. Every reader holds a lease until its
// download completes. A per-entry lock lets overlapping windows build
// distinct spatial frames concurrently without duplicating a shared tap.
struct SpatialFrame {
    int n = -1, users = 0;
    uint64_t age = 0;
    std::mutex mutex;
    bool ready = false;
    CudaStorage image;
    BPEstimate model;
};

BPEstimate initialModel(const LGCRData &d, const VSFrame *frame, const VSAPI *api) {
    if (!d.bp || d.bpKernel == BPKernel::Adaptive) return {};
    Plane y, u, v;
    if (d.needsHostEstimate()) {
        const auto *fmt = &d.viIn->format;
        readInputPlane(y, frame, 0, d.outW, d.outH, fmt, api);
        readInputPlane(u, frame, 1, d.outW / 2, d.outH / 2, fmt, api);
        readInputPlane(v, frame, 2, d.outW / 2, d.outH / 2, fmt, api);
    }
    return estimateDegradation(d, y, u, v);
}

} // namespace

struct CudaTemporal {
    LGCRData options;
    ClassicIO classic;
    int device;
    std::mutex mutex;
    std::condition_variable available;
    std::vector<SpatialFrame> cache;
    uint64_t age = 0;
    unsigned freeSlots = 7;
#ifdef LGCR_GPU_IO
    Reservation reservation;
    Imports imports;
    FrameTimeline timeline;
#endif
    // Destruction drains the streams before releasing imports and scratch.
    TemporalSlot slots[3];

    CudaTemporal(const LGCRData &d, int device)
        : options(d), device(device),
          cache(d.resident ? 0 : std::min(2 * d.trad + 5, d.viOut.numFrames)) {}

    struct Lease {
        CudaTemporal &state;
        int slot = 0;
        SpatialFrame *entries[maxTemporalRefs + 1]{};
        const int count;

        Lease(CudaTemporal &s, int n, const TemporalWindow &window)
            : state(s), count(1 + int(window.frames.size())) {
            auto key = [&](int i) { return i ? n + window.frames[i - 1].offset : n; };
            std::unique_lock lock(s.mutex);
            // Reserve the entire window atomically. A seek cannot deadlock
            // two callers that each need a tap still held by the other.
            s.available.wait(lock, [&] {
                if (!s.freeSlots) return false;
                int extra = 0;
                for (const auto &entry : s.cache) {
                    if (!entry.users) continue;
                    int i = 0;
                    while (i < count && key(i) != entry.n) ++i;
                    extra += i == count;
                }
                return extra + count <= int(s.cache.size());
            });
            while (!(s.freeSlots & (1u << slot))) ++slot;
            s.freeSlots &= ~(1u << slot);
            // Pin hits first so a miss cannot evict a later tap in this job.
            for (int i = 0; i < count; ++i) {
                for (auto &e : s.cache) {
                    if (e.n != key(i)) continue;
                    entries[i] = &e;
                    ++e.users;
                    break;
                }
            }
            for (int i = 0; i < count; ++i) {
                auto *&e = entries[i];
                if (!e) {
                    for (auto &candidate : s.cache)
                        if (!candidate.users && (!e || candidate.age < e->age)) e = &candidate;
                    e->users = 1;
                    e->n = key(i);
                    e->ready = false;
                }
                e->age = ++s.age;
            }
        }
        Lease(const Lease &) = delete;
        ~Lease() {
            {
                std::lock_guard lock(state.mutex);
                for (int i = 0; i < count; ++i) --entries[i]->users;
                state.freeSlots |= 1u << slot;
            }
            state.available.notify_all();
        }
    };

    bool host(TemporalJob &job, int n, const VSFrame *const *frames, const TemporalWindow &window,
              VSFrame *dst, VSCore *core, const VSAPI *api, int &misses) {
        Lease lease(*this, n, window);
        auto &slot = slots[lease.slot];
        const size_t pitch = size_t(job.width) * options.viOut.format.bytesPerSample;
        const size_t bytes = pitch * job.height;
        if (!slot.prepare(job, 2 * options.trad, 2 * bytes)) return false;
        unsigned pinned = 7u;
        for (int i = 0; i < lease.count; ++i) {
            auto &entry = *lease.entries[i];
            std::lock_guard lock(entry.mutex);
            if (!entry.ready) {
                if (!entry.image.reserve(3 * bytes)) return false;
                LGCRData d = options;
                applyFrameChromaSiting(d, &d.viIn->format, frames[i], api);
                entry.model = initialModel(d, frames[i], api);
                pinned &= classic.prepare(core, api, frames[i], nullptr);
                bool async;
                if (!reconstructCuda(d, frames[i], dst, api, core, entry.model, async, entry.image.p))
                    return false;
                entry.ready = true;
                ++misses;
            }
            auto &frame = i ? job.refs[i - 1] : job.center;
            for (int k = 0; k < 3; ++k)
                frame.plane[k] = {entry.image.p + k * bytes, pitch};
        }
        classic.prepare(core, api, nullptr, dst, pinned);
        writeCudaProps(dst, options, lease.entries[0]->model, false, api);
        // Only download the fused U/V. Y is already shared with the input.
        // At an isolated scene cut, download the unmodified center instead.
        for (int k : {1, 2})
            job.dst[k] = job.count ? Surface{slot.scratch.p + (k - 1) * bytes, pitch}
                                   : job.center.plane[k];
        auto stream = slot.stream;
        bool ok = !job.count || (launchTemporalSearch(stream, job) && launchTemporalFusion(stream, job));
        for (int k = 1; ok && k <= 2; ++k)
            ok = cudaMemcpy2DAsync(api->getWritePtr(dst, k), api->getStride(dst, k), job.dst[k].data,
                                   pitch, pitch, job.height, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
        return cudaStreamSynchronize(stream) == cudaSuccess && ok;
    }

#ifdef LGCR_GPU_IO
    bool resident(TemporalJob &job, const VSFrame *const *frames, VSFrame *dst,
                  VSCore *core, const VSAPI *api) {
        // One stream is sufficient for resident frames. No lock is held
        // across a VS frame request, only the asynchronous submission.
        std::lock_guard lock(mutex);
        auto &slot = slots[0];
        const int refs = 2 * options.trad;
        if (!reservation.attach(api, core, slot.requiredBytes(job, refs))) return false;
        if (!slot.prepare(job, refs, 0)) {
            reservation.resize(slot.scratch.bytes);
            return false;
        }
        const auto *vk = reservation.vk;
        auto stream = slot.stream;
        imports.begin(stream, true);
        auto map = [&](const VSFrame *frame, Surface *planes, int first) {
            for (int k = first; k < 3; ++k) {
                planes[k].pitch = api->getStride(frame, k);
                if (!imports.map(vk, frame, k, planes[k], planes[k].pitch * job.height)) return false;
            }
            return true;
        };
        for (int i = 0; i <= job.count; ++i)
            if (!map(frames[i], i ? job.refs[i - 1].plane : job.center.plane, 0)) return false;
        if (!map(dst, job.dst, 1)) return false;

        bool async = false;
        bool ok = timeline.beginTemporal(vk, core, reservation.exportSemaphores, stream, frames,
                                         job.count + 1, async) &&
                  launchTemporalSearch(stream, job) && launchTemporalFusion(stream, job);
        if (ok && async) ok = timeline.publishTemporal(stream, frames, job.count + 1, dst);
        // A partial launch may already be using a plane. Keep the whole
        // window live until publication or a synchronous drain.
        if ((!ok || !async) && cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (!ok) return false;
        api->mapSetInt(api->getFramePropertiesRW(dst), "_LGCR_gpu_async", async, maReplace);
        return true;
    }
#endif
};

std::shared_ptr<CudaTemporal> makeCudaTemporal(const LGCRData &d) {
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    return std::make_shared<CudaTemporal>(d, device);
}

bool temporalCuda(CudaTemporal &state, int n, const VSFrame *center, const TemporalWindow &window,
                  VSFrame *dst, VSCore *core, const VSAPI *api, bool profile) {
    using Clock = std::chrono::steady_clock;
    const auto start = profile ? Clock::now() : Clock::time_point{};
    int device;
    if (cudaGetDevice(&device) != cudaSuccess || device != state.device) return false;
    const auto &d = state.options;
    TemporalJob job{};
    job.width = d.outW;
    job.height = d.outH;
    job.bits = d.viOut.format.bitsPerSample;
    job.search = d.tsearch;
    job.tolerance = float(d.tsad);
    job.count = int(window.frames.size());
    const VSFrame *frames[maxTemporalRefs + 1] = {center};
    for (int i = 0; i < job.count; ++i) {
        frames[i + 1] = window.frames[i].frame;
        job.refs[i].distance = std::abs(window.frames[i].offset);
    }
    // A scene cut can shorten one side or both sides of the requested window.
    if (job.count) job.radius = job.refs[job.count - 1].distance;
    int misses = 0;
#ifdef LGCR_GPU_IO
    if (d.resident) {
        if (!state.resident(job, frames, dst, core, api)) return false;
    } else
#endif
    if (!state.host(job, n, frames, window, dst, core, api, misses)) return false;
    auto *props = api->getFramePropertiesRW(dst);
    api->mapSetInt(props, "_LGCR_temporal_cuda", job.count != 0, maReplace);
    if (profile) {
        int err;
        const double spatial = d.resident ? api->mapGetFloat(props, "_LGCR_total_us", 0, &err) : 0.;
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        api->mapSetFloat(props, "_LGCR_total_us", spatial + us, maReplace);
        api->mapSetInt(props, "_LGCR_temporal_refs", job.count, maReplace);
        if (!d.resident) api->mapSetInt(props, "_LGCR_spatial_misses", misses, maReplace);
    }
    return true;
}

} // namespace lgcr
#endif
