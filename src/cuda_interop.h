#pragma once

#include "cuda_external.h"
#include "cuda_temporal.h"
#include "gpu_io.h"

#include <array>
#include <mutex>

namespace lgcr {

// One timeline per serial submission stream. The submission lease protects
// the timeline counter. Each estimate stays locked until its CPU reader exits.
class FrameTimeline {
    static constexpr int maxFrames = 1 + maxTemporalRefs;
    const VSVULKANAPI *vk = nullptr;
    VSGPUTimeline *timeline = nullptr;
    cudaExternalSemaphore_t signal = nullptr;
    uint64_t value = 0;
    float *estimate = nullptr;
    cudaEvent_t ready[2]{}, consumed[2]{};
    std::mutex reader[2];
    unsigned nextBank = 0;
    cudaStream_t front = nullptr;
    struct Input {
        VkSemaphore key = VK_NULL_HANDLE;
        cudaExternalSemaphore_t wait = nullptr;
    };
    // getExportableFrameFilter hands over on the core's own timelines. If
    // there are more than we can cache, use the host path without evicting
    // semaphores referenced by previous waits.
    std::array<Input, 3 * maxFrames> inputs{};

    cudaExternalSemaphore_t importSemaphore(VSCore *core, VkSemaphore key) {
        VSVulkanExportedSemaphore external{};
        char error[256]{};
        if (vk->exportGPUSemaphore(core, key, &external, error, sizeof(error))) return nullptr;
        CudaExport handle(external.handle);
        if (!handle.valid() || external.handleType != CudaExport::semaphoreType) return nullptr;
        cudaExternalSemaphoreHandleDesc desc{};
        handle.describe(desc);
        cudaExternalSemaphore_t semaphore = nullptr;
        if (cudaImportExternalSemaphore(&semaphore, &desc) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        handle.imported();
        return semaphore;
    }

    void initialize(const VSVULKANAPI *api, VSCore *core, bool adaptive, bool canExport) {
        vk = api;
        if (!canExport || !gpuAsyncEnabled()) return;
        char error[256]{};
        timeline = vk->createGPUTimeline(core, error, sizeof(error));
        if (!timeline) return;
        if (adaptive) {
            if (cudaMallocHost(reinterpret_cast<void **>(&estimate), 6 * sizeof(float)) != cudaSuccess ||
                cudaEventCreateWithFlags(&ready[0], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ready[1], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                return;
            }
        }
        if (adaptive && (cudaEventCreateWithFlags(&consumed[0], cudaEventDisableTiming) != cudaSuccess ||
                         cudaEventCreateWithFlags(&consumed[1], cudaEventDisableTiming) != cudaSuccess ||
                         cudaStreamCreateWithFlags(&front, cudaStreamNonBlocking) != cudaSuccess)) {
            cudaGetLastError();
            front = nullptr;
        }
        signal = importSemaphore(core, vk->getGPUTimelineSemaphore(timeline));
    }

    cudaExternalSemaphore_t lookup(VSCore *core, VkSemaphore key) {
        for (auto &entry : inputs) {
            if (entry.key == key) return entry.wait;
            if (!entry.key) {
                entry = {key, importSemaphore(core, key)};
                return entry.wait;
            }
        }
        return nullptr;
    }

    bool waitInputs(VSCore *core, cudaStream_t stream, const VSFrame *const *frames, int numFrames,
                    bool &async, V4Job *job) {
        async = false;
        if (numFrames < 1 || numFrames > maxFrames) return false;
        auto hostWait = [&] {
            char error[256]{};
            for (int i = 0; i < numFrames; ++i)
                if (vk->waitGPUFrame(frames[i], error, sizeof(error))) return false;
            return true;
        };
        if (!signal) return hostWait();

        // One wait on the highest value covers all planes and frames from
        // that timeline. Gather first so fallback can wait the entire window.
        cudaExternalSemaphore_t waits[3 * maxFrames];
        cudaExternalSemaphoreWaitParams params[3 * maxFrames];
        unsigned count = 0;
        for (int i = 0; i < numFrames; ++i) {
            for (int k = 0; k < 3; ++k) {
                VSVulkanPlaneInfo plane{};
                if (vk->getGPUPlane(frames[i], k, &plane)) return false;
                if (!plane.readySemaphore) continue;
                auto sem = lookup(core, plane.readySemaphore);
                if (!sem) return hostWait();
                unsigned index = 0;
                while (index < count && waits[index] != sem)
                    ++index;
                if (index == count) {
                    waits[count] = sem;
                    params[count++] = {};
                }
                auto &target = params[index].params.fence.value;
                if (plane.readyValue > target) target = plane.readyValue;
            }
        }
        if (job && front) {
            stream = front;
            job->frontStream = front;
            job->inputBank = nextBank;
            nextBank ^= 1;
            job->consumed = consumed[job->inputBank];
            // The previous main stream must finish reading this slot's
            // staging planes. An event without a first record is complete.
            if (cudaStreamWaitEvent(stream, consumed[job->inputBank]) != cudaSuccess) return false;
        }
        if (count && cudaWaitExternalSemaphoresAsync(waits, params, count, stream) != cudaSuccess)
            return false;
        async = true;
        return true;
    }

    bool enqueueSignal(cudaStream_t stream) {
        cudaExternalSemaphoreSignalParams params{};
        params.params.fence.value = ++value;
        return cudaSignalExternalSemaphoresAsync(&signal, &params, 1, stream) == cudaSuccess;
    }

    void publishPlanes(const VSFrame *frame, uint64_t completion, int first = 0) {
        for (int k = first; k < 3; ++k)
            vk->setGPUPlaneProducer(frame, k, timeline, completion);
    }

  public:
    FrameTimeline() = default;
    FrameTimeline(const FrameTimeline &) = delete;
    FrameTimeline &operator=(const FrameTimeline &) = delete;
    ~FrameTimeline() {
        // The owner drains the stream before releasing any imported objects.
        for (auto &entry : inputs)
            if (entry.wait) cudaDestroyExternalSemaphore(entry.wait);
        if (signal) cudaDestroyExternalSemaphore(signal);
        if (timeline) vk->freeGPUTimeline(timeline);
        if (front) cudaStreamDestroy(front);
        for (auto event : consumed)
            if (event) cudaEventDestroy(event);
        for (auto event : ready)
            if (event) cudaEventDestroy(event);
        if (estimate) cudaFreeHost(estimate);
    }

    bool begin(const VSVULKANAPI *api, VSCore *core, bool canExport, cudaStream_t stream, const VSFrame *src,
               V4Job &job, std::unique_lock<std::mutex> &readback) {
        if (!vk) initialize(api, core, job.adaptive, canExport);
        bool async;
        if (!waitInputs(core, stream, &src, 1, async, &job)) return false;
        if (!async) return true;
        if (job.adaptive) {
            // GPU bank reuse alone cannot protect the event or pinned bytes
            // if a worker is descheduled before copying its frame properties.
            readback = std::unique_lock<std::mutex>(reader[job.inputBank]);
            job.modelOut = estimate + 3 * job.inputBank;
            job.modelEvent = ready[job.inputBank];
        } else {
            job.readSemaphore = signal;
            job.readValue = ++value;
        }
        return true;
    }

    template<class Lease>
    bool publish(cudaStream_t stream, const VSFrame *src, VSFrame *dst, const V4Job &job, Lease &lease) {
        if (!enqueueSignal(stream)) return false;
        const uint64_t completion = value;
        if (job.adaptive) {
            // Let the next frame submit while this worker waits for its own
            // properties. The source stays alive through unpack and estimation.
            lease.release();
            if (cudaEventSynchronize(static_cast<cudaEvent_t>(job.modelEvent)) != cudaSuccess)
                return false;
        }
        if (job.readSemaphore) publishPlanes(src, job.readValue);
        publishPlanes(dst, completion, 1); // Y retains its own producer.
        return true;
    }

    // Keep every input until publication succeeds. On host fallback or
    // any submission error the caller drains the stream before release.
    bool beginTemporal(const VSVULKANAPI *api, VSCore *core, bool canExport, cudaStream_t stream,
                       const VSFrame *const *frames, int numFrames, bool &async) {
        if (!vk) initialize(api, core, false, canExport);
        return waitInputs(core, stream, frames, numFrames, async, nullptr);
    }

    bool publishTemporal(cudaStream_t stream, const VSFrame *const *frames, int numFrames, VSFrame *dst) {
        if (!signal || numFrames < 1 || numFrames > maxFrames || !enqueueSignal(stream)) return false;
        // Fusion is the last reader of every tap. On exported inputs R81
        // records the highest reader completion per timeline, preserving
        // the original handoff pair for overlapping windows and filters.
        for (int i = 0; i < numFrames; ++i)
            publishPlanes(frames[i], value);
        publishPlanes(dst, value, 1); // Y retains its own producer.
        return true;
    }
};

} // namespace lgcr
