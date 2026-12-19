#include "compute.h"
#include "../gpu_io.h"
#include "../vulkan_classic.h"

#include <chrono>
#include <limits>
#if LGCR_SIMD && HWY_ARCH_X86
#include <hwy/cache_control.h>
#endif

namespace lgcr {
namespace {

constexpr uint32_t allStages = vk::compute | vk::transfer;
using Clock = std::chrono::steady_clock;

struct CachedFrame {
    vk::Buffer image;
};

struct HostSlot {
    vk::Slot commands;
    vk::Buffer upload[vk::maxRefs + 1], download, fused;
};

void copyRows(uint8_t *dst, ptrdiff_t dstStride, const uint8_t *src, ptrdiff_t srcStride,
              ptrdiff_t width, int height) {
    if (dstStride == width && srcStride == width) {
        const ptrdiff_t bytes = width * height;
#if LGCR_SIMD && HWY_ARCH_X86
        // Bypass read-for-ownership when copying whole planes across
        // the host boundary. Finish the stores before submitting DMA.
        const hn::CappedTag<uint8_t, 32> d;
        constexpr ptrdiff_t lanes = hn::MaxLanes(d);
        if (bytes >= (1 << 20) && ((uintptr_t(dst) | bytes) & 63) == 0) {
            for (ptrdiff_t i = 0; i < bytes; i += 64)
                for (ptrdiff_t j = 0; j < 64; j += lanes)
                    hn::Stream(hn::LoadU(d, src + i + j), d, dst + i + j);
            hwy::FlushStream();
            return;
        }
#endif
        std::memcpy(dst, src, bytes);
        return;
    }
    for (int row = 0; row < height; ++row)
        std::memcpy(dst + row * dstStride, src + row * srcStride, width);
}

} // namespace

struct VulkanBackend {
    std::shared_ptr<vk::Device> dev;
    LGCRData options;
    vk::Workspace work;
    std::map<std::pair<double, double>, vk::Plan> plans;
    std::mutex record;
    GpuFramePool<CachedFrame> pool;
    HostSlot slots[GpuFramePool<CachedFrame>::slots];
    VulkanClassic classic;
#ifdef LGCR_GPU_IO
    VSGPUExecPool *exec{};
    vk::Slot resident;
#endif

    VulkanBackend(const LGCRData &d, VSCore *core, const VSAPI *api, bool temporal)
        : dev(vk::Device::create(core, api, d.resident)), options(d), pool(d, temporal) {
        const auto &limits = dev->properties.limits;
        if (int64_t(d.outW / 2) * (d.outH / 2) > std::numeric_limits<int>::max() / 41 ||
            uint32_t(1 + (d.outW - 1) / 8) > limits.maxComputeWorkGroupCount[0] ||
            uint32_t(1 + (d.outH - 1) / 8) > limits.maxComputeWorkGroupCount[1] ||
            ((d.fringe || (d.fringeBP && d.bp > 0)) &&
             uint32_t(1 + (d.outH - 1) / 6) > limits.maxComputeWorkGroupCount[1]))
            throw std::runtime_error("frame exceeds Vulkan dispatch or indexing limits");
        work.prepare(*dev, d, !d.resident || !temporal, temporal);
#ifdef LGCR_GPU_IO
        if (d.resident) {
            char error[512]{};
            exec = dev->vs->createGPUExecPool(core, vqCompute, error, sizeof(error));
            if (!exec) throw std::runtime_error(error);
        }
#endif
        if (dev->hostImport)
            classic.init(dev->physical, dev->device, dev->load, dev->instance);
    }

    ~VulkanBackend() {
#ifdef LGCR_GPU_IO
        // The pool drains in-flight reads and writes before the long-lived
        // scratch buffers, lookup tables and pipelines can be destroyed.
        if (exec) dev->vs->freeGPUExecPool(exec);
#endif
    }

    const vk::Plan &plan(const LGCRData &d) {
        auto [it, fresh] = plans.try_emplace({d.shiftX, d.shiftY});
        if (fresh) {
            try {
                it->second.prepare(*dev, d);
            } catch (...) {
                plans.erase(it);
                throw;
            }
        }
        return it->second;
    }

#ifdef LGCR_GPU_IO
    vk::Frame nativeFrame(const VSFrame *frame, const VSAPI *api, int first) {
        vk::Frame result{};
        for (int p = first; p < 3; ++p) {
            VSVulkanPlaneInfo info{};
            if (dev->vs->getGPUPlane(frame, p, &info))
                throw std::runtime_error("expected a GPU plane");
            VkBufferDeviceAddressInfo address{};
            address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            address.buffer = info.buffer;
            result.addr[p] = dev->GetBufferDeviceAddress(dev->device, &address);
            result.pitch[p] = int(api->getStride(frame, p) / options.viOut.format.bytesPerSample);
            if (!result.addr[p]) throw std::runtime_error("missing GPU plane address");
        }
        return result;
    }

    void runResident(const VSFrame *center, const TemporalWindow *window, VSFrame *dst,
                     VSMap *props, const VSAPI *api, bool profile) {
        std::lock_guard lock(record);
        vk::Window frames{};
        frames[0] = nativeFrame(center, api, 0);
        frames.back() = nativeFrame(dst, api, 1);
        LGCRData d = options;
        if (!window) applyFrameChromaSiting(d, &d.viIn->format, center, api);
        const auto *sampling = window ? nullptr : &plan(d);
        resident.prepare(*dev, false, profile);
        vk::Submission sub(*dev, resident, profile);
        sub.beginResident(exec);
        dev->vs->gpuExecReadsFrame(sub.context, center);
        for (int p : {1, 2}) dev->vs->gpuExecWritesPlane(sub.context, dst, p);
        // Consecutive submissions on this queue reuse the same scratch.
        // No CPU wait or external-memory export is needed for native planes.
        sub.barrier(allStages, allStages);
        if (window) {
            int count = 0;
            for (const auto &tap : window->frames) {
                dev->vs->gpuExecReadsFrame(sub.context, tap.frame);
                auto &f = frames[++count];
                f = nativeFrame(tap.frame, api, 0);
                f.distance = std::abs(tap.offset);
            }
            work.fuse(sub, d, frames, count);
        } else {
            work.reconstruct(sub, d, *sampling, initialModel(d, center, api),
                             frames[0], frames.back(), work.stats);
        }
        const bool async = gpuAsyncEnabled() && !sub.timing;
        sub.submit(!async);
        sub.writeProfile(props, api);
        api->mapSetInt(props, "_LGCR_gpu_async", async, maReplace);
    }
#endif

    // Unpack consumes the 4:2:0 image before the final UV stores. Reuse
    // that storage for 4:4:4 and keep the original Y for motion matching.
    unsigned upload(vk::Submission &sub, const VSFrame *src, const VSAPI *api,
                    vk::Buffer &stage, vk::Buffer &raw, vk::Frame &frame) {
        const auto &d = options;
        const int unit = d.viOut.format.bytesPerSample;
        const size_t bytes = size_t(d.outW) * d.outH * unit;
        const size_t chroma = (bytes / 4 + 3) & ~size_t(3);
        unsigned direct = 0;
        for (int p = 0; p < 3; ++p) {
            const ptrdiff_t width = d.outW / (p ? 2 : 1) * unit;
            const int height = d.outH / (p ? 2 : 1);
            const size_t length = p ? chroma : bytes;
            const size_t to = p == 0 ? 0 : bytes + (p - 1) * chroma;
            const auto *ptr = api->getReadPtr(src, p);
            const auto stride = api->getStride(src, p);
            VkDeviceSize offset{};
            VkBuffer imported{};
            if (width == stride && size_t(width * height) == length)
                imported = classic.get(dev->core, api, src, p, ptr, length, offset);
            if (imported) {
                sub.copy(sub.upload, imported, raw.buffer, length, offset, to);
                direct |= 1u << p;
            } else if (raw.mapped) {
                copyRows(static_cast<uint8_t *>(raw.mapped) + to, width, ptr, stride, width, height);
            } else {
                stage.allocate(*dev, bytes + 2 * chroma, vk::Memory::Staging);
                copyRows(static_cast<uint8_t *>(stage.mapped) + to, width, ptr, stride, width, height);
                sub.copy(sub.upload, stage.buffer, raw.buffer, length, to, to);
            }
            frame.addr[p] = raw.address + to;
            frame.pitch[p] = int(width / unit);
        }
        sub.stamp("upload");
        return direct;
    }

    int runHost(int n, const VSFrame *center, const TemporalWindow *window, VSFrame *dst,
                VSMap *props, const VSAPI *api, bool profile) {
        GpuFramePool<CachedFrame>::Lease lease(pool, n, window);
        auto &slot = slots[lease.slot];
        const auto &d = options;
        const int count = window ? int(window->frames.size()) : 0;
        const ptrdiff_t stride = d.outW * d.viOut.format.bytesPerSample;
        const size_t bytes = stride * d.outH;
        const bool model = d.bp > 0 && d.bpKernel != BPKernel::Area;
        // Keep the estimate alongside each cached image. The download
        // queue copies only these three floats for the frame properties.
        const size_t statsOffset = 3 * bytes;
        const size_t frameSize = statsOffset + sizeof(BPEstimate);
        auto offset = [&](int i) { return i ? window->frames[i - 1].offset : 0; };

        slot.commands.prepare(*dev, true, profile);
        vk::Submission sub(*dev, slot.commands, profile);
        sub.beginHost();
        std::unique_lock lock(record);
        // The cache lease spans the final readback. The command recording
        // lock only protects the publication of newly reconstructed taps.
        auto &entries = lease.entries;
        int misses = 0;
        unsigned direct = 7;
        vk::Window frames{};
        for (int i = 0; i <= count; ++i) {
            auto &entry = *entries[i];
            auto &raw = entry.image;
            raw.allocate(*dev, frameSize, vk::Memory::Frame);
            frames[i] = {{raw.address, raw.address + bytes, raw.address + 2*bytes},
                         {d.outW, d.outW, d.outW}, std::abs(offset(i))};
            if (entry.ready) continue;

            const auto *src = i ? window->frames[i - 1].frame : center;
            LGCRData local = d;
            applyFrameChromaSiting(local, &d.viIn->format, src, api);
            vk::Frame input{};
            sub.barrier(allStages, allStages);
            direct &= upload(sub, src, api, slot.upload[misses++], raw, input);
            work.reconstruct(sub, local, plan(local), initialModel(local, src, api),
                             input, frames[i], raw, statsOffset);
        }
        const auto &base = entries[0]->image;
        if (count) {
            slot.fused.allocate(*dev, 2 * bytes, vk::Memory::Frame);
            frames.back() = {{0, slot.fused.address, slot.fused.address + bytes}, {0, d.outW, d.outW}, 0};
            sub.barrier(allStages, allStages);
            work.fuse(sub, d, frames, count);
        }
        // The processed semaphore carries the memory dependency to DMA.
        if (sub.download == sub.cmd) sub.barrier(allStages, vk::transfer);
        auto &download = slot.download;
        if (model) {
            download.allocate(*dev, 2 * bytes + sizeof(BPEstimate), vk::Memory::Staging);
            sub.copy(sub.download, base.buffer, download.buffer, sizeof(BPEstimate), statsOffset, 2 * bytes);
        }
        uint8_t *outputs[2]{};
        for (int p : {1, 2}) {
            auto *ptr = api->getWritePtr(dst, p);
            VkDeviceSize to{};
            VkBuffer buffer{};
            if (api->getStride(dst, p) == stride)
                buffer = classic.get(dev->core, api, dst, p, ptr, bytes, to);
            if (buffer) {
                direct |= 1u << (p + 2);
            } else {
                download.allocate(*dev, 2 * bytes + sizeof(BPEstimate), vk::Memory::Staging);
                buffer = download.buffer;
                to = (p - 1) * bytes;
                outputs[p - 1] = ptr;
            }
            const size_t from = (count ? p - 1 : p) * bytes;
            sub.copy(sub.download, count ? slot.fused.buffer : base.buffer, buffer, bytes, from, to);
        }
        sub.stamp("download");
        sub.submit();
        for (int i = 0; i <= count; ++i) entries[i]->ready = true;
        lock.unlock();
        sub.wait();
        classic.count(direct, misses == 0);
        sub.writeProfile(props, api);
        auto *mapped = static_cast<const uint8_t *>(download.mapped);
        for (int i : {0, 1})
            if (outputs[i])
                copyRows(outputs[i], api->getStride(dst, i + 1), mapped + i * bytes, stride, stride, d.outH);
        if (model) {
            BPEstimate result;
            std::memcpy(&result, mapped + 2 * bytes, sizeof(result));
            api->mapSetFloat(props, "_LGCR_bp_lanczos", result.lanczos, maReplace);
            api->mapSetFloat(props, "_LGCR_bp_triangle", result.triangle, maReplace);
            api->mapSetFloat(props, "_LGCR_bp_confidence", result.gain, maReplace);
        }
        api->mapSetInt(props, "_LGCR_gpu_async", 0, maReplace);
        return misses;
    }
};

std::shared_ptr<VulkanBackend> makeVulkanBackend(const LGCRData &d, VSCore *core,
                                                 const VSAPI *api, bool temporal) {
    try {
        return std::make_shared<VulkanBackend>(d, core, api, temporal);
    } catch (const vk::HostUnavailable &e) {
        const std::string message = std::string("LGCR: ") + e.what() + ". Using the CPU for host frames.";
        api->logMessage(mtWarning, message.c_str(), core);
        return {};
    }
}

// Takes ownership of the center reference. The window owns its other taps.
const VSFrame *processVulkan(VulkanBackend &state, int n, const VSFrame *center,
                             const TemporalWindow *window, VSFrameContext *ctx,
                             const VSAPI *api, bool profile) {
    const auto start = profile ? Clock::now() : Clock::time_point{};
    const auto &d = state.options;
    auto *dst = newChromaFrame(d.viOut, center, state.dev->core, api);
    try {
        if (!dst) throw std::runtime_error("cannot allocate output frame");
        const bool fused = d.resident && window;
        auto *props = fused ? api->getFramePropertiesRW(dst) : spatialProps(dst, api);
        int misses = 0;
#ifdef LGCR_GPU_IO
        if (d.resident)
            state.runResident(center, window, dst, props, api, profile);
        else
#endif
            misses = state.runHost(n, center, window, dst, props, api, profile);
        api->mapSetInt(props, "_LGCR_vulkan_pipeline", 1, maReplace);
        api->mapSetInt(props, "_LGCR_bp_vulkan", d.bp > 0, maReplace);
        api->mapSetInt(props, "_LGCR_gpu_io", d.resident, maReplace);
        if (window)
            api->mapSetInt(props, "_LGCR_temporal_vulkan", !window->frames.empty(), maReplace);
        if (profile) {
            int err;
            const double spatial = fused ? api->mapGetFloat(props, "_LGCR_total_us", 0, &err) : 0.;
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            api->mapSetFloat(props, "_LGCR_total_us", spatial + us, maReplace);
            if (window) {
                api->mapSetInt(props, "_LGCR_temporal_refs", window->frames.size(), maReplace);
                if (!d.resident) api->mapSetInt(props, "_LGCR_spatial_misses", misses, maReplace);
            }
        }
    } catch (const std::exception &e) {
        if (dst) api->freeFrame(dst);
        dst = nullptr;
        api->setFilterError((std::string("LGCR Vulkan: ") + e.what()).c_str(), ctx);
    }
    api->freeFrame(center);
    return dst;
}

} // namespace lgcr
