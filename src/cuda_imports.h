#pragma once

#include "cuda_external.h"
#include "cuda_temporal.h"

#include <array>
#include <cstring>
#include <optional>

namespace lgcr {

// R81 accounts for private scratch and sampling tables on every platform.
// Windows also charges the process once per imported allocation.
struct Reservation {
    const VSVULKANAPI *vk = nullptr;
    VSGPUMemoryReservation *token = nullptr;
    size_t declared = 0;
    size_t imported = 0;
    bool exportSemaphores = false;
    int device = -1;

    Reservation() = default;
    Reservation(const Reservation &) = delete;
    Reservation &operator=(const Reservation &) = delete;
    ~Reservation() {
        if (token) vk->releaseGPUMemoryReservation(token);
    }
    // R81 can evict cached frames before a foreign allocation. Update only
    // on size changes and restore the actual total after a failed allocation.
    void resize(size_t bytes) {
        if (token && declared != bytes) {
            vk->updateGPUMemoryReservation(token, bytes + imported);
            declared = bytes;
        }
    }
    void setImported(size_t bytes) {
        imported = bytes;
        vk->updateGPUMemoryReservation(token, declared + imported);
    }
    bool attach(const VSAPI *api, VSCore *core, size_t bytes) {
        int current;
        if (cudaGetDevice(&current) != cudaSuccess) return false;
        if (token) {
            if (device != current) return false;
            resize(bytes);
            return true;
        }
        vk = api->getVulkanAPI();
        if (!vk) return false;
        char err[256] = {};
        VSVulkanCoreInfo info{};
        cudaDeviceProp props{};
        if (vk->getVulkanCoreInfo(core, &info, err, sizeof(err)) ||
            cudaGetDeviceProperties(&props, current) != cudaSuccess ||
            std::memcmp(info.deviceUUID, props.uuid.bytes, 16))
            return false;
        device = current;
        exportSemaphores = info.semaphoreExportHandleType == CudaExport::semaphoreType;
        declared = bytes;
        token = vk->reserveGPUMemory(core, bytes, err, sizeof(err));
        return token != nullptr;
    }
};

// Imports refer to whole Vulkan allocations. Several planes can share one.
struct Import {
    uint64_t id = 0;
    cudaExternalMemory_t memory = nullptr;
    unsigned char *ptr = nullptr;
    bool inUse = false;

    Reservation &budget;
    size_t bytes;
    Import(Reservation &budget, size_t bytes) : budget(budget), bytes(bytes) {
        if constexpr (VS_GPU_IMPORT_CHARGED_AGAIN) budget.setImported(budget.imported + bytes);
    }
    Import(const Import &) = delete;
    Import &operator=(const Import &) = delete;
    ~Import() {
        if (ptr) cudaFree(ptr);
        if (memory) cudaDestroyExternalMemory(memory);
        if constexpr (VS_GPU_IMPORT_CHARGED_AGAIN) budget.setImported(budget.imported - bytes);
    }
};

class Imports {
    // Allow one allocation per plane for the center, all references and
    // the output. Temporal filters also reuse these mappings across
    // overlapping windows. A slot holds no VRAM until an actual import.
    std::array<std::optional<Import>, 3 * (maxTemporalRefs + 2)> entries{};
    size_t limit = 0;
    cudaStream_t stream = nullptr;

  public:
    void begin(cudaStream_t s, bool temporal) {
        // Keep the smaller cache for standalone Recon. A 4K float window
        // can span more than 24 blocks even with a radius of one.
        limit = temporal ? entries.size() : 24;
        stream = s;
        for (size_t i = 0; i < limit; ++i)
            if (entries[i]) entries[i]->inUse = false;
    }

    bool map(Reservation &budget, const VSFrame *frame, int plane, Surface &surface, size_t bytes) {
        VSVulkanExportedMemory m{};
        char err[256] = {};
        if (budget.vk->exportGPUPlane(frame, plane, &m, err, sizeof(err))) return false;
        CudaExport handle(m.handle);
        if (!handle.valid() || m.handleType != CudaExport::memoryType || m.offset > m.memorySize ||
            m.size > m.memorySize - m.offset || bytes > m.size)
            return false;
        size_t slot = limit;
        for (size_t i = 0; i < limit; ++i) {
            auto &e = entries[i];
            if (!e) {
                if (slot == limit) slot = i;
            } else if (e->id == m.memoryId) {
                e->inUse = true;
                surface.data = e->ptr + m.offset;
                return true;
            }
        }
        if (slot == limit) {
            // Drain once before the first eviction. Keep the mappings
            // already handed to this job, even before it launches.
            for (size_t i = 0; i < limit; ++i) {
                if (entries[i]->inUse) continue;
                if (slot == limit && cudaStreamSynchronize(stream) != cudaSuccess) return false;
                entries[i].reset();
                slot = i;
            }
            if (slot == limit) return false;
        }
        auto &e = entries[slot];
        e.emplace(budget, m.memorySize);
        cudaExternalMemoryHandleDesc h{};
        handle.describe(h);
        h.size = m.memorySize;
        if (cudaImportExternalMemory(&e->memory, &h) != cudaSuccess) {
            e.reset();
            return false;
        }
        handle.imported();
        cudaExternalMemoryBufferDesc b{};
        b.size = m.memorySize;
        if (cudaExternalMemoryGetMappedBuffer(reinterpret_cast<void **>(&e->ptr), e->memory, &b) !=
            cudaSuccess) {
            e.reset();
            return false;
        }
        e->id = m.memoryId;
        e->inUse = true;
        surface.data = e->ptr + m.offset;
        return true;
    }
};

} // namespace lgcr
