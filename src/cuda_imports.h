#pragma once

#include "cuda_temporal.h"
#include <VSVulkan4.h>
#include <cuda_runtime_api.h>
#include <unistd.h>

#include <array>
#include <cstring>
#include <optional>

namespace lgcr {

// The core already owns the exported planes. Only declare LGCR's private
// scratch and sampling tables against the Vulkan device's VRAM budget.
struct Reservation {
    const VSVULKANAPI *vk = nullptr;
    VSGPUMemoryReservation *token = nullptr;
    size_t declared = 0;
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
            vk->updateGPUMemoryReservation(token, bytes);
            declared = bytes;
        }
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
        exportSemaphores = info.semaphoreExportHandleType == VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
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

    Import() = default;
    Import(const Import &) = delete;
    Import &operator=(const Import &) = delete;
    ~Import() {
        if (ptr) cudaFree(ptr);
        if (memory) cudaDestroyExternalMemory(memory);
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

    bool map(const VSVULKANAPI *vk, const VSFrame *frame, int plane, Surface &surface, size_t bytes) {
        VSVulkanExportedMemory m{};
        char err[256] = {};
        if (vk->exportGPUPlane(frame, plane, &m, err, sizeof(err))) return false;
        struct OwnedFd {
            int fd;
            ~OwnedFd() {
                if (fd >= 0) close(fd);
            }
        } fd{int(m.handle)};
        if (m.handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT || m.offset > m.memorySize ||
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
        e.emplace();
        cudaExternalMemoryHandleDesc h{};
        h.type = cudaExternalMemoryHandleTypeOpaqueFd;
        h.handle.fd = fd.fd;
        h.size = m.memorySize;
        if (cudaImportExternalMemory(&e->memory, &h) != cudaSuccess) {
            e.reset();
            return false;
        }
        fd.fd = -1; // CUDA owns the fd after successful import.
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
