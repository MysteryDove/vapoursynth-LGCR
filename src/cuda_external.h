#pragma once

#include <VSVulkan4.h>
#include <cuda_runtime_api.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace lgcr {

// R81 duplicates a handle on every export, including a cache hit. CUDA
// consumes an fd on success only. An NT handle always belongs to us.
class CudaExport {
    intptr_t value;

  public:
    explicit CudaExport(intptr_t handle) : value(handle) {}
    CudaExport(const CudaExport &) = delete;
    CudaExport &operator=(const CudaExport &) = delete;

#ifdef _WIN32
    static constexpr auto memoryType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    static constexpr auto semaphoreType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    bool valid() const { return value && value != -1; }
    ~CudaExport() {
        if (valid()) CloseHandle(reinterpret_cast<HANDLE>(value));
    }
    void describe(cudaExternalMemoryHandleDesc &desc) const {
        desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
        desc.handle.win32.handle = reinterpret_cast<HANDLE>(value);
    }
    void describe(cudaExternalSemaphoreHandleDesc &desc) const {
        desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
        desc.handle.win32.handle = reinterpret_cast<HANDLE>(value);
    }
    void imported() {}
#else
    static constexpr auto memoryType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    static constexpr auto semaphoreType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    bool valid() const { return value >= 0; }
    ~CudaExport() {
        if (valid()) close(static_cast<int>(value));
    }
    void describe(cudaExternalMemoryHandleDesc &desc) const {
        desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
        desc.handle.fd = static_cast<int>(value);
    }
    void describe(cudaExternalSemaphoreHandleDesc &desc) const {
        desc.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
        desc.handle.fd = static_cast<int>(value);
    }
    void imported() { value = -1; }
#endif
};

} // namespace lgcr
