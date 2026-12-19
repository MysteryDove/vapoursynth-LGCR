#pragma once

#include <cuda_runtime_api.h>

namespace lgcr {

struct CudaStorage {
    CudaStorage() = default;
    CudaStorage(const CudaStorage &) = delete;
    CudaStorage &operator=(const CudaStorage &) = delete;
    unsigned char *p = nullptr;
    size_t bytes = 0;
    ~CudaStorage() {
        if (p) cudaFree(p);
    }
    bool reserve(size_t count) {
        if (bytes >= count) return true;
        if (p) cudaFree(p);
        bytes = 0;
        p = nullptr;
        if (cudaMalloc(reinterpret_cast<void **>(&p), count) != cudaSuccess) return false;
        bytes = count;
        return true;
    }
};

} // namespace lgcr
