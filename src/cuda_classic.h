#pragma once

#include "frame_memory.h"
#include <cuda_runtime_api.h>

namespace lgcr {

class ClassicIO {
    struct CudaPages {
        using Registration = bool;
        // Portable CUDA registrations are shared across devices.
        uintptr_t domain() const { return 0; }

        PinResult pin(void *base, size_t size, bool &registered) const noexcept {
            auto result = cudaHostRegister(base, size, cudaHostRegisterPortable);
            if (result == cudaSuccess) {
                registered = true;
                return PinResult::Ready;
            }
            cudaGetLastError();
            // Another plugin may unregister its pages at any time.
            return result == cudaErrorHostMemoryAlreadyRegistered ? PinResult::Foreign : PinResult::Failed;
        }

        bool unpin(void *base, bool) const noexcept {
            if (cudaHostUnregister(base) == cudaSuccess) return true;
            cudaGetLastError();
            return false;
        }
    };
    FrameMemory<CudaPages> pages;

  public:
    bool available(VSCore *core, const VSAPI *api) { return pages.available(core, api); }

    // A temporal window may upload several frames or none, but downloads
    // exactly once. Accumulate the mask until that final call.
    unsigned prepare(VSCore *core, const VSAPI *api, const VSFrame *src, VSFrame *dst,
                     unsigned mask = 0, bool cached = false) {
        if (!pages.available(core, api)) return 0;
        if (src) {
            for (int k = 0; k < 3; ++k)
                if (pages.get(src, k)) mask |= 1u << k;
        }
        if (!dst) return mask;
        for (int k = 1; k < 3; ++k) {
            api->getWritePtr(dst, k); // Resolve copy-on-write before querying the block.
            if (pages.get(dst, k)) mask |= 1u << (k + 2);
        }
        pages.count(mask, cached);
        return mask;
    }
};

} // namespace lgcr
