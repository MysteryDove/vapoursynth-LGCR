#pragma once

#include "backend.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#if LGCR_SIMD && HWY_ARCH_X86
#include <hwy/cache_control.h>
#endif

namespace lgcr {

// Copy only active bytes between a VS plane and the DMA buffer.
inline void copyRows(uint8_t *dst, ptrdiff_t dstStride, const uint8_t *src, ptrdiff_t srcStride,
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

} // namespace lgcr
