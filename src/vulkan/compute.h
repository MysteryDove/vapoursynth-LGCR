#pragma once

#include "runtime.h"
#include "../temporal.h"

namespace lgcr::vk {

// ModelStats in model.glsl fits in 1 MiB including std430 padding.
constexpr size_t statsBytes = 1u << 20;
constexpr int maxRefs = TemporalWindow::maxRefs;
static_assert(maxRefs == 16, "Keep the frame and counter arrays in temporal.glsl in sync");

struct Plan {
    Buffer table;
    VkDeviceAddress down, up, bank, axes, weights;
    void prepare(Device &dev, const LGCRData &d);
};

// Addresses in the native core or a private, tightly packed host staging buffer.
struct Frame {
    VkDeviceAddress addr[3];
    int pitch[3], distance;
};
using Window = std::array<Frame, maxRefs + 2>;
static_assert(sizeof(Frame) == 40);

struct Workspace {
    Buffer samples, stats, metadata;
    void prepare(Device &dev, const LGCRData &d, bool spatial, bool temporal);
    void reconstruct(Submission &sub, const LGCRData &d, const Plan &plan, BPEstimate model,
                     const Frame &src, const Frame &dst, const Buffer &report,
                     VkDeviceSize offset = 0);
    void fuse(Submission &sub, const LGCRData &d, const Window &frames, int count);
};

} // namespace lgcr::vk
