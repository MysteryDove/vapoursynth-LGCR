// Reuse a slot after a single failed allocation, without a Vulkan driver.
#include "vulkan/runtime.h"

#include <cassert>
#include <type_traits>

using namespace lgcr::vk;

namespace {
enum class Failure { Create, Allocate, Bind, Map, Address, None };
Failure fault;
int live = 0;

template<class T> T handle() {
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(&live);
    else return 1;
}

VkResult acquire(Failure stage) {
    if (fault == stage) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    ++live;
    return VK_SUCCESS;
}

void retry(Buffer &slot, Device &dev, Failure stage) {
    fault = stage;
    try {
        slot.allocate(dev, 256, Memory::Staging);
        assert(false);
    } catch (const std::runtime_error &) {
        assert(live == 0 && !slot.owner && !slot.size);
    }
    fault = Failure::None;
    slot.allocate(dev, 256, Memory::Staging);
    assert(slot.owner == &dev && slot.size == 256 && slot.address && slot.mapped);
}
} // namespace

int main() {
    Device dev;
    dev.memory.memoryTypeCount = 1;
    dev.memory.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // Write non-null outputs even on errors to catch cleanup of invalid handles.
    dev.CreateBuffer = [](VkDevice, const VkBufferCreateInfo *, const VkAllocationCallbacks *, VkBuffer *out) {
        *out = handle<VkBuffer>();
        return acquire(Failure::Create);
    };
    dev.GetBufferMemoryRequirements = [](VkDevice, VkBuffer, VkMemoryRequirements *req) {
        *req = {256, 1, 1};
    };
    dev.AllocateMemory = [](VkDevice, const VkMemoryAllocateInfo *, const VkAllocationCallbacks *, VkDeviceMemory *out) {
        *out = handle<VkDeviceMemory>();
        return acquire(Failure::Allocate);
    };
    dev.BindBufferMemory = [](VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) {
        return fault == Failure::Bind ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
    };
    dev.MapMemory = [](VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void **out) {
        *out = &live;
        return acquire(Failure::Map);
    };
    dev.GetBufferDeviceAddress = [](VkDevice, const VkBufferDeviceAddressInfo *) -> VkDeviceAddress {
        return fault == Failure::Address ? 0 : 1;
    };
    dev.DestroyBuffer = [](VkDevice, VkBuffer, const VkAllocationCallbacks *) { --live; };
    dev.FreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks *) { --live; };
    dev.UnmapMemory = [](VkDevice, VkDeviceMemory) { --live; };
    for (auto stage : {Failure::Create, Failure::Allocate, Failure::Bind, Failure::Map, Failure::Address}) {
        Buffer slot;
        retry(slot, dev, stage);
        assert(live == 3);
    }
    assert(live == 0);
#ifdef LGCR_GPU_IO
    VSVULKANAPI api{};
    dev.vs = &api;
    api.createGPUBuffer = [](VSCore *, VkDeviceSize, VkBufferUsageFlags, VkMemoryPropertyFlags,
                             VkMemoryPropertyFlags, VSVulkanBufferInfo *info, char *, int) noexcept {
        if (acquire(Failure::Create) != VK_SUCCESS) return static_cast<VSGPUBuffer *>(nullptr);
        info->buffer = handle<VkBuffer>();
        info->address = 1;
        if (fault != Failure::Map) info->mapped = &live;
        return handle<VSGPUBuffer *>();
    };
    api.destroyGPUBuffer = [](VSGPUBuffer *) noexcept { --live; };
    for (auto stage : {Failure::Create, Failure::Map}) {
        Buffer slot;
        retry(slot, dev, stage);
        assert(live == 1);
    }
    assert(live == 0);
#endif
}
