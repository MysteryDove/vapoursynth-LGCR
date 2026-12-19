#pragma once

#include "frame_memory.h"
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>

#include <optional>
#include <type_traits>

namespace lgcr {

// Import Classic pages only for transfer commands. They never become shader
// storage, and no mapping or device address is needed.
class VulkanClassic {
    struct HostPages {
        struct Registration {
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
        };

        static constexpr auto handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        static constexpr auto usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkDevice device = VK_NULL_HANDLE;
        VkDeviceSize alignment = 0, maxSize = 0;
        uint32_t coherent = 0, limit = 0;
        // One VkDeviceMemory per imported block. Conservatively bound all
        // LGCR imports, even if multiple cores share the same logical device.
        inline static std::atomic<uint32_t> imports{0};

        PFN_vkCreateBuffer createBuffer = nullptr;
        PFN_vkDestroyBuffer destroyBuffer = nullptr;
        PFN_vkGetBufferMemoryRequirements2 requirements = nullptr;
        PFN_vkGetMemoryHostPointerPropertiesEXT pointerProperties = nullptr;
        PFN_vkAllocateMemory allocate = nullptr;
        PFN_vkFreeMemory freeMemory = nullptr;
        PFN_vkBindBufferMemory bind = nullptr;

        uintptr_t domain() const { return reinterpret_cast<uintptr_t>(device); }

        bool load(VkPhysicalDevice physical, VkDevice dev, PFN_vkGetInstanceProcAddr get, VkInstance instance) {
            if (!physical || !dev || !get || !instance) return false;
            auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                get(instance, "vkGetPhysicalDeviceProperties2"));
            auto memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
                get(instance, "vkGetPhysicalDeviceMemoryProperties"));
            auto external = reinterpret_cast<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
                get(instance, "vkGetPhysicalDeviceExternalBufferProperties"));
            auto proc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(get(instance, "vkGetDeviceProcAddr"));
            if (!properties || !memory || !external || !proc) return false;

            VkPhysicalDeviceExternalBufferInfo check{};
            check.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
            check.usage = usage;
            check.handleType = handle;
            VkExternalBufferProperties caps{};
            caps.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
            external(physical, &check, &caps);
            auto flags = caps.externalMemoryProperties.externalMemoryFeatures;
            // Dedicated allocations cannot be chained to host pointer imports.
            if (!(flags & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ||
                (flags & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
                return false;

            VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{};
            host.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
            VkPhysicalDeviceMaintenance3Properties limits{};
            limits.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
            limits.pNext = &host;
            VkPhysicalDeviceProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props.pNext = &limits;
            properties(physical, &props);
            alignment = host.minImportedHostPointerAlignment;
            limit = props.properties.limits.maxMemoryAllocationCount / 4;
            maxSize = limits.maxMemoryAllocationSize;

            // We cannot flush or invalidate an unmapped import. Require
            // coherent visibility and synchronize the copy with a host fence.
            VkPhysicalDeviceMemoryProperties types{};
            memory(physical, &types);
            constexpr auto required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            for (uint32_t i = 0; i < types.memoryTypeCount; ++i)
                if ((types.memoryTypes[i].propertyFlags & required) == required) coherent |= 1u << i;

            device = dev;
            auto resolve = [&](auto &fn, const char *name) {
                fn = reinterpret_cast<std::decay_t<decltype(fn)>>(proc(dev, name));
                return fn != nullptr;
            };
            return alignment && limit && maxSize && coherent &&
                   resolve(createBuffer, "vkCreateBuffer") && resolve(destroyBuffer, "vkDestroyBuffer") &&
                   resolve(requirements, "vkGetBufferMemoryRequirements2") &&
                   resolve(pointerProperties, "vkGetMemoryHostPointerPropertiesEXT") &&
                   resolve(allocate, "vkAllocateMemory") && resolve(freeMemory, "vkFreeMemory") &&
                   resolve(bind, "vkBindBufferMemory");
        }

        bool importBlock(void *base, size_t size, Registration &r) const noexcept {
            VkMemoryHostPointerPropertiesEXT types{};
            types.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            if (pointerProperties(device, handle, base, &types) != VK_SUCCESS) return false;
            uint32_t compatible = coherent & types.memoryTypeBits;
            if (!compatible) return false;

            VkExternalMemoryBufferCreateInfo ext{};
            ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            ext.handleTypes = handle;
            VkBufferCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            info.pNext = &ext;
            info.usage = usage;
            info.size = size;
            VkBuffer buffer;
            if (createBuffer(device, &info, nullptr, &buffer) != VK_SUCCESS) return false;
            r.buffer = buffer;

            VkBufferMemoryRequirementsInfo2 query{};
            query.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
            query.buffer = buffer;
            VkMemoryDedicatedRequirements dedicated{};
            dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
            VkMemoryRequirements2 req{};
            req.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
            req.pNext = &dedicated;
            requirements(device, &query, &req);
            compatible &= req.memoryRequirements.memoryTypeBits;
            if (!compatible || dedicated.requiresDedicatedAllocation || req.memoryRequirements.size > size)
                return false;

            VkImportMemoryHostPointerInfoEXT host{};
            host.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            host.handleType = handle;
            host.pHostPointer = base;
            VkMemoryAllocateInfo alloc{};
            alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            alloc.pNext = &host;
            alloc.allocationSize = size;
            while (!(compatible & (1u << alloc.memoryTypeIndex))) ++alloc.memoryTypeIndex;
            VkDeviceMemory memory;
            if (allocate(device, &alloc, nullptr, &memory) != VK_SUCCESS) return false;
            r.memory = memory;
            return bind(device, buffer, memory, 0) == VK_SUCCESS;
        }

        PinResult pin(void *base, size_t size, Registration &r) const noexcept {
            if (reinterpret_cast<uintptr_t>(base) % alignment || size % alignment || size > maxSize)
                return PinResult::Failed;
            if (imports.fetch_add(1, std::memory_order_relaxed) >= limit) {
                imports.fetch_sub(1, std::memory_order_relaxed);
                return PinResult::Capped;
            }
            if (importBlock(base, size, r)) return PinResult::Ready;
            unpin(base, r);
            return PinResult::Failed;
        }

        bool unpin(void *, Registration r) const noexcept {
            if (r.buffer) destroyBuffer(device, r.buffer, nullptr);
            if (r.memory) freeMemory(device, r.memory, nullptr);
            imports.fetch_sub(1, std::memory_order_relaxed);
            return true;
        }
    };

    std::optional<FrameMemory<HostPages>> pages;

  public:
    // Call once after enabling VK_EXT_external_memory_host on the device.
    void init(VkPhysicalDevice physical, VkDevice device, PFN_vkGetInstanceProcAddr get, VkInstance instance) {
        HostPages driver;
        if (driver.load(physical, device, get, instance)) pages.emplace(driver);
    }

    // Retain the frame until the copy completes. Resolve output copy-on-write
    // first and use the returned offset, since the block includes metadata.
    VkBuffer get(VSCore *core, const VSAPI *api, const VSFrame *frame, int plane,
                 const void *ptr, size_t bytes, VkDeviceSize &offset) {
        offset = 0;
        if (!pages || !pages->available(core, api)) return VK_NULL_HANDLE;
        size_t start = 0;
        auto registration = pages->get(frame, plane, ptr, bytes, &start);
        if (registration.buffer) offset = start;
        return registration.buffer;
    }

    void count(unsigned mask, bool cached) {
        if (pages) pages->count(mask, cached);
    }

    // Drain outstanding submissions before releasing imports or the device.
    void reset() { pages.reset(); }
};

} // namespace lgcr
