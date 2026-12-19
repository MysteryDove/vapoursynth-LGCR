#include "runtime.h"
#include "shaders.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// Keep the Vulkan loader table independent of the Win32 A/W aliases.
#undef CreateSemaphore
#else
#include <dlfcn.h>
#endif
#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace lgcr::vk {

void check(VkResult code, const char *operation) {
    if (code != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with VkResult " + std::to_string(code));
}

namespace {

template<class T> T proc(PFN_vkVoidFunction f, const char *name) {
    if (!f) throw std::runtime_error(std::string("missing Vulkan entry point ") + name);
    return reinterpret_cast<T>(f);
}

#define INSTANCE(name) proc<PFN_vk##name>(load(instance, "vk" #name), "vk" #name)
#define DEVICE(name) proc<PFN_vk##name>(getDeviceProc(device, "vk" #name), "vk" #name)

bool computeLimits(PFN_vkGetPhysicalDeviceProperties2 query, VkPhysicalDevice gpu,
                   VkPhysicalDeviceProperties &properties) {
    VkPhysicalDeviceSubgroupProperties sg{};
    sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props{};
    props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props.pNext = &sg;
    query(gpu, &props);
    properties = props.properties;
    const uint32_t ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                         VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT;
    return properties.apiVersion >= VK_API_VERSION_1_2 &&
           (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
           (sg.supportedOperations & ops) == ops && properties.limits.maxComputeWorkGroupInvocations >= 256;
}

} // namespace

// Pipelines are immutable. Concurrent filters on a core share them, while
// command pools and all mutable frame data belong to each filter.
std::shared_ptr<Device> Device::create(VSCore *core, const VSAPI *api, bool resident) {
    static std::mutex lock;
    static std::map<std::pair<VSCore *, bool>, std::weak_ptr<Device>> devices;
    std::lock_guard guard(lock);
    for (auto it = devices.begin(); it != devices.end();) {
        if (it->second.expired()) it = devices.erase(it);
        else ++it;
    }
    auto &weak = devices[{core, resident}];
    if (auto shared = weak.lock()) return shared;
    auto result = std::make_shared<Device>();
    result->init(core, api, resident);
    weak = result;
    return result;
}

Device::~Device() {
    for (const auto &entry : pipelines)
        DestroyPipeline(device, entry.second, nullptr);
    if (layout) DestroyPipelineLayout(device, layout, nullptr);
    if (destroyDevice) destroyDevice(device, nullptr);
    if (destroyInstance) destroyInstance(instance, nullptr);
    if (library) {
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(library));
#else
        dlclose(library);
#endif
    }
}

void Device::openHost() {
#ifdef _WIN32
    library = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (library) {
        const auto symbol = GetProcAddress(static_cast<HMODULE>(library), "vkGetInstanceProcAddr");
        load = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void (*)()>(symbol));
    }
#else
    library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (library) load = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(library, "vkGetInstanceProcAddr"));
#endif
    if (!load) throw HostUnavailable("Vulkan loader unavailable");
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "LGCR";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    const VkResult result = INSTANCE(CreateInstance)(&ci, nullptr, &instance);
    if (result == VK_ERROR_INCOMPATIBLE_DRIVER)
        throw HostUnavailable("no compatible Vulkan driver");
    check(result, "vkCreateInstance");
    destroyInstance = INSTANCE(DestroyInstance);

    const auto enumerate = INSTANCE(EnumeratePhysicalDevices);
    uint32_t count = 0;
    check(enumerate(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> list(count);
    check(enumerate(instance, &count, list.data()), "vkEnumeratePhysicalDevices");
    int best = -1;
    for (auto candidate : list) {
        VkPhysicalDeviceProperties p{};
        if (!computeLimits(INSTANCE(GetPhysicalDeviceProperties2), candidate, p)) continue;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan11Features v11{};
        v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        v11.pNext = &v12;
        VkPhysicalDeviceFeatures2 caps{};
        caps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        caps.pNext = &v11;
        INSTANCE(GetPhysicalDeviceFeatures2)(candidate, &caps);
        if (!(caps.features.shaderFloat64 && caps.features.shaderInt16 && v11.storageBuffer16BitAccess &&
              v12.bufferDeviceAddress && v12.storageBuffer8BitAccess && v12.shaderInt8 &&
              v12.scalarBlockLayout && v12.shaderSubgroupExtendedTypes)) continue;
        int rank = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 :
                   p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 1 : 0;
        if (rank <= best) continue;
        uint32_t n = 0;
        auto queues = INSTANCE(GetPhysicalDeviceQueueFamilyProperties);
        queues(candidate, &n, nullptr);
        std::vector<VkQueueFamilyProperties> props(n);
        queues(candidate, &n, props.data());
        for (uint32_t i = 0; i < n; ++i) {
            if (!(props[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            physical = candidate;
            properties = p;
            family = i;
            best = rank;
            if (!(props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;
        }
    }
    if (!physical)
        throw HostUnavailable("Vulkan 1.2 compute with FP64, buffer addresses, 8/16-bit storage, "
                              "subgroup arithmetic, shuffle, ballot and 256 threads required");

    const auto extensions = INSTANCE(EnumerateDeviceExtensionProperties);
    check(extensions(physical, nullptr, &count, nullptr), "device extensions");
    std::vector<VkExtensionProperties> ext(count);
    check(extensions(physical, nullptr, &count, ext.data()), "device extensions");
    const char *host = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    hostImport = std::any_of(ext.begin(), ext.end(), [&](const auto &e) {
        return std::strcmp(e.extensionName, host) == 0;
    });
    // Two separate copy queues let a later upload overlap an earlier
    // download. A single DMA queue would wait behind its own readback.
    auto families = INSTANCE(GetPhysicalDeviceQueueFamilyProperties);
    families(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    families(physical, &count, props.data());
    for (uint32_t i = 0; i < count; ++i) {
        auto flags = props[i].queueFlags;
        if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))
            && props[i].queueCount >= 2) {
            dmaFamily = i;
            break;
        }
    }
    float priority[] = {1, 1};
    VkDeviceQueueCreateInfo q[2]{};
    q[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q[0].queueFamilyIndex = family;
    q[0].queueCount = 1;
    q[0].pQueuePriorities = priority;
    q[1] = q[0];
    q[1].queueFamilyIndex = dmaFamily;
    q[1].queueCount = 2;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v12.bufferDeviceAddress = v12.storageBuffer8BitAccess = v12.shaderInt8 = VK_TRUE;
    v12.scalarBlockLayout = v12.shaderSubgroupExtendedTypes = VK_TRUE;
    VkPhysicalDeviceVulkan11Features v11{};
    v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v11.pNext = &v12;
    v11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures features{};
    features.shaderInt16 = features.shaderFloat64 = VK_TRUE;
    VkDeviceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.pNext = &v11;
    info.pEnabledFeatures = &features;
    info.queueCreateInfoCount = dmaFamily == VK_QUEUE_FAMILY_IGNORED ? 1 : 2;
    info.pQueueCreateInfos = q;
    info.enabledExtensionCount = hostImport ? 1 : 0;
    info.ppEnabledExtensionNames = &host;
    check(INSTANCE(CreateDevice)(physical, &info, nullptr, &device), "vkCreateDevice");
    auto getDeviceProc = INSTANCE(GetDeviceProcAddr);
    destroyDevice = DEVICE(DestroyDevice);
    DEVICE(GetDeviceQueue)(device, family, 0, &queue);
    if (dmaFamily != VK_QUEUE_FAMILY_IGNORED) {
        DEVICE(GetDeviceQueue)(device, dmaFamily, 0, &uploadQueue);
        DEVICE(GetDeviceQueue)(device, dmaFamily, 1, &downloadQueue);
    }
}

void Device::init(VSCore *owner, const VSAPI *api, bool resident) {
    core = owner;
#ifdef LGCR_GPU_IO
    if (resident) {
        vs = api->getVulkanAPI();
        if (!vs) throw std::runtime_error("core has no Vulkan API");
        char error[512]{};
        VSVulkanCoreHandles handles{};
        if (vs->getVulkanHandles(core, &handles, error, sizeof(error)))
            throw std::runtime_error(error);
        instance = handles.instance;
        physical = handles.physicalDevice;
        device = handles.device;
        family = handles.computeQueueFamily;
        load = handles.getInstanceProcAddr;
        VkPhysicalDeviceFeatures features{};
        INSTANCE(GetPhysicalDeviceFeatures)(physical, &features);
        if (!features.shaderFloat64 ||
            !computeLimits(INSTANCE(GetPhysicalDeviceProperties2), physical, properties))
            throw std::runtime_error("Vulkan compute needs FP64, subgroup arithmetic, shuffle, ballot and 256 threads");
    } else
#else
    (void)api;
    (void)resident;
#endif
        openHost();
    auto getDeviceProc = INSTANCE(GetDeviceProcAddr);
#define LOAD(name) name = DEVICE(name);
    LGCR_VK_CALLS(LOAD)
#undef LOAD
    INSTANCE(GetPhysicalDeviceMemoryProperties)(physical, &memory);
    uint32_t n = 0;
    auto queues = INSTANCE(GetPhysicalDeviceQueueFamilyProperties);
    queues(physical, &n, nullptr);
    std::vector<VkQueueFamilyProperties> families(n);
    queues(physical, &n, families.data());
    timestampBits = families.at(family).timestampValidBits;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    check(CreatePipelineLayout(device, &info, nullptr, &layout), "vkCreatePipelineLayout");
}

VkPipeline Device::pipeline(const char *name, int bits, int option) {
    std::lock_guard lock(pipelineMutex);
    auto key = std::make_tuple(std::string(name), bits, option);
    const auto found = pipelines.find(key);
    if (found != pipelines.end()) return found->second;
    auto shader = std::find_if(std::begin(shaders), std::end(shaders), [&](const Shader &s) {
        return !std::strcmp(s.name, name);
    });
    if (shader == std::end(shaders)) throw std::runtime_error(std::string("missing Vulkan shader ") + name);
    VkShaderModuleCreateInfo code{};
    code.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    code.pCode = shader->words;
    code.codeSize = shader->bytes;
    VkShaderModule module{};
    check(CreateShaderModule(device, &code, nullptr, &module), "vkCreateShaderModule");
    const int data[] = {bits, option};
    const VkSpecializationMapEntry map[] = {{0, 0, 4}, {1, 4, 4}};
    VkSpecializationInfo specialization{option == -1 ? 1u : 2u, map, sizeof(data), data};
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.layout = layout;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    if (bits || option != -1) info.stage.pSpecializationInfo = &specialization;
    VkPipeline result{};
    auto status = CreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &result);
    DestroyShaderModule(device, module, nullptr);
    check(status, name);
    pipelines.emplace(std::move(key), result);
    return result;
}

Buffer::~Buffer() {
    if (!owner) return;
#ifdef LGCR_GPU_IO
    if (pooled) {
        owner->vs->destroyGPUBuffer(pooled);
        return;
    }
#endif
    if (mapped) owner->UnmapMemory(owner->device, memory);
    if (buffer) owner->DestroyBuffer(owner->device, buffer, nullptr);
    if (memory) owner->FreeMemory(owner->device, memory, nullptr);
}

void Buffer::allocate(Device &dev, VkDeviceSize bytes, Memory kind) {
    if (size >= bytes) return;
    if (owner) throw std::runtime_error("cannot resize an active GPU allocation");

    // Slots survive a failed frame. Let a temporary own each successful
    // allocation until the entire buffer is ready for the next submission.
    Buffer next;
    next.acquire(dev, bytes, kind);
    std::swap(owner, next.owner);
    std::swap(buffer, next.buffer);
    std::swap(memory, next.memory);
    std::swap(address, next.address);
    std::swap(size, next.size);
    std::swap(mapped, next.mapped);
#ifdef LGCR_GPU_IO
    std::swap(pooled, next.pooled);
#endif
}

void Buffer::acquire(Device &dev, VkDeviceSize bytes, Memory kind) {
    const bool host = kind == Memory::Staging || kind == Memory::Table;
    const bool cached = kind == Memory::Staging;
    owner = &dev;
    const VkMemoryPropertyFlags required = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags preferred = !host ? 0 : cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT :
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
#ifdef LGCR_GPU_IO
    if (dev.vs) {
        VSVulkanBufferInfo info{};
        char error[512]{};
        pooled = dev.vs->createGPUBuffer(dev.core, bytes, usage, required, preferred, &info, error, sizeof(error));
        if (!pooled) throw std::runtime_error(error);
        if (!info.buffer || !info.address || (host && !info.mapped))
            throw std::runtime_error("invalid Vulkan buffer returned by the core");
        buffer = info.buffer;
        mapped = info.mapped;
        address = info.address;
        size = bytes;
        return;
    }
#endif
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = usage;
    const uint32_t families[] = {dev.family, dev.dmaFamily};
    if (kind == Memory::Frame && dev.dmaFamily != VK_QUEUE_FAMILY_IGNORED) {
        info.sharingMode = VK_SHARING_MODE_CONCURRENT;
        info.queueFamilyIndexCount = 2;
        info.pQueueFamilyIndices = families;
    }
    // Vulkan output handles may be undefined on error. Only retain valid
    // handles for destruction if a later step fails.
    VkBuffer created{};
    check(dev.CreateBuffer(dev.device, &info, nullptr, &created), "vkCreateBuffer");
    buffer = created;
    VkMemoryRequirements request{};
    dev.GetBufferMemoryRequirements(dev.device, buffer, &request);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < dev.memory.memoryTypeCount; ++i) {
        auto flags = dev.memory.memoryTypes[i].propertyFlags;
        if (!(request.memoryTypeBits & (1u << i)) || (flags & required) != required) continue;
        if (type == UINT32_MAX) type = i;
        if ((flags & preferred) == preferred) {
            type = i;
            break;
        }
    }
    if (type == UINT32_MAX) throw std::runtime_error("no suitable Vulkan memory type");
    const uint32_t fallback = type;
    bool cpuVisible = false;
    if (kind == Memory::Frame) {
        // Prefer a CPU mapping of the regular VRAM heap (e.g. Resizable
        // BAR). A separate, small host-visible aperture must not become
        // the backing store for the whole temporal cache.
        const auto heap = dev.memory.memoryTypes[type].heapIndex;
        const auto visible = required | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < dev.memory.memoryTypeCount; ++i) {
            auto mem = dev.memory.memoryTypes[i];
            if (mem.heapIndex != heap || !(request.memoryTypeBits & (1u << i))) continue;
            if ((mem.propertyFlags & visible) == visible) {
                type = i;
                cpuVisible = true;
                break;
            }
        }
    }
    VkMemoryAllocateFlagsInfo flags{};
    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.pNext = &flags;
    alloc.allocationSize = request.size;
    alloc.memoryTypeIndex = type;
    VkDeviceMemory allocated{};
    auto result = dev.AllocateMemory(dev.device, &alloc, nullptr, &allocated);
    if (result != VK_SUCCESS && type != fallback) {
        cpuVisible = false;
        alloc.memoryTypeIndex = fallback;
        result = dev.AllocateMemory(dev.device, &alloc, nullptr, &allocated);
    }
    check(result, "vkAllocateMemory");
    memory = allocated;
    check(dev.BindBufferMemory(dev.device, buffer, memory, 0), "vkBindBufferMemory");
    if (host || cpuVisible) {
        void *ptr{};
        const auto status = dev.MapMemory(dev.device, memory, 0, bytes, 0, &ptr);
        if (host) check(status, "vkMapMemory");
        if (status == VK_SUCCESS) mapped = ptr;
    }
    VkBufferDeviceAddressInfo addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    addressInfo.buffer = buffer;
    address = dev.GetBufferDeviceAddress(dev.device, &addressInfo);
    if (!address) throw std::runtime_error("missing Vulkan buffer address");
    size = bytes;
}

} // namespace lgcr::vk
