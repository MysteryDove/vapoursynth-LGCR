#pragma once

#include <VapourSynth4.h>
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>
#ifdef LGCR_GPU_IO
#include <VSVulkan4.h>
#endif

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace lgcr::vk {

// Only host device discovery may fall back to the CPU. Failures after
// device selection and failures on core-owned frames must reach the caller.
struct HostUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(VkResult result, const char *operation);

// Load through the owning instance. R81 can use a different Vulkan loader
// from the application and owns the device and the compute queue.
#define LGCR_VK_CALLS(X) \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) \
    X(AllocateMemory) X(BindBufferMemory) X(MapMemory) X(UnmapMemory) \
    X(FreeMemory) X(GetBufferDeviceAddress) X(CreatePipelineLayout) X(DestroyPipelineLayout) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateComputePipelines) X(DestroyPipeline) \
    X(CreateCommandPool) X(DestroyCommandPool) X(ResetCommandPool) X(AllocateCommandBuffers) \
    X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline) X(CmdPushConstants) \
    X(CmdDispatch) X(CmdCopyBuffer) X(CmdPipelineBarrier) X(CmdFillBuffer) X(CmdUpdateBuffer) \
    X(DeviceWaitIdle) X(CreateSemaphore) X(DestroySemaphore) X(CreateFence) X(DestroyFence) X(ResetFences) X(WaitForFences) X(QueueSubmit) \
    X(CreateQueryPool) X(DestroyQueryPool) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(GetQueryPoolResults)

struct Device {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{}, uploadQueue{}, downloadQueue{};
    uint32_t dmaFamily = VK_QUEUE_FAMILY_IGNORED;
    uint32_t family = 0;
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceProperties properties{};
    uint32_t timestampBits = 0;
    bool hostImport = false;
    PFN_vkGetInstanceProcAddr load{};
    VkPipelineLayout layout{};
    std::mutex queueMutex;
    VSCore *core{};
#ifdef LGCR_GPU_IO
    const VSVULKANAPI *vs{};
#endif
#define LGCR_VK_PROC(name) PFN_vk##name name{};
    LGCR_VK_CALLS(LGCR_VK_PROC)
#undef LGCR_VK_PROC

    Device() = default;
    Device(const Device &) = delete;
    ~Device();
    static std::shared_ptr<Device> create(VSCore *core, const VSAPI *api, bool resident);
    VkPipeline pipeline(const char *name, int bits, int option);

  private:
    void init(VSCore *core, const VSAPI *api, bool resident);
    void openHost();
    void *library{};
    PFN_vkDestroyInstance destroyInstance{};
    PFN_vkDestroyDevice destroyDevice{};
    std::mutex pipelineMutex;
    std::map<std::tuple<std::string, int, int>, VkPipeline> pipelines;
};

enum class Memory { Scratch, Frame, Table, Staging };

struct Buffer {
    Device *owner{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceAddress address{};
    VkDeviceSize size{};
    void *mapped{};
#ifdef LGCR_GPU_IO
    VSGPUBuffer *pooled{};
#endif
    Buffer() = default;
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer();
    // Allocations have a fixed capacity and follow the filter or slot lifetime.
    void allocate(Device &dev, VkDeviceSize bytes, Memory type = Memory::Scratch);

  private:
    void acquire(Device &dev, VkDeviceSize bytes, Memory kind);
};

constexpr uint32_t compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr uint32_t transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;

// The same recording path targets a private command buffer on host inputs
// or a core-managed execution context on native Vulkan frames.
struct Slot {
    Device *owner{};
    VkCommandPool pool{}, dmaPool{};
    VkCommandBuffer cmd{}, dma[2]{};
    VkSemaphore uploaded{}, processed{};
    VkFence done{};
    VkQueryPool queries{};
    Slot() = default;
    Slot(const Slot &) = delete;
    ~Slot();
    void prepare(Device &dev, bool host, bool profile);
    void resetSemaphores();
};

struct Submission {
    Device &dev;
    Slot &slot;
    VkCommandBuffer cmd{}, upload{}, download{};
#ifdef LGCR_GPU_IO
    VSGPUExecPool *pool{};
    VSGPUExecContext *context{};
#endif
    std::vector<const char *> marks;
    bool timing;
    Submission(Device &dev, Slot &slot, bool profile);
    Submission(const Submission &) = delete;
    ~Submission();
    void beginHost();
#ifdef LGCR_GPU_IO
    void beginResident(VSGPUExecPool *exec);
#endif
    void stamp(const char *name);
    void barrier(uint32_t src = compute, uint32_t dst = compute);
    void copy(VkCommandBuffer commands, VkBuffer src, VkBuffer dst, VkDeviceSize bytes,
              VkDeviceSize from = 0, VkDeviceSize to = 0);
    void dispatch(const char *name, const void *params, uint32_t size, uint32_t x,
                  uint32_t y, uint32_t z = 1, int bits = 0, int option = -1);
    void submit(bool waitResident = false);
    void wait();
    void writeProfile(VSMap *props, const VSAPI *api);
};

} // namespace lgcr::vk
