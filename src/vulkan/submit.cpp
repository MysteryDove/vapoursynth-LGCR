#include "runtime.h"
#include <array>
#include <stdexcept>

namespace lgcr::vk {

constexpr uint32_t queryCount = 640; // Includes a cold 17-frame temporal window.

Slot::~Slot() {
    if (!owner) return;
    resetSemaphores();
    if (dmaPool) owner->DestroyCommandPool(owner->device, dmaPool, nullptr);
    if (queries) owner->DestroyQueryPool(owner->device, queries, nullptr);
    if (pool) owner->DestroyCommandPool(owner->device, pool, nullptr);
    if (done) owner->DestroyFence(owner->device, done, nullptr);
}

void Slot::resetSemaphores() {
    if (uploaded) owner->DestroySemaphore(owner->device, uploaded, nullptr);
    if (processed) owner->DestroySemaphore(owner->device, processed, nullptr);
    uploaded = processed = VK_NULL_HANDLE;
}

void Slot::prepare(Device &dev, bool host, bool profile) {
    owner = &dev;
    auto commands = [&](uint32_t family, VkCommandPool &p, VkCommandBuffer *buffers, uint32_t count) {
        if (!p) {
            VkCommandPoolCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            ci.queueFamilyIndex = family;
            check(dev.CreateCommandPool(dev.device, &ci, nullptr, &p), "create command pool");
        }
        if (*buffers) return;
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = p;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = count;
        check(dev.AllocateCommandBuffers(dev.device, &alloc, buffers), "allocate commands");
    };
    if (host) commands(dev.family, pool, &cmd, 1);
    // Profiling uses a single queue so adjacent timestamps measure only
    // their named stage, never another queue's backlog.
    if (host && !profile && dev.uploadQueue) {
        commands(dev.dmaFamily, dmaPool, dma, 2);
        VkSemaphoreCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto *s : {&uploaded, &processed})
            if (!*s) check(dev.CreateSemaphore(dev.device, &info, nullptr, s), "create DMA semaphore");
    }
    if (host && !done) {
        VkFenceCreateInfo fence{};
        fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        check(dev.CreateFence(dev.device, &fence, nullptr, &done), "create fence");
    }
    if (profile && !queries && dev.timestampBits) {
        VkQueryPoolCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = queryCount;
        check(dev.CreateQueryPool(dev.device, &qi, nullptr, &queries), "create timestamp queries");
    }
}

Submission::Submission(Device &d, Slot &s, bool profile)
    : dev(d), slot(s), timing(profile && d.timestampBits) {}

Submission::~Submission() {
#ifdef LGCR_GPU_IO
    if (context) dev.vs->gpuExecAbandon(context);
#endif
}

void Submission::beginHost() {
    cmd = slot.cmd;
    check(dev.ResetCommandPool(dev.device, slot.pool, 0), "reset commands");
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(dev.BeginCommandBuffer(cmd, &info), "begin commands");
    upload = download = cmd;
    if (slot.dmaPool) {
        check(dev.ResetCommandPool(dev.device, slot.dmaPool, 0), "reset DMA commands");
        upload = slot.dma[0];
        download = slot.dma[1];
        check(dev.BeginCommandBuffer(upload, &info), "begin upload");
        check(dev.BeginCommandBuffer(download, &info), "begin download");
    }
    stamp("start");
}

#ifdef LGCR_GPU_IO
void Submission::beginResident(VSGPUExecPool *exec) {
    char error[512]{};
    pool = exec;
    context = dev.vs->gpuExecAcquire(pool, error, sizeof(error));
    if (!context) throw std::runtime_error(error);
    cmd = dev.vs->gpuExecCommandBuffer(context);
    stamp("start");
}
#endif

void Submission::stamp(const char *name) {
    if (!timing || marks.size() == queryCount) return;
    if (marks.empty()) dev.CmdResetQueryPool(cmd, slot.queries, 0, queryCount);
    dev.CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.queries, uint32_t(marks.size()));
    marks.push_back(name);
}

void Submission::barrier(uint32_t src, uint32_t dst) {
    VkMemoryBarrier memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    if (src & compute) memory.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    if (src & transfer) memory.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    if (dst & compute) memory.dstAccessMask |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (dst & transfer) memory.dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (dst & VK_PIPELINE_STAGE_HOST_BIT) memory.dstAccessMask |= VK_ACCESS_HOST_READ_BIT;
    auto cb = dst == VK_PIPELINE_STAGE_HOST_BIT ? download : cmd;
    dev.CmdPipelineBarrier(cb, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

void Submission::copy(VkCommandBuffer commands, VkBuffer src, VkBuffer dst, VkDeviceSize bytes,
                      VkDeviceSize from, VkDeviceSize to) {
    VkBufferCopy region{from, to, bytes};
    dev.CmdCopyBuffer(commands, src, dst, 1, &region);
}

void Submission::dispatch(const char *name, const void *params, uint32_t size,
                          uint32_t x, uint32_t y, uint32_t z, int bits, int option) {
    auto pipeline = dev.pipeline(name, bits, option);
    dev.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    dev.CmdPushConstants(cmd, dev.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, params);
    dev.CmdDispatch(cmd, x, y, z);
    stamp(name);
}

void Submission::submit([[maybe_unused]] bool waitResident) {
#ifdef LGCR_GPU_IO
    if (context) {
        char error[512]{};
        uint64_t done = 0;
        auto *recorded = context;
        context = nullptr; // gpuExecSubmit consumes the context even on failure.
        if (dev.vs->gpuExecSubmit(recorded, &done, error, sizeof(error)))
            throw std::runtime_error(error);
        if (waitResident && dev.vs->gpuExecWaitValue(pool, done, error, sizeof(error)) != gdDrained)
            throw std::runtime_error(error);
        return;
    }
#endif
    barrier(transfer, VK_PIPELINE_STAGE_HOST_BIT);
    check(dev.EndCommandBuffer(cmd), "end commands");
    if (slot.dmaPool) {
        check(dev.EndCommandBuffer(upload), "end upload");
        check(dev.EndCommandBuffer(download), "end download");
    }
    check(dev.ResetFences(dev.device, 1, &slot.done), "reset fence");
    auto send = [&](VkQueue queue, VkCommandBuffer cb, VkSemaphore wait, VkSemaphore signal) {
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cb;
        info.waitSemaphoreCount = wait ? 1 : 0;
        info.pWaitSemaphores = &wait;
        info.pWaitDstStageMask = &stage;
        info.signalSemaphoreCount = signal ? 1 : 0;
        info.pSignalSemaphores = &signal;
        return dev.QueueSubmit(queue, 1, &info, signal ? VK_NULL_HANDLE : slot.done);
    };
    std::lock_guard guard(dev.queueMutex);
    if (!slot.dmaPool) {
        check(send(dev.queue, cmd, {}, {}), "submit frame");
        return;
    }
    // The final fence covers all three queues. Keep the slot and the
    // entire temporal window alive until both semaphore waits complete.
    check(send(dev.uploadQueue, upload, {}, slot.uploaded), "submit upload");
    auto result = send(dev.queue, cmd, slot.uploaded, slot.processed);
    if (result == VK_SUCCESS) result = send(dev.downloadQueue, download, slot.processed, {});
    if (result != VK_SUCCESS) {
        dev.DeviceWaitIdle(dev.device);
        slot.resetSemaphores();
        check(result, "submit frame or download");
    }
}

void Submission::wait() {
    auto result = dev.WaitForFences(dev.device, 1, &slot.done, VK_TRUE, UINT64_MAX);
    if (result == VK_SUCCESS) return;
    // A host allocation error need not stop an already submitted DMA.
    // Drain the device before the caller releases Classic pages or a slot.
    if (result != VK_ERROR_DEVICE_LOST) {
        std::lock_guard lock(dev.queueMutex);
        dev.DeviceWaitIdle(dev.device);
    }
    check(result, "Vulkan frame completion");
}

void Submission::writeProfile(VSMap *props, const VSAPI *api) {
    if (!timing || marks.empty()) return;
    std::array<uint64_t, queryCount> times;
    check(dev.GetQueryPoolResults(dev.device, slot.queries, 0, uint32_t(marks.size()), sizeof(times),
                                  times.data(), sizeof(times[0]), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "read timestamp queries");
    const uint64_t mask = UINT64_MAX >> (64 - dev.timestampBits);
    std::map<std::string, double> elapsed;
    for (size_t i = 1; i < marks.size(); ++i) {
        const double us = ((times[i] - times[i - 1]) & mask) * (dev.properties.limits.timestampPeriod * .001);
        elapsed[marks[i]] += us;
    }
    for (auto &[name, us] : elapsed) {
        std::string key = "_LGCR_vk_" + name + "_us";
        api->mapSetFloat(props, key.c_str(), us, maReplace);
    }
}

} // namespace lgcr::vk
