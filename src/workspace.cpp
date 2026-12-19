#include "lgcr.h"

#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace lgcr {

namespace {

size_t physicalMemoryQuarter() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status))
        return 0;
    const uint64_t bytes = static_cast<uint64_t>(status.ullTotalPhys);
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long pageSize = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || pageSize <= 0)
        return 0;
    const uint64_t bytes = uint64_t(pages) * uint64_t(pageSize);
#endif
    constexpr uint64_t fourGiB = uint64_t{4} << 30;
    return static_cast<size_t>(std::min<uint64_t>(
        std::min(bytes / 4, fourGiB), std::numeric_limits<size_t>::max()));
}

} // namespace

std::shared_ptr<FrameWorkspacePool> makeFrameWorkspacePool() {
    return std::make_shared<FrameWorkspacePool>(physicalMemoryQuarter());
}

Plane FrameScratchAllocator::acquire(int width, int height) {
    const size_t required = size_t(width) * height;
    size_t sizeClass = 1;
    while (sizeClass < required)
        sizeClass <<= 1;
    Plane::Storage storage;
    auto found = idle_.find(sizeClass);
    if (found != idle_.end() && !found->second.empty()) {
        storage = std::move(found->second.back());
        found->second.pop_back();
        retainedBytes_ -= storage.capacity() * sizeof(float);
        if (found->second.empty())
            idle_.erase(found);
    } else {
        storage.reserve(sizeClass);
    }
    return Plane(std::move(storage), width, height, this, &recycleThunk);
}

void FrameScratchAllocator::recycle(Plane::Storage &&storage) {
    const size_t capacity = storage.capacity();
    storage.clear();
    retainedBytes_ += capacity * sizeof(float);
    idle_[capacity].push_back(std::move(storage));
}

bool FrameScratchAllocator::releaseLargest() {
    if (idle_.empty())
        return false;
    auto largest = std::prev(idle_.end());
    Plane::Storage storage = std::move(largest->second.back());
    largest->second.pop_back();
    retainedBytes_ -= storage.capacity() * sizeof(float);
    if (largest->second.empty())
        idle_.erase(largest);
    return true;
}

FrameWorkspacePool::FrameWorkspacePool(size_t idleBudgetBytes)
    : idleBudgetBytes_(idleBudgetBytes) {}

FrameWorkspaceLease FrameWorkspacePool::acquire(int workerCount) {
    std::unique_ptr<FrameWorkspace> workspace;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        workerLimit_ = std::max(1, workerCount);
        if (int(idle_.size()) > workerLimit_) {
            const auto keep = idle_.end() - workerLimit_;
            for (auto it = idle_.begin(); it != keep; ++it)
                idleBytes_ -= (*it)->retainedBytes();
            idle_.erase(idle_.begin(), keep);
        }
        if (!idle_.empty()) {
            workspace = std::move(idle_.back());
            idle_.pop_back();
            idleBytes_ -= workspace->retainedBytes();
        }
    }
    if (!workspace)
        workspace = std::make_unique<FrameWorkspace>();
    return FrameWorkspaceLease(shared_from_this(), std::move(workspace));
}

void FrameWorkspacePool::release(std::unique_ptr<FrameWorkspace> workspace) {
    if (!workspace)
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (idleBytes_ >= idleBudgetBytes_)
        return;

    // A host can configure many more workers than it has frames in flight.
    // Share the budget and allow late returns after a worker limit reduction
    // to replace a smaller workspace if they fit.
    const bool full = int(idle_.size()) >= workerLimit_;
    const size_t replaced = full ? idle_.front()->retainedBytes() : 0;
    const size_t available = idleBudgetBytes_ - idleBytes_ + replaced;
    workspace->trimTo(available);
    const size_t bytes = workspace->retainedBytes();
    if (bytes <= replaced || bytes > available)
        return;
    if (full)
        idle_.erase(idle_.begin());

    // Keep the largest workspace at the back so a trimmed return cannot
    // force repeated allocations on subsequent serial requests.
    const auto pos = std::upper_bound(
        idle_.begin(), idle_.end(), bytes, [](size_t value, const auto &entry) {
            return value < entry->retainedBytes();
        });
    idle_.insert(pos, std::move(workspace));
    idleBytes_ += bytes - replaced;
}

FrameWorkspaceLease::~FrameWorkspaceLease() {
    if (pool_ && workspace_)
        pool_->release(std::move(workspace_));
}

} // namespace lgcr
