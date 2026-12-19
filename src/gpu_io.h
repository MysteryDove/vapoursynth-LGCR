#pragma once

#include "temporal.h"
#include <condition_variable>
#include <cstdlib>
#include <cstring>

namespace lgcr {

// Only the new U/V planes have a new producer. Native Vulkan frames and
// host frames can both retain the source Y and its synchronization state.
inline VSFrame *newChromaFrame(const VSVideoInfo &vi, const VSFrame *src, VSCore *core, const VSAPI *api) {
    const VSFrame *planes[] = {src, nullptr, nullptr};
    const int ids[3]{};
    return api->newVideoFrame2(&vi.format, vi.width, vi.height, planes, ids, src, core);
}

// Keep the existing synchronous diagnostic path for both resident backends.
inline bool gpuAsyncEnabled() {
    static const bool enabled = [] {
        const char *mode = std::getenv("LGCR_GPU_ASYNC");
        return !mode || std::strcmp(mode, "0") != 0;
    }();
    return enabled;
}

// Host filters hold their slot through the final DMA fence. Sharing a
// reconstructed neighbor is safe until the last reader releases its lease.
// CUDA protects construction per entry, Vulkan serializes queue submission.
template<class Storage>
class GpuFramePool {
    struct Entry : Storage {
        int n = -1, users = 0;
        uint64_t age = 0;
        bool ready = false;
    };
    std::mutex mutex;
    std::condition_variable available;
    std::vector<Entry> cache;
    uint64_t age = 0;

  public:
    static constexpr unsigned slots = 3;
    explicit GpuFramePool(const LGCRData &d, bool temporal)
        : cache(d.resident ? 0 : temporal ? std::min(2 * d.trad + 5, d.viOut.numFrames) : slots) {}

    struct Lease {
        GpuFramePool &state;
        int slot = 0;
        Entry *entries[TemporalWindow::maxRefs + 1]{};
        const int count;

        Lease(GpuFramePool &s, int n, const TemporalWindow *window)
            : state(s), count(window ? 1 + int(window->frames.size()) : 0) {
            auto key = [&](int i) { return i ? n + window->frames[i - 1].offset : n; };
            std::unique_lock lock(s.mutex);
            // Reserve the entire window atomically. A seek cannot deadlock
            // two callers that each need a tap still held by the other.
            s.available.wait(lock, [&] {
                if (!s.freeSlots) return false;
                int extra = 0;
                for (const auto &entry : s.cache) {
                    if (!entry.users) continue;
                    int i = 0;
                    while (i < count && key(i) != entry.n) ++i;
                    extra += i == count;
                }
                return extra + count <= int(s.cache.size());
            });
            while (!(s.freeSlots & (1u << slot))) ++slot;
            s.freeSlots &= ~(1u << slot);
            if (!window) {
                // Recon needs only one private image per in-flight request.
                entries[0] = &s.cache[slot];
                entries[0]->ready = false;
                return;
            }
            // Pin hits first so a miss cannot evict a later tap in this job.
            for (int i = 0; i < count; ++i) {
                for (auto &e : s.cache) {
                    if (e.n != key(i)) continue;
                    entries[i] = &e;
                    ++e.users;
                    break;
                }
            }
            for (int i = 0; i < count; ++i) {
                auto *&e = entries[i];
                if (!e) {
                    for (auto &candidate : s.cache)
                        if (!candidate.users && (!e || candidate.age < e->age)) e = &candidate;
                    e->users = 1;
                    e->n = key(i);
                    e->ready = false;
                }
                e->age = ++s.age;
            }
        }
        Lease(const Lease &) = delete;
        ~Lease() {
            {
                std::lock_guard lock(state.mutex);
                for (int i = 0; i < count; ++i) --entries[i]->users;
                state.freeSlots |= 1u << slot;
            }
            state.available.notify_all();
        }
    };

  private:
    unsigned freeSlots = (1u << slots) - 1;
};

} // namespace lgcr
