#pragma once

#include <VapourSynth4.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <utility>

namespace lgcr {

// Classic owns the host pages. Registrations belong to their device, while
// CUDA and Vulkan share one page budget per VS core.
enum class PinResult { Ready, Foreign, Failed, Capped };

class FrameMemoryBase {
  protected:
    // VSFrameMemory.h v1 ABI, independent of VSAPI's minor version.
    using Hook = void(VS_CC *)(void *, void *, size_t);
    struct Memory {
        int version;
        size_t pageSize;
        int(VS_CC *getPlaneBlock)(const VSFrame *, int, void **, size_t *) VS_NOEXCEPT;
        int(VS_CC *addReleaseHook)(VSCore *, Hook, void *) VS_NOEXCEPT;
        void(VS_CC *removeReleaseHook)(VSCore *, int) VS_NOEXCEPT;
    };

    static bool enabled(const char *name) {
        const char *value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    }

    static unsigned option(const char *name, unsigned fallback) {
        const char *value = std::getenv(name);
        if (!value) return fallback;
        unsigned n = 0;
        const char *end = value + std::strlen(value);
        auto result = std::from_chars(value, end, n);
        return result.ec == std::errc{} && result.ptr == end ? n : fallback;
    }

    static const Memory *probe(const VSAPI *api) {
        // Python can load the core locally. Query the module owning this
        // function table, even if another core is globally visible.
        using Lookup = const Memory *(VS_CC *)(int)VS_NOEXCEPT;
#ifdef _WIN32
        HMODULE module = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(api->getAPIVersion), &module))
            return nullptr;
        const auto symbol = GetProcAddress(module, "getVSFrameMemoryAPI");
        auto lookup = reinterpret_cast<Lookup>(reinterpret_cast<void (*)()>(symbol));
        const Memory *m = lookup ? lookup(1) : nullptr;
#else
        Dl_info origin{};
        if (!dladdr(reinterpret_cast<const void *>(api->getAPIVersion), &origin) || !origin.dli_fname)
            return nullptr;
        void *module = dlopen(origin.dli_fname, RTLD_NOLOAD | RTLD_LAZY);
        if (!module) return nullptr;
        auto lookup = reinterpret_cast<Lookup>(dlsym(module, "getVSFrameMemoryAPI"));
        const Memory *m = lookup ? lookup(1) : nullptr;
        dlclose(module);
#endif
        return m && m->version == 1 && m->pageSize && m->getPlaneBlock && m->addReleaseHook &&
                       m->removeReleaseHook
                   ? m
                   : nullptr;
    }

    struct Budget {
        size_t limit = 0;
        std::atomic<size_t> used{0};
        int pools = 0;

        // Charge pending imports too, without serializing the driver calls.
        bool reserve(size_t size) {
            size_t n = used.load(std::memory_order_relaxed);
            do {
                if (size > limit - n) return false;
            } while (!used.compare_exchange_weak(n, n + size, std::memory_order_relaxed));
            return true;
        }

        void refund(size_t size) { used.fetch_sub(size, std::memory_order_relaxed); }
    };

    struct Registry {
        std::mutex mutex;
        std::map<VSCore *, Budget> budgets;
    };
    static Registry &registry() {
        static auto *r = new Registry;
        return *r;
    }
};

// Backend is copied into the pool. A release hook must remain valid after
// the first filter detaches if another filter still uses the same device.
template <class Backend>
class FrameMemory : private FrameMemoryBase {
    using Registration = typename Backend::Registration;
    using Key = std::pair<uintptr_t, uintptr_t>;

    struct Pool {
        enum class State { Seen, Registering, Pinned, Unavailable };
        struct Block {
            State state = State::Seen;
            Registration registration{};
        };

        Backend backend{};
        Budget *budget = nullptr;
        using Clock = std::chrono::steady_clock;
        const bool stats = enabled("LGCR_CLASSIC_STATS");
        std::mutex mutex;
        std::map<void *, Block> blocks;
        const Memory *memory = nullptr;
        VSCore *core = nullptr;
        int hook = 0, users = 0;
        size_t bytes = 0, peak = 0;
        size_t pinned = 0, hits = 0, failed = 0, capped = 0, released = 0;
        size_t deferred = 0, busy = 0, foreign = 0, unpinErrors = 0;
        size_t frames = 0, inputs = 0, outputs = 0, full = 0, cacheOnly = 0;
        double registerMs = 0, unregisterMs = 0;

        void unpin(void *base, Registration registration) {
            auto start = stats ? Clock::now() : Clock::time_point{};
            if (!backend.unpin(base, registration)) ++unpinErrors;
            if (stats)
                unregisterMs += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        static void VS_CC release(void *user, void *base, size_t size) noexcept {
            auto &pool = *static_cast<Pool *>(user);
            std::lock_guard<std::mutex> lock(pool.mutex);
            auto it = pool.blocks.find(base);
            if (it == pool.blocks.end()) return;
            if (it->second.state == State::Pinned) {
                pool.unpin(base, it->second.registration);
                pool.budget->refund(size);
                pool.bytes -= size;
                ++pool.released;
            }
            pool.blocks.erase(it);
        }

        Registration visit(const VSFrame *frame, int plane, const void *ptr, size_t length,
                           size_t *offset) {
            void *base = nullptr;
            size_t size = 0;
            if (!memory->getPlaneBlock(frame, plane, &base, &size) || !base || !size) return {};
            const auto start = reinterpret_cast<uintptr_t>(base);
            if (start % memory->pageSize || size % memory->pageSize) return {};
            if (offset) {
                // A pool block can contain a header and guard bytes. Only
                // expose the caller's plane range to the copy command.
                const auto address = reinterpret_cast<uintptr_t>(ptr);
                if (!ptr || !length || address < start || length > size || address - start > size - length)
                    return {};
                *offset = address - start;
            }

            std::unique_lock<std::mutex> lock(mutex);
            auto [it, first] = blocks.try_emplace(base);
            if (first) {
                ++deferred; // Register a block only after observing reuse.
                return {};
            }
            Block &block = it->second;
            if (block.state == State::Pinned) {
                ++hits;
                return block.registration;
            }
            if (block.state != State::Seen) {
                if (block.state == State::Registering) ++busy;
                return {};
            }
            if (!budget->reserve(size)) {
                ++capped;
                return {};
            }

            // A live VS frame keeps this block allocated. The map preserves
            // references while unrelated blocks are inserted or released.
            block.state = State::Registering;
            lock.unlock();
            auto begin = stats ? Clock::now() : Clock::time_point{};
            const PinResult result = backend.pin(base, size, block.registration);
            auto end = stats ? Clock::now() : Clock::time_point{};
            lock.lock();
            if (stats) registerMs += std::chrono::duration<double, std::milli>(end - begin).count();
            if (result == PinResult::Ready) {
                block.state = State::Pinned;
                bytes += size;
                peak = std::max(peak, bytes);
                ++pinned;
                return block.registration;
            }
            budget->refund(size);
            block.state = result == PinResult::Capped ? State::Seen : State::Unavailable;
            if (result == PinResult::Foreign)
                ++foreign;
            else if (result == PinResult::Capped)
                ++capped;
            else
                ++failed;
            return {};
        }

        void count(unsigned mask, bool cached) {
            std::lock_guard<std::mutex> lock(mutex);
            ++frames;
            // A fully cached temporal window skips every upload. Its
            // initial all-ones mask carries no evidence of direct input.
            cacheOnly += cached;
            inputs += !cached && (mask & 7u) == 7u;
            outputs += (mask & 24u) == 24u;
            full += !cached && mask == 31u;
        }

        void detach() {
            // Keep the hook installed during cleanup so a concurrent pool
            // shrink cannot free a registered block. Removal waits for hooks.
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (const auto &[base, block] : blocks)
                    if (block.state == State::Pinned) unpin(base, block.registration);
                budget->refund(bytes);
                blocks.clear();
            }
            memory->removeReleaseHook(core, hook);
            if (stats)
                std::fprintf(stderr,
                             "LGCR Classic pinned=%zu hits=%zu failed=%zu capped=%zu "
                             "released=%zu peak_bytes=%zu limit_bytes=%zu deferred=%zu busy=%zu "
                             "foreign=%zu unpin_errors=%zu frames=%zu all_in=%zu all_out=%zu full=%zu "
                             "cache_only=%zu register_ms=%.3f unregister_ms=%.3f\n",
                             pinned, hits, failed, capped, released, peak, budget->limit, deferred, busy, foreign,
                             unpinErrors, frames, inputs, outputs, full, cacheOnly, registerMs, unregisterMs);
        }
    };

    // The common registry mutex protects each backend's device map too.
    static auto &pools() {
        static auto *devices = new std::map<Key, Pool>;
        return *devices;
    }

    std::once_flag init;
    std::atomic<Pool *> pool{nullptr};
    Backend backend;

    Key key(VSCore *core) const { return {reinterpret_cast<uintptr_t>(core), backend.domain()}; }

    void attach(VSCore *core, const VSAPI *api) {
        const char *legacy = std::getenv("LGCR_CLASSIC_IO");
        if (legacy && !std::strcmp(legacy, "0")) return;
        const Memory *m = probe(api);
        if (!m) return;
        VSCoreInfo info{};
        api->getCoreInfo(core, &info);
        if (info.maxFramebufferSize <= 0) return;
        auto &r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        Pool &p = pools()[key(core)];
        if (!p.users) {
            auto &budget = r.budgets[core];
            if (!budget.pools) {
                // A fresh 4K temporal graph can reuse ~670 MiB at 16 bits
                // and twice that at float32. Leave half the VS budget free.
                const uint64_t cap = uint64_t(option("LGCR_CLASSIC_MAX_MB", 1536)) << 20;
                budget.limit = std::min<uint64_t>({uint64_t(info.maxFramebufferSize) / 2, cap,
                                                    std::numeric_limits<size_t>::max()});
            }
            p.backend = backend;
            p.memory = m;
            p.core = core;
            p.budget = &budget;
            p.hook = m->addReleaseHook(core, Pool::release, &p);
            if (p.hook <= 0) {
                pools().erase(key(core));
                if (!budget.pools) r.budgets.erase(core);
                return;
            }
            ++budget.pools;
        }
        ++p.users;
        pool.store(&p);
    }

  public:
    explicit FrameMemory(const Backend &driver = {}) : backend(driver) {}
    FrameMemory(const FrameMemory &) = delete;
    FrameMemory &operator=(const FrameMemory &) = delete;
    ~FrameMemory() {
        Pool *p = pool.load();
        if (!p) return;
        auto &r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        if (--p->users == 0) {
            VSCore *core = p->core;
            p->detach();
            if (--p->budget->pools == 0) r.budgets.erase(core);
            pools().erase(key(core));
        }
    }

    bool available(VSCore *core, const VSAPI *api) {
        try {
            std::call_once(init, [&] { attach(core, api); });
            auto *p = pool.load();
            return p && p->core == core;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }

    Registration get(const VSFrame *frame, int plane, const void *ptr = nullptr,
                     size_t length = 0, size_t *offset = nullptr) {
        auto *p = pool.load();
        if (!p || !frame) return {};
        try {
            return p->visit(frame, plane, ptr, length, offset);
        } catch (const std::bad_alloc &) {
            // Optional bookkeeping must not prevent an ordinary host copy.
        }
        return {};
    }

    // Bits 0..2 cover input Y/U/V and bits 3..4 cover output U/V.
    void count(unsigned mask, bool cached = false) {
        auto *p = pool.load();
        if (p && p->stats) p->count(mask, cached);
    }
};

} // namespace lgcr
