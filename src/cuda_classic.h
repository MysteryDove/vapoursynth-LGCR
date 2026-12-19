#pragma once

#include <VapourSynth4.h>
#include <cuda_runtime_api.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>

namespace lgcr {

// Automatically detected host DMA path for vapoursynth-classic. Keep using ordinary VS
// frames. Only their page residency changes.
class ClassicIO {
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
        auto lookup = reinterpret_cast<Lookup>(GetProcAddress(module, "getVSFrameMemoryAPI"));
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

    // One hook and one registration owner per core across parallel filters.
    // A live frame protects its pool blocks until the caller syncs the stream.
    struct Pool {
        enum class State { Seen, Registering, Pinned, Unavailable };
        using Clock = std::chrono::steady_clock;
        const bool stats = enabled("LGCR_CLASSIC_STATS");
        std::mutex mutex;
        std::map<void *, State> blocks;
        const Memory *memory = nullptr;
        VSCore *core = nullptr;
        int hook = 0, users = 0;
        size_t limit = 0, bytes = 0, pending = 0, peak = 0;
        size_t pinned = 0, hits = 0, failed = 0, capped = 0, released = 0;
        size_t deferred = 0, busy = 0, foreign = 0, unpinErrors = 0;
        size_t frames = 0, inputs = 0, outputs = 0, full = 0;
        double registerMs = 0, unregisterMs = 0;

        void unpin(void *base) {
            auto start = stats ? Clock::now() : Clock::time_point{};
            if (cudaHostUnregister(base) != cudaSuccess) {
                ++unpinErrors;
                cudaGetLastError();
            }
            if (stats)
                unregisterMs += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }

        static void VS_CC release(void *user, void *base, size_t size) noexcept {
            auto &pool = *static_cast<Pool *>(user);
            std::lock_guard<std::mutex> lock(pool.mutex);
            auto it = pool.blocks.find(base);
            if (it == pool.blocks.end()) return;
            if (it->second == State::Pinned) {
                pool.unpin(base);
                pool.bytes -= size;
                ++pool.released;
            }
            pool.blocks.erase(it);
        }

        bool visit(const VSFrame *frame, int plane) {
            void *base = nullptr;
            size_t size = 0;
            if (!memory->getPlaneBlock(frame, plane, &base, &size) || !base || !size) return false;
            if (reinterpret_cast<uintptr_t>(base) % memory->pageSize || size % memory->pageSize) return false;
            std::unique_lock<std::mutex> lock(mutex);
            // Amortize registration over reused blocks. Skip single-use
            // allocations and never unregister another plugin's pages.
            auto [it, first] = blocks.try_emplace(base, State::Seen);
            if (first) {
                ++deferred;
                return false;
            }
            if (it->second == State::Pinned) {
                ++hits;
                return true;
            }
            if (it->second != State::Seen) {
                if (it->second == State::Registering) ++busy;
                return false;
            }
            if (size > limit - bytes - pending) {
                ++capped;
                return false;
            }

            // Don't serialize unrelated registrations or block pool release
            // on a CUDA call. The live frame prevents release of this block,
            // and std::map keeps its iterator valid across other insertions.
            pending += size;
            it->second = State::Registering;
            lock.unlock();
            auto start = stats ? Clock::now() : Clock::time_point{};
            const auto result = cudaHostRegister(base, size, cudaHostRegisterPortable);
            auto stop = stats ? Clock::now() : Clock::time_point{};
            if (result != cudaSuccess) cudaGetLastError();
            lock.lock();
            if (stats) registerMs += std::chrono::duration<double, std::milli>(stop - start).count();
            pending -= size;
            if (result == cudaSuccess) {
                it->second = State::Pinned;
                bytes += size;
                peak = std::max(peak, bytes);
                ++pinned;
                return true;
            }
            // Another plugin may detach independently. Never promise its
            // registration will survive to our next transfer.
            it->second = State::Unavailable;
            if (result == cudaErrorHostMemoryAlreadyRegistered)
                ++foreign;
            else
                ++failed;
            return false;
        }

        void count(unsigned mask) {
            std::lock_guard<std::mutex> lock(mutex);
            ++frames;
            inputs += (mask & 7u) == 7u;
            outputs += (mask & 24u) == 24u;
            full += mask == 31u;
        }

        void detach() {
            // Keep the hook installed during cleanup so a concurrent pool
            // shrink cannot free a registered block. Removal waits for hooks.
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (const auto &[base, state] : blocks)
                    if (state == State::Pinned) unpin(base);
                blocks.clear();
            }
            memory->removeReleaseHook(core, hook);
            if (stats)
                std::fprintf(stderr,
                             "LGCR Classic pinned=%zu hits=%zu failed=%zu capped=%zu "
                             "released=%zu peak_bytes=%zu limit_bytes=%zu deferred=%zu busy=%zu "
                             "foreign=%zu unpin_errors=%zu frames=%zu all_in=%zu all_out=%zu full=%zu "
                             "register_ms=%.3f unregister_ms=%.3f\n",
                             pinned, hits, failed, capped, released, peak, limit, deferred, busy, foreign,
                             unpinErrors, frames, inputs, outputs, full, registerMs, unregisterMs);
        }
    };

    struct Registry {
        std::mutex mutex;
        std::map<VSCore *, Pool> pools;
    };
    static Registry &registry() {
        static Registry *r = new Registry;
        return *r;
    }

    std::once_flag init;
    Pool *pool = nullptr;

    void attach(VSCore *core, const VSAPI *api) {
        // Probe the active runtime, including locally loaded Python cores.
        // Honor an explicit legacy opt-out without requiring any setup.
        const char *legacy = std::getenv("LGCR_CLASSIC_IO");
        if (legacy && !std::strcmp(legacy, "0")) return;
        const Memory *m = probe(api);
        if (!m) return;
        VSCoreInfo info{};
        api->getCoreInfo(core, &info);
        if (info.maxFramebufferSize <= 0) return;
        auto &r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        Pool &p = r.pools[core];
        if (!p.users) {
            p.memory = m;
            p.core = core;
            // Fresh 4K input and output blocks in a parallel temporal graph
            // can reuse about 670 MiB at 16 bits and twice that at float32.
            // This is a per-core ceiling. Only pin blocks on their second use
            // and leave at least half the VS frame budget pageable.
            const uint64_t cap = uint64_t(option("LGCR_CLASSIC_MAX_MB", 1536)) << 20;
            p.limit = std::min<uint64_t>(info.maxFramebufferSize / 2, cap);
            p.hook = m->addReleaseHook(core, Pool::release, &p);
            if (p.hook <= 0) {
                r.pools.erase(core);
                return;
            }
        }
        ++p.users;
        pool = &p;
    }

  public:
    ~ClassicIO() {
        if (!pool) return;
        auto &r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        if (--pool->users == 0) {
            VSCore *core = pool->core;
            pool->detach();
            r.pools.erase(core);
        }
    }

    // Bits 0..2 cover input Y/U/V and bits 3..4 cover output U/V. Temporal
    // windows may upload several frames or none, but download exactly once.
    unsigned prepare(VSCore *core, const VSAPI *api, const VSFrame *src, VSFrame *dst,
                     unsigned mask = 0) {
        try {
            std::call_once(init, [&] { attach(core, api); });
            if (!pool) return 0;
            if (src) {
                for (int k = 0; k < 3; ++k)
                    if (pool->visit(src, k)) mask |= 1u << k;
            }
            if (!dst) return mask;
            for (int k = 1; k < 3; ++k) {
                api->getWritePtr(dst, k); // resolve copy-on-write before querying the block
                if (pool->visit(dst, k)) mask |= 1u << (k + 2);
            }
            if (pool->stats) pool->count(mask);
        } catch (const std::bad_alloc &) {
            // Bookkeeping is optional. Existing registrations remain tracked.
        }
        return mask;
    }
};

} // namespace lgcr
