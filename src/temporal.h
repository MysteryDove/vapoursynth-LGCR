#pragma once

#include "lgcr.h"

namespace lgcr {

// Only frames on the current side of a scene boundary may contribute.
// These references also keep borrowed float planes alive for guided taps.
struct TemporalWindow {
    struct Neighbor {
        const VSFrame *frame;
        int offset;
    };

    std::vector<Neighbor> frames;
    const VSAPI *api;
    explicit TemporalWindow(const VSAPI *api) : api(api) {}
    TemporalWindow(const TemporalWindow &) = delete;
    TemporalWindow &operator=(const TemporalWindow &) = delete;
    ~TemporalWindow();

    static void request(VSNode *node, int n, int count, int radius,
                        VSFrameContext *ctx, const VSAPI *api);
    void load(VSNode *node, const VSFrame *center, int n, int count, int radius, VSFrameContext *ctx);
};

struct CudaTemporal;
#if LGCR_ENABLE_CUDA
std::shared_ptr<CudaTemporal> makeCudaTemporal(const LGCRData &d);
bool temporalCuda(CudaTemporal &state, int n, const VSFrame *center, const TemporalWindow &window,
                  VSFrame *dst, VSCore *core, const VSAPI *api, bool profile);
#endif

// Consumes one node reference. Host CUDA takes the original 4:2:0 node,
// while CPU and resident CUDA take the spatial 4:4:4 node.
void createTemporalFilter(VSMap *out, VSNode *node, const LGCRData &d, bool profile,
                          VSCore *core, const VSAPI *api, std::shared_ptr<CudaTemporal> gpu);

} // namespace lgcr
