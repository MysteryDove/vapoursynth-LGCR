#include "compute.h"
#include "../gpu_plan.h"
#include <cstring>
#include <limits>
#include <stdexcept>

namespace lgcr::vk {
namespace {

struct Axis { int start, taps, offset; };
struct RawPlane { uint32_t lo, hi; int pitch; };
struct FrameIO { RawPlane planes[6]; uint32_t scratch[2]; };
static_assert(offsetof(FrameIO, scratch) == 72 && sizeof(FrameIO) == 80);
static_assert(sizeof(RawPlane) == 12 && sizeof(BPEstimate) == 12);
static_assert(sizeof(ReduceRow) == 80 && sizeof(ExpandRow) == 44 && sizeof(estimator::BlurFilter) == 132);

// Keep in sync with common.glsl. Avoid descriptor indexing and keep the
// entire per-dispatch parameter block within Vulkan's portable push limit.
struct Parameters {
    VkDeviceAddress data, down, up, bank, axes, weights, stats, io;
    double eps;
    int w, h, bits;
    uint32_t flags;
    float sx, sy, strength, stretch, ms, q, threshold, margin, bmSigma, step;
};
static_assert(sizeof(Parameters) == 128 && offsetof(Parameters, flags) == 84);

enum : uint32_t {
    Sparse = 1, Adaptive = 2, FrameGate = 4, SoftGate = 8, Attenuate = 16,
    LocalGain = 32, Bleed = 64, Fringe = 128, FringeBP = 256
};

constexpr int groups(int x, int tile) { return 1 + (x - 1) / tile; }

} // namespace

void Plan::prepare(Device &dev, const LGCRData &d) {
    GpuSamplingPlan plan;
    if (!plan.prepare(d, d.outW / 2, d.outH / 2))
        throw std::runtime_error("unsupported sampling geometry");
    const size_t a = plan.down.size() * sizeof(ReduceRow);
    const size_t b = plan.up.size() * sizeof(ExpandRow);
    const size_t c = sizeof(plan.bank);
    const size_t header = a + b + c + 12 * sizeof(Axis);
    table.allocate(dev, header + plan.count * sizeof(float), Memory::Table);
    down = table.address;
    up = down + a;
    bank = up + b;
    axes = bank + c;
    weights = table.address + header;
    auto *ptr = static_cast<unsigned char *>(table.mapped);
    std::memcpy(ptr, plan.down.data(), a);
    std::memcpy(ptr + a, plan.up.data(), b);
    std::memcpy(ptr + a + b, plan.bank, c);
    int offset = 0;
    for (int i = 0; i < 12; ++i) {
        const auto &t = plan.tables[i];
        Axis axis{t.start[0], t.sup, offset};
        std::memcpy(ptr + a + b + c + i * sizeof(Axis), &axis, sizeof(axis));
        std::memcpy(ptr + header + offset * sizeof(float), t.w.data(), t.w.size() * sizeof(float));
        offset += int(t.w.size());
    }
}

void Workspace::prepare(Device &dev, const LGCRData &d, bool spatial, bool temporal) {
    // Different dispatches use disjoint live ranges in the same allocation.
    // In particular, the motion field can overwrite a completed spatial fit.
    const size_t n = size_t(d.outW / 2) * (d.outH / 2);
    const size_t blocks = size_t(groups(d.outW, 16)) * groups(d.outH, 16);
    size_t size = temporal ? 64 + 8 * blocks * 2 * d.trad : 0;
    if (spatial) {
        size = std::max(size, 41 * n * sizeof(float));
        stats.allocate(dev, d.bpKernel == BPKernel::Adaptive && d.bp > 0 ? statsBytes : 16);
    }
    samples.allocate(dev, size);
    metadata.allocate(dev, sizeof(Window));
}

void Workspace::reconstruct(Submission &sub, const LGCRData &d, const Plan &plan, BPEstimate model,
                            const Frame &src, const Frame &dst, const Buffer &report,
                            VkDeviceSize offset) {
    auto &dev = sub.dev;
    const int W = d.outW, H = d.outH, w = W/2, h = H/2;
    const int bits = d.viOut.format.bitsPerSample, storage = d.viOut.format.bytesPerSample * 8;
    const VkDeviceSize plane = VkDeviceSize(w) * h * sizeof(float);
    const bool adaptive = d.bp > 0 && d.bpKernel == BPKernel::Adaptive;
    const bool fringe = (d.fringe || (d.fringeBP && d.bp > 0)) && W > 8 && H > 8;
    const bool bm = d.bm && d.sigma > 0 && W >= 8 && H >= 8;
    uint32_t flags = Sparse*d.sparse | Adaptive*adaptive |
        FrameGate*d.bpFrame | SoftGate*d.bpSoft | Attenuate*d.adaptiveBP |
        LocalGain*(adaptive && d.bpLocal) | Bleed*(adaptive && d.bpBleed) |
        Fringe*(fringe && d.fringe) | FringeBP*(fringe && d.fringeBP);
    Parameters pc{samples.address, plan.down, plan.up, plan.bank, plan.axes, plan.weights,
                  report.address + offset, metadata.address, d.reg*d.reg, w, h, bits, flags,
                  float(d.shiftX), float(d.shiftY), float(d.strength), float(d.stretch),
                  float(d.ms), float(d.qgate),
                  std::max(float(d.sigma*d.sigma), std::numeric_limits<float>::min()),
                  float(d.arMargin), bm ? float(d.sigma) : 0.f, float(d.bp)};
    // Resident frames use the first 12 bytes of stats for the report.
    // Align the reusable estimator scratch to the next dvec4 boundary.
    const VkDeviceAddress scratch = adaptive ? stats.address + 32 : 0;
    FrameIO io{{}, {uint32_t(scratch), uint32_t(scratch >> 32)}};
    for (int i = 0; i < 6; ++i) {
        const auto &f = i < 3 ? src : dst;
        auto addr = f.addr[i%3];
        io.planes[i] = {uint32_t(addr), uint32_t(addr >> 32), f.pitch[i%3]};
    }
    dev.CmdUpdateBuffer(sub.cmd, metadata.buffer, 0, sizeof(io), &io);
    if (!adaptive && d.bp > 0)
        dev.CmdUpdateBuffer(sub.cmd, report.buffer, offset, sizeof(model), &model);
    sub.barrier(transfer, compute);
    auto run = [&](const char *name, int x, int y, int z = 1, int spec = 0) {
        sub.dispatch(name, &pc, sizeof(pc), x, y, z, spec);
    };
    run("unpack", groups(w, 32), groups(h, 8), 1, storage);
    sub.barrier();
    // The estimator and spatial passes write disjoint buffers. They
    // can share the spatial passes' existing synchronization points.
    const bool fitModel = adaptive && w >= 11 && h >= 11;
    if (adaptive) run("model_cells", 400, 1);
    if (d.sparse) run("spatial_seed", groups(W, 32), groups(H, 8));
    if (fitModel || d.sparse) {
        sub.barrier();
        if (fitModel) {
            run("model_candidates", 400, 21);
            if (d.bpFrame || d.bpSoft) run("model_quality", 6, 12, 2);
            if (d.bpSoft) run("model_band", 128, 4);
            run("model_lobes", groups(w, 32), groups(h, 4), 2);
        }
        if (d.sparse) run("spatial_dilate", groups(W, 1024), groups(H, 8));
        sub.barrier();
    }
    if (fitModel) run("model_scores", 400, 1);
    // Specialize away the software rounding path on hardware GPUs.
    const bool software = dev.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    sub.dispatch("spatial_guide", &pc, sizeof(pc), groups(w, 32), groups(h, 32), 5, 0, software ? 1 : -1);
    sub.barrier();
    if (fitModel) run("model_decide", 1, 1);
    run("spatial_spline", groups(W, 32), groups(H, 32), 3);
    if (d.ms > 0) run("spatial_mutual", groups(w, 32), groups(h, 8));
    sub.barrier();
    run("spatial_smooth", groups(W, 32), groups(H, 32));
    sub.barrier();
    run("spatial_fit", groups(w, 28), groups(h, 4));
    sub.barrier();
    if (bm) pc.flags = flags | (1u << 16);
    run("spatial_transfer", groups(W, 32), groups(H, 8));
    if (bm) {
        sub.barrier(compute, transfer);
        dev.CmdFillBuffer(sub.cmd, samples.buffer, 17*plane, 8*plane, 0);
        dev.CmdFillBuffer(sub.cmd, samples.buffer, 36*plane, 4*plane, 0);
        sub.barrier(transfer | compute, compute);
        run("spatial_bm", groups(W, 8), groups(H, 8));
        sub.barrier();
        pc.flags = flags | (2u << 16);
        run("spatial_transfer", groups(W, 32), groups(H, 8));
        pc.flags = flags;
    }
    if (fringe) {
        sub.barrier(compute, transfer);
        dev.CmdFillBuffer(sub.cmd, samples.buffer, 37*plane, 4*plane, 0);
        sub.barrier(transfer | compute, compute);
        run("fringe", groups(w, 32), groups(H, 6));
    } else {
        sub.barrier();
    }
    if (d.bp > 0) {
        run("bp_residual", groups(w, 32), groups(h, 4));
        sub.barrier();
        run("bp_update", groups(w, 32), groups(h, 4), 1, storage);
    } else {
        if (fringe) sub.barrier();
        run("pack", groups(W, 32), groups(H, 8), 1, storage);
    }
}

void Workspace::fuse(Submission &sub, const LGCRData &d, const Window &frames, int count) {
    struct Temporal {
        VkDeviceAddress frames, motion;
        int width, height, bits, count, radius, search;
        float tolerance;
    };
    const int radius = frames[count].distance;
    const int storage = d.viOut.format.bytesPerSample * 8;
    const int bw = groups(d.outW, 16), bh = groups(d.outH, 16);
    Temporal pc{metadata.address, samples.address, d.outW, d.outH, d.viOut.format.bitsPerSample,
                count, radius, d.tsearch, float(d.tsad)};
    sub.dev.CmdUpdateBuffer(sub.cmd, metadata.buffer, 0, sizeof(frames), frames.data());
    sub.dev.CmdFillBuffer(sub.cmd, samples.buffer, 0, 64, 0);
    sub.barrier(transfer | compute, compute);
    // Specialize the paired search only when every block has 16 columns.
    // Partial widths keep the generic path for the last column of blocks.
    const int radiusSpec = d.tsearch == 6 && d.outW % 16 == 0 ? 6 : -1;
    sub.dispatch("motion", &pc, sizeof(pc), bw, bh, count, storage, radiusSpec);
    sub.barrier();
    sub.dispatch("fusion", &pc, sizeof(pc), bw, bh, 1, storage, radius == 1 && count == 2);
}

} // namespace lgcr::vk
