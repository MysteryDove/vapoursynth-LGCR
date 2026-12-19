#include "temporal.h"
#if LGCR_ENABLE_CUDA
#include "gpu_io.h"
#endif

#include <type_traits>
#ifdef LGCR_GPU_IO
#include <VSVulkan4.h>
#endif

namespace lgcr {

static bool sceneBoundary(const VSFrame *frame, bool next, const VSAPI *api) {
    int err;
    const auto *props = api->getFramePropertiesRO(frame);
    const auto flag = api->mapGetInt(props, next ? "_SceneChangeNext" : "_SceneChangePrev", 0, &err);
    return !err && flag != 0;
}

TemporalWindow::~TemporalWindow() {
    for (const auto &other : frames)
        if (other.frame) api->freeFrame(other.frame);
}

void TemporalWindow::request(VSNode *node, int n, int count, int radius,
                             VSFrameContext *ctx, const VSAPI *api) {
    const int last = n + std::min(radius, count - 1 - n);
    for (int i = std::max(0, n - radius); i <= last; ++i)
        if (i != n)
            api->requestFrameFilter(i, node, ctx);
}

void TemporalWindow::load(VSNode *node, const VSFrame *center, int n, int count, int radius,
                          VSFrameContext *ctx) {
    frames.reserve(2 * radius);
    for (int dir : {-1, 1}) {
        const VSFrame *prev = center;
        const int limit = std::min(radius, dir < 0 ? n : count - 1 - n);
        for (int i = 1; i <= limit; ++i) {
            if (sceneBoundary(prev, dir > 0, api))
                break;
            const auto *next = api->getFrameFilter(n + dir * i, node, ctx);
            if (sceneBoundary(next, dir < 0, api)) {
                api->freeFrame(next);
                break;
            }
            frames.push_back({next, dir * i});
            prev = next;
        }
        // Keep the original chronological summation order for Algo 2.
        if (dir < 0)
            std::reverse(frames.begin(), frames.end());
    }
}

namespace {

constexpr int block = 16;

struct TemporalData {
    VSNode *node;
    VSVideoInfo vi;
    int radius, search;
    float tolerance;
    bool subX, subY, profile, resident;
    std::shared_ptr<CudaTemporal> gpu;
    std::shared_ptr<VulkanBackend> vulkan;
    std::shared_ptr<FrameWorkspacePool> pool;
};

template <typename T>
struct FrameView {
    const T *data[3];
    ptrdiff_t stride[3];

    FrameView(const VSFrame *frame, const VSAPI *api) {
        for (int p = 0; p < 3; ++p) {
            data[p] = reinterpret_cast<const T *>(api->getReadPtr(frame, p));
            stride[p] = api->getStride(frame, p) / sizeof(T);
        }
    }
    const T *row(int p, int x, int y) const { return data[p] + y * stride[p] + x; }
};

struct Motion {
    std::vector<int16_t> dx, dy;
    std::vector<float> confidence;
    int distance;
    float weight;
};

// SAD alone accepts hue changes on flat backgrounds. Check the signed mean
// chroma shift too, allowing the opposite errors on the two sides of an edge
// to cancel. Sample the same 8x8 grid as the motion search.
template <typename T>
float validateMotion(const FrameView<T> &center, const FrameView<T> &other, Motion &m,
                     int width, int height, float scale) {
    int tested = 0, matched = 0;
    size_t index = 0;
    for (int y = 0; y < height; y += block) {
        for (int x = 0; x < width; x += block, ++index) {
            const int dx = m.dx[index], dy = m.dy[index];
            const int w = std::min(block, width - x), h = std::min(block, height - y);
            float &conf = m.confidence[index];
            // Flat, static blocks are useful for denoising even when a
            // nonzero displacement would be impossible to verify.
            if (!dx && !dy)
                conf = std::max(conf, .9f);
            if (conf >= .05f) {
                float sumY2 = 0.f, sumU = 0.f, sumV = 0.f;
                for (int j = 0; j < h; j += 2) {
                    const T *cy = center.row(0, x, y + j), *ny = other.row(0, x + dx, y + j + dy);
                    const T *cu = center.row(1, x, y + j), *nu = other.row(1, x + dx, y + j + dy);
                    const T *cv = center.row(2, x, y + j), *nv = other.row(2, x + dx, y + j + dy);
                    for (int k = 0; k < w; k += 2) {
                        const float diff = float(cy[k]) - ny[k];
                        sumY2 += diff * diff;
                        sumU += float(cu[k]) - nu[k];
                        sumV += float(cv[k]) - nv[k];
                    }
                }
                const float count = float(((w + 1) / 2) * ((h + 1) / 2));
                const float bias = std::max(std::abs(sumU), std::abs(sumV)) / count;
                const float error = scale * scale * std::max(sumY2 / count, 4.f * bias * bias);
                conf *= std::clamp(2.f - 6.f * error, 0.f, 1.f);
            }
            // Ignore the border where even a perfect pan can leave the frame.
            if (x && y && x + block < width && y + block < height) {
                ++tested;
                matched += conf >= .05f;
            }
        }
    }
    // A wipe or a pan beyond the search range leaves many unsupported blocks.
    // Fade out the entire reference before flat patches start borrowing color.
    // Add one 4x4 group of prior matches so a few inconclusive blocks
    // cannot disable fusion on a small clip.
    const float missRate = float(tested - matched) / (tested + 16);
    return std::clamp(1.5f - 7.f * missRate, 0.f, 1.f);
}

template <typename T>
void combine(const VSFrame *cur, VSFrame *dst, const TemporalWindow &window,
             std::vector<Motion> &motion, const TemporalData &d, const VSAPI *api) {
    const int width = d.vi.width, height = d.vi.height;
    const int bw = (width + block - 1) / block;
    const int peak = std::is_same_v<T, float> ? 1 : (1 << d.vi.format.bitsPerSample) - 1;
    // tsad controls the match. Cap the pixel gate separately so increasing
    // search tolerance cannot blend arbitrary colors across an occlusion.
    const float scale = 1.f / (peak * std::min(.03f, d.tolerance));
    const FrameView<T> center(cur, api);
    std::vector<FrameView<T>> frames;
    frames.reserve(motion.size());
    for (size_t i = 0; i < motion.size(); ++i) {
        const auto &other = frames.emplace_back(window.frames[i].frame, api);
        motion[i].weight *= validateMotion(center, other, motion[i], width, height, scale);
    }
    auto *dstU = reinterpret_cast<T *>(api->getWritePtr(dst, 1));
    auto *dstV = reinterpret_cast<T *>(api->getWritePtr(dst, 2));
    const auto uStride = api->getStride(dst, 1) / sizeof(T);
    const auto vStride = api->getStride(dst, 2) / sizeof(T);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; x += block) {
            const int count = std::min(block, width - x);
            const int index = (y / block) * bw + x / block;
            const T *y0 = center.row(0, x, y);
            const T *u0 = center.row(1, x, y);
            const T *v0 = center.row(2, x, y);
            float du[block]{}, dv[block]{}, weights[block]{};
            for (size_t i = 0; i < motion.size();) {
                const size_t a = i++;
                const bool pair = i < motion.size() && motion[a].distance == motion[i].distance;
                const size_t b = pair ? i++ : a;
                const auto &left = motion[a], &right = motion[b];
                const int dx = left.dx[index], dy = left.dy[index];
                const int ex = right.dx[index], ey = right.dy[index];
                const float conf = std::min(left.confidence[index], right.confidence[index]);
                const float weight = std::min(left.weight, right.weight);
                if (conf < .05f || weight == 0.f || (pair && (dx != -ex || dy != -ey)))
                    continue;

                // A one-pixel pan on a subsampled axis gives both neighbors
                // the same complementary phase. Trust it only if they agree.
                const bool odd = pair && ((d.subX && (dx & 1)) || (d.subY && (dy & 1)));
                const float centerScale = odd ? .24f : .5f;
                const float pairScale = odd ? 1.3f : .8f;
                // At clip/scene boundaries a single neighbor appears twice.
                const float norm = conf * weight * (pair ? 1.f : .5f);
                const T *ay = frames[a].row(0, x + dx, y + dy), *by = frames[b].row(0, x + ex, y + ey);
                const T *au = frames[a].row(1, x + dx, y + dy), *bu = frames[b].row(1, x + ex, y + ey);
                const T *av = frames[a].row(2, x + dx, y + dy), *bv = frames[b].row(2, x + ex, y + ey);
                for (int j = 0; j < count; ++j) {
                    const float lu = float(au[j]) - u0[j], lv = float(av[j]) - v0[j];
                    const float ru = float(bu[j]) - u0[j], rv = float(bv[j]) - v0[j];
                    const float diff = std::max(std::abs(lu - ru), std::abs(lv - rv));
                    const float chroma = std::max(std::max(std::abs(lu), std::abs(lv)),
                                                  std::max(std::abs(ru), std::abs(rv)));
                    const float luma = std::max(std::abs(float(ay[j]) - y0[j]), std::abs(float(by[j]) - y0[j]));
                    // One bounded weight for both channels preserves hue.
                    const float q = scale * std::max(.7f * luma, std::max(centerScale * chroma, pairScale * diff));
                    const float gate = std::max(0.f, 1.f - (q * q) * (q * q));
                    const float w = norm * (gate * gate);
                    du[j] += w * (lu + ru);
                    dv[j] += w * (lv + rv);
                    weights[j] += 2.f * w;
                }
            }
            for (int j = 0; j < count; ++j) {
                const float norm = 1.f / (1.f + weights[j]);
                auto pack = [](float value) {
                    if constexpr (std::is_same_v<T, float>) return value;
                    else return T(value + .5f);
                };
                dstU[y * uStride + x + j] = pack(u0[j] + du[j] * norm);
                dstV[y * vStride + x + j] = pack(v0[j] + dv[j] * norm);
            }
        }
    }
}

const VSFrame *VS_CC temporalGetFrame(int n, int reason, void *data, void **,
                                       VSFrameContext *ctx, VSCore *core, const VSAPI *api) {
    const auto &d = *static_cast<const TemporalData *>(data);
    if (reason == arInitial) {
        api->requestFrameFilter(n, d.node, ctx);
        TemporalWindow::request(d.node, n, d.vi.numFrames, d.radius, ctx, api);
        return nullptr;
    }
    if (reason != arAllFramesReady)
        return nullptr;

    const VSFrame *cur = api->getFrameFilter(n, d.node, ctx);
    TemporalWindow window(api);
    window.load(d.node, cur, n, d.vi.numFrames, d.radius, ctx);
    if (window.frames.empty() && ((!d.gpu && !d.vulkan) || d.resident))
        return cur;
    std::sort(window.frames.begin(), window.frames.end(), [](const auto &a, const auto &b) {
        return std::abs(a.offset) < std::abs(b.offset);
    });
#if LGCR_ENABLE_VULKAN
    if (d.vulkan)
        return processVulkan(*d.vulkan, n, cur, &window, ctx, api, d.profile);
#endif
    const auto &fmt = d.vi.format;
#if LGCR_ENABLE_CUDA
    if (d.gpu) {
        // Share the original Y before handing a resident center frame to
        // CUDA. Only new U/V planes belong to the temporal producer.
        auto *dst = newChromaFrame(d.vi, cur, core, api);
#ifdef LGCR_GPU_IO
        if (dst && d.resident) {
            // Check scene flags before exporting. An exported input belongs
            // to the external API and cannot be returned for an isolated cut.
            auto handoff = [&](const VSFrame *&frame, int index) {
                char message[512]{};
                api->freeFrame(frame);
                frame = api->getVulkanAPI()->getExportableFrameFilter(index, d.node, ctx,
                                                                      message, sizeof(message));
                if (!frame) {
                    api->freeFrame(dst);
                    api->setFilterError(*message ? message : "TRecon: GPU frame handoff failed", ctx);
                }
                return frame != nullptr;
            };
            if (!handoff(cur, n)) return nullptr;
            for (auto &other : window.frames) {
                if (!handoff(other.frame, n + other.offset)) {
                    api->freeFrame(cur);
                    return nullptr;
                }
            }
        }
#endif
        if (!dst || !temporalCuda(*d.gpu, n, cur, window, dst, core, api, d.profile)) {
            if (dst) api->freeFrame(dst);
            dst = nullptr;
            api->setFilterError("TRecon: CUDA reconstruction or frame handoff failed", ctx);
        }
        api->freeFrame(cur);
        return dst;
    }
#endif
    const int radius = std::abs(window.frames.back().offset);
    std::vector<Motion> motion(window.frames.size());
    PipelineMetrics timings;
    auto *metrics = d.profile ? &timings : nullptr;
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::MotionSearch);
        VSCoreInfo info{};
        api->getCoreInfo(core, &info);
        auto lease = d.pool->acquire(info.numThreads);
        Plane yView, nyView;
        Plane &y = fmt.sampleType == stFloat ? yView : lease.get().sourceY;
        Plane &ny = fmt.sampleType == stFloat ? nyView : lease.get().fullSlot0;
        readInputPlane(y, cur, 0, d.vi.width, d.vi.height, &fmt, api);
        for (size_t i = 0; i < motion.size(); ++i) {
            auto &m = motion[i];
            m.distance = std::abs(window.frames[i].offset);
            // Radius one gives a 1:2:1 window on an exact match.
            m.weight = 1.f - float(m.distance) / (radius + 1);
            readInputPlane(ny, window.frames[i].frame, 0, d.vi.width, d.vi.height, &fmt, api);
            int bw, bh;
            blockMatch(y, ny, block, d.search, d.tolerance, m.dx, m.dy, m.confidence, bw, bh);
        }
    }

    const VSFrame *planes[] = {cur, nullptr, nullptr};
    const int ids[3] = {};
    auto *dst = api->newVideoFrame2(&fmt, d.vi.width, d.vi.height, planes, ids, cur, core);
    {
        ScopedCpuTimer timer(metrics, CpuProfileSlot::TemporalFusion);
        if (fmt.sampleType == stFloat)
            combine<float>(cur, dst, window, motion, d, api);
        else if (fmt.bytesPerSample == 1)
            combine<uint8_t>(cur, dst, window, motion, d, api);
        else
            combine<uint16_t>(cur, dst, window, motion, d, api);
    }
    if (metrics) {
        // Preserve the inner node's spatial profile for the center frame.
        auto *props = api->getFramePropertiesRW(dst);
        int err;
        double total = api->mapGetFloat(props, "_LGCR_total_us", 0, &err);
        for (CpuProfileSlot slot : {CpuProfileSlot::MotionSearch, CpuProfileSlot::TemporalFusion}) {
            const std::string key = "_LGCR_cpu_" + std::string(cpuProfileSlotName(slot)) + "_us";
            const double us = timings.cpuNanoseconds[size_t(slot)] * .001;
            api->mapSetFloat(props, key.c_str(), us, maReplace);
            total += us;
        }
        api->mapSetFloat(props, "_LGCR_total_us", total, maReplace);
    }
    api->freeFrame(cur);
    return dst;
}

void VS_CC temporalFree(void *data, VSCore *, const VSAPI *api) {
    auto *d = static_cast<TemporalData *>(data);
    api->freeNode(d->node);
    delete d;
}

} // namespace

void createTemporalFilter(VSMap *out, VSNode *node, const LGCRData &d, bool profile,
                          VSCore *core, const VSAPI *api, std::shared_ptr<CudaTemporal> gpu,
                          std::shared_ptr<VulkanBackend> vulkan) {
    const auto &fmt = d.viIn->format;
    auto *params = new TemporalData{node, d.viOut, d.trad, d.tsearch, float(d.tsad),
                                    fmt.subSamplingW != 0, fmt.subSamplingH != 0,
                                    profile, d.resident, std::move(gpu), std::move(vulkan), d.workspacePool};
    const VSFilterDependency deps[] = {{node, rpGeneral}};
#ifdef LGCR_GPU_IO
    if (d.resident) {
        api->createVideoFilterEx(out, "TRecon", &params->vi, temporalGetFrame, temporalFree,
                                 fmParallel, ffGPUOutput, deps, 1, params, core);
        return;
    }
#endif
    api->createVideoFilter(out, "TRecon", &params->vi, temporalGetFrame, temporalFree,
                           fmParallel, deps, 1, params, core);
}

} // namespace lgcr
