#include "lgcr.h"
#include "fringe.h"
#include "temporal.h"
#if LGCR_ENABLE_CUDA
#include "gpu_io.h"
#endif

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <limits>
#ifdef LGCR_GPU_IO
#include <VSVulkan4.h>
#endif

#ifndef LGCR_VERSION_MAJOR
#define LGCR_VERSION_MAJOR 2
#endif
#ifndef LGCR_VERSION_MINOR
#define LGCR_VERSION_MINOR 2
#endif

using namespace lgcr;

static bool profilingEnabled();
static void writeProfile(VSFrame *frame, const PipelineMetrics &metrics,
                         uint64_t totalNs, const VSAPI *vsapi, bool packedByBP = false);

// Keep the existing FP32 parameter rounding, but reject non-finite input
// before saturation could turn infinity into a very large finite setting.
struct FloatOptions {
    const VSMap *in;
    const VSAPI *api;
    bool valid = true;

    double operator()(const char *name, double fallback) {
        int err;
        const double value = api->mapGetFloat(in, name, 0, &err);
        if (err) return fallback;
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) {
            valid = false;
            return fallback;
        }
        return float(value);
    }
};

static void chromaSiting(double &shiftX, double &shiftY, bool locSet,
                         const VSVideoFormat *fmt, const VSFrame *frame, const VSAPI *vsapi) {
    if (fmt->subSamplingW == 0)
        shiftX = 0.0;
    if (fmt->subSamplingH == 0)
        shiftY = 0.0;
    if (locSet)
        return;

    int err = 0;
    const int64_t cl = vsapi->mapGetInt(vsapi->getFramePropertiesRO(frame),
                                        "_ChromaLocation", 0, &err);
    if (err)
        return;
    if (fmt->subSamplingW > 0)
        shiftX = (cl == 0 || cl == 2 || cl == 4) ? -0.5 : 0.0;
    if (fmt->subSamplingH > 0)
        shiftY = (cl == 2 || cl == 3) ? -0.5 : (cl == 4 || cl == 5) ? 0.5 : 0.0;
}

static const VSFrame *VS_CC sharpenGetFrame(int n, int activationReason, void *instanceData,
                                            void **, VSFrameContext *frameCtx, VSCore *core,
                                            const VSAPI *vsapi) {
    const auto *d = static_cast<const SharpenData *>(instanceData);
    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }
    if (activationReason != arAllFramesReady)
        return nullptr;

    const VSFrame *src = vsapi->getFrameFilter(n, d->node, frameCtx);
    if (d->alpha == 0.0)
        return src;

    PipelineMetrics frameMetrics;
    PipelineMetrics *metrics = profilingEnabled() ? &frameMetrics : nullptr;
    const auto start = std::chrono::steady_clock::now();
    const VSVideoFormat *fmt = vsapi->getVideoFrameFormat(src);
    const int sw = vsapi->getFrameWidth(src, 0), sh = vsapi->getFrameHeight(src, 0);
    const int cw = vsapi->getFrameWidth(src, 1), ch = vsapi->getFrameHeight(src, 1);
    const bool isFloat = fmt->sampleType == stFloat;
    const bool guided = cw != sw || ch != sh;
    const int peak = isFloat ? 1 : (1 << fmt->bitsPerSample) - 1;
    const double rw = double(sw) / cw, rh = double(sh) / ch;
    double sx = -0.5, sy = 0.0;
    if (guided)
        chromaSiting(sx, sy, false, fmt, src, vsapi);

    // Keep the sharpened, unquantized Y for subsampled chroma. Other
    // integer planes reuse one buffer. Float frames use the output directly.
    VSFrame *dst = vsapi->newVideoFrame(fmt, sw, sh, src, core);
    Plane y, chroma, lc;
    for (int p = 0; p < 3; ++p) {
        const bool useLuma = p != 0 && guided;
        Plane &plane = useLuma ? chroma : y;
        const int w = p ? cw : sw, h = p ? ch : sh;
        const auto *in = vsapi->getReadPtr(src, p);
        const auto inStride = vsapi->getStride(src, p);
        auto *out = vsapi->getWritePtr(dst, p);
        const auto outStride = vsapi->getStride(dst, p);
        {
            ScopedStageTimer timer(metrics, Stage::ConvertInput);
            if (isFloat) {
                plane = Plane::writableView(reinterpret_cast<float *>(out), w, h,
                                            int(outStride / sizeof(float)));
                planeToFloat<float>(in, inStride, plane, w, h, 1.0, 0.0);
            } else {
                plane.resizeDiscard(w, h);
                if (fmt->bytesPerSample == 1)
                    planeToFloat<uint8_t>(in, inStride, plane, w, h, 1.0 / peak, p ? -0.5 : 0.0);
                else
                    planeToFloat<uint16_t>(in, inStride, plane, w, h, 1.0 / peak, p ? -0.5 : 0.0);
            }
        }
        {
            ScopedCpuTimer timer(metrics, p ? CpuProfileSlot::SharpenUV : CpuProfileSlot::SharpenY);
            sharpenPlane(plane, useLuma ? &lc : nullptr, y, rw, rh, sx, sy, *d);
        }
        if (p == 0 && guided) {
            ScopedStageTimer timer(metrics, Stage::BuildGuideMaps);
            lc = buildLcMap(y, cw, ch, rw, rh, sx, sy);
        }
        if (!isFloat) {
            ScopedStageTimer timer(metrics, Stage::ConvertOutput);
            const double offset = p ? 0.5 * peak : 0.0;
            if (fmt->bytesPerSample == 1)
                floatToPlane<uint8_t>(plane, out, outStride, w, h, peak, offset, 0, 255);
            else
                floatToPlane<uint16_t>(plane, out, outStride, w, h, peak, offset, 0, uint16_t(peak));
        }
    }
    if (metrics) {
        const uint64_t samples = uint64_t(sw) * sh + 2 * uint64_t(cw) * ch;
        metrics->outputPixels = uint64_t(sw) * sh;
        metrics->tapsVisited = 24 * samples;
        metrics->addWork(Stage::ConvertInput, samples);
        if (!isFloat)
            metrics->addWork(Stage::ConvertOutput, samples);
        if (guided)
            metrics->addWork(Stage::BuildGuideMaps, uint64_t(cw) * ch);
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
        writeProfile(dst, *metrics, uint64_t(ns), vsapi);
    }
    vsapi->freeFrame(src);
    return dst;
}

static void VS_CC sharpenFree(void *instanceData, VSCore *, const VSAPI *vsapi) {
    SharpenData *d = static_cast<SharpenData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

static void VS_CC sharpenCreate(const VSMap *in, VSMap *out, void *, VSCore *core,
                                const VSAPI *vsapi) {
    auto d = std::make_unique<SharpenData>();
    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->vi = vsapi->getVideoInfo(d->node);
    const VSVideoFormat *fmt = &d->vi->format;
    if (fmt->colorFamily != cfYUV ||
        (fmt->sampleType == stFloat ? fmt->bitsPerSample != 32
                                    : fmt->bitsPerSample < 8 || fmt->bitsPerSample > 16)) {
        vsapi->mapSetError(out, "LGCR Sharpen: input must be planar YUV (8-16 bit int or 32 bit float)");
        vsapi->freeNode(d->node);
        return;
    }
    FloatOptions read{in, vsapi};
    d->alpha = read("alpha", d->alpha);
    d->sigma = read("sigma", d->sigma);
    d->sratio = read("sratio", d->sratio);
    d->gspatial = read("gspatial", d->gspatial);
    d->arMargin = read("ar", d->arMargin);
    if (!read.valid ||
        d->sigma <= 0.0 || d->sratio <= 0.0 || d->gspatial <= 0.0) {
        vsapi->mapSetError(out, "LGCR Sharpen: parameters must be finite and sigma/sratio/gspatial must be > 0");
        vsapi->freeNode(d->node);
        return;
    }

    SharpenData *data = d.release();
    VSFilterDependency deps[] = { { data->node, rpStrictSpatial } };
    vsapi->createVideoFilter(out, "Sharpen", data->vi, sharpenGetFrame, sharpenFree,
                             fmParallel, deps, 1, data, core);
}


// ---------------------------------------------------------------------------
// VapourSynth glue
// ---------------------------------------------------------------------------

static bool profilingEnabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("LGCR_PROFILE");
        return value && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

static void writeProfile(VSFrame *frame, const PipelineMetrics &metrics,
                         uint64_t totalNs, const VSAPI *vsapi, bool packedByBP) {
    VSMap *props = vsapi->getFramePropertiesRW(frame);
    vsapi->mapSetInt(props, "_LGCR_bp_packed_output", packedByBP, maReplace);
    for (size_t i = 0; i < stageCount; ++i) {
        const Stage stage = static_cast<Stage>(i);
        const std::string key = "_LGCR_" + std::string(stageName(stage)) + "_us";
        vsapi->mapSetFloat(props, key.c_str(), metrics.nanoseconds[i] / 1000.0, maReplace);
        const std::string pixelKey = "_LGCR_" + std::string(stageName(stage)) + "_pixels";
        const std::string tapKey = "_LGCR_" + std::string(stageName(stage)) + "_taps";
        vsapi->mapSetInt(props, pixelKey.c_str(), static_cast<int64_t>(metrics.pixels[i]),
                         maReplace);
        vsapi->mapSetInt(props, tapKey.c_str(), static_cast<int64_t>(metrics.taps[i]),
                         maReplace);
    }
    for (size_t i = 0; i < cpuProfileSlotCount; ++i) {
        const auto slot = static_cast<CpuProfileSlot>(i);
        const std::string key = "_LGCR_cpu_" +
            std::string(cpuProfileSlotName(slot)) + "_us";
        vsapi->mapSetFloat(props, key.c_str(),
                           metrics.cpuNanoseconds[i] / 1000.0, maReplace);
    }
    vsapi->mapSetFloat(props, "_LGCR_total_us", totalNs / 1000.0, maReplace);
    vsapi->mapSetInt(props, "_LGCR_output_pixels",
                     static_cast<int64_t>(metrics.outputPixels), maReplace);
    vsapi->mapSetInt(props, "_LGCR_taps_visited",
                     static_cast<int64_t>(metrics.tapsVisited), maReplace);
    const double active = metrics.sparseTotalPixels
        ? double(metrics.sparseActivePixels) / metrics.sparseTotalPixels : 1.0;
    vsapi->mapSetFloat(props, "_LGCR_sparse_active_ratio", active, maReplace);
}

void lgcr::applyFrameChromaSiting(LGCRData &d, const VSVideoFormat *fmt,
                                  const VSFrame *frame, const VSAPI *vsapi) {
    chromaSiting(d.shiftX, d.shiftY, d.locSet, fmt, frame, vsapi);
}

#if LGCR_ENABLE_CUDA || LGCR_ENABLE_VULKAN
BPEstimate lgcr::initialModel(const LGCRData &d, const VSFrame *frame, const VSAPI *api) {
    if (!d.bp || d.bpKernel == BPKernel::Adaptive) return {};
    Plane y, u, v;
    if (d.needsHostEstimate()) {
        const auto *fmt = &d.viIn->format;
        readInputPlane(y, frame, 0, d.outW, d.outH, fmt, api);
        readInputPlane(u, frame, 1, d.outW / 2, d.outH / 2, fmt, api);
        readInputPlane(v, frame, 2, d.outW / 2, d.outH / 2, fmt, api);
    }
    return estimateDegradation(d, y, u, v);
}
#endif

// A 4:2:0 source can carry properties from an earlier reconstruction.
// An isolated cut or trad=0 returns this spatial frame without a fusion pass.
VSMap *lgcr::spatialProps(VSFrame *dst, const VSAPI *api) {
    auto *props = api->getFramePropertiesRW(dst);
    // A previous profile can contain shader times for passes this frame
    // skips. Clear the old diagnostics before recording the next pipeline.
    if (api->mapNumElements(props, "_LGCR_total_us") > 0) {
        for (int i = api->mapNumKeys(props) - 1; i >= 0; --i) {
            const char *key = api->mapGetKey(props, i);
            if (std::strncmp(key, "_LGCR_", 6) == 0)
                api->mapDeleteKey(props, std::string(key).c_str());
        }
        api->mapDeleteKey(props, "_ChromaLocation");
        return props;
    }
    for (const char *key : {"_ChromaLocation", "_LGCR_temporal_cuda", "_LGCR_temporal_vulkan",
                            "_LGCR_cuda_pipeline", "_LGCR_vulkan_pipeline", "_LGCR_bp_cuda",
                            "_LGCR_bp_vulkan", "_LGCR_gpu_io", "_LGCR_gpu_async", "_LGCR_temporal_refs",
                            "_LGCR_spatial_misses", "_LGCR_bp_lanczos", "_LGCR_bp_triangle",
                            "_LGCR_bp_confidence"})
        api->mapDeleteKey(props, key);
    return props;
}

#if LGCR_ENABLE_CUDA
void lgcr::writeCudaProps(VSFrame *result, const LGCRData &d, const BPEstimate &model,
                          bool async, const VSAPI *vsapi) {
    auto *props = spatialProps(result, vsapi);
    vsapi->mapSetInt(props, "_LGCR_cuda_pipeline", 1, maReplace);
    vsapi->mapSetInt(props, "_LGCR_gpu_io", d.resident, maReplace);
    vsapi->mapSetInt(props, "_LGCR_gpu_async", async, maReplace);
    vsapi->mapSetInt(props, "_LGCR_bp_cuda", d.bp > 0 && model.gain > 0, maReplace);
    if (d.bp > 0 && d.bpKernel != BPKernel::Area) {
        vsapi->mapSetFloat(props, "_LGCR_bp_lanczos", model.lanczos, maReplace);
        vsapi->mapSetFloat(props, "_LGCR_bp_triangle", model.triangle, maReplace);
        vsapi->mapSetFloat(props, "_LGCR_bp_confidence", model.gain, maReplace);
    }
}
#endif

static const VSFrame *VS_CC lgcrGetFrame(int n, int activationReason, void *instanceData,
                                         void **, VSFrameContext *frameCtx, VSCore *core,
                                         const VSAPI *vsapi) {
    LGCRData *d = static_cast<LGCRData *>(instanceData);
    const int radius = d->temporalGuided && d->strength > 0. ? d->trad : 0;
    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        if (radius)
            TemporalWindow::request(d->node, n, d->viIn->numFrames, radius, frameCtx, vsapi);
        return nullptr;
    }
    if (activationReason != arAllFramesReady)
        return nullptr;

    const bool profile = profilingEnabled();
    PipelineMetrics frameMetrics;
    PipelineMetrics *metrics = profile ? &frameMetrics : nullptr;
    const auto frameStart = std::chrono::steady_clock::now();

    const VSFrame *src = nullptr;
#if defined(LGCR_GPU_IO) && LGCR_ENABLE_CUDA
    VSFrame *residentOutput = nullptr;
    if (d->resident && d->cudaV4) {
        // R81 never takes back planes handed to a foreign reader. Share Y
        // from the native frame before requesting CUDA's read-only copy.
        const VSFrame *native = vsapi->getFrameFilter(n, d->node, frameCtx);
        residentOutput = newChromaFrame(d->viOut, native, core, vsapi);
        vsapi->freeFrame(native);
        if (!residentOutput) {
            vsapi->setFilterError("LGCR: GPU output allocation failed", frameCtx);
            return nullptr;
        }
        char message[512] = {};
        src = vsapi->getVulkanAPI()->getExportableFrameFilter(n, d->node, frameCtx, message, sizeof(message));
        if (!src) {
            vsapi->freeFrame(residentOutput);
            vsapi->setFilterError(message[0] ? message : "LGCR: GPU frame handoff failed", frameCtx);
            return nullptr;
        }
    } else
#endif
        src = vsapi->getFrameFilter(n, d->node, frameCtx);
#if LGCR_ENABLE_VULKAN
    if (d->vulkan)
        return processVulkan(*d->vulkan, n, src, nullptr, frameCtx, vsapi, profile);
#endif
    const VSVideoFormat *fmt = vsapi->getVideoFrameFormat(src);

    // H.273 chroma siting from frame props, unless loc= was given explicitly.
    // 0=left 1=center 2=topleft 3=top 4=bottomleft 5=bottom
    // Only applies on the subsampled axis: on 4:4:4 input the prop is
    // meaningless and must not re-introduce a shift (it made 444->444
    // non-identity even at strength=0).
    LGCRData dloc = *d;
    applyFrameChromaSiting(dloc, fmt, src, vsapi);
    d = &dloc;

    const int sw = vsapi->getFrameWidth(src, 0);
    const int sh = vsapi->getFrameHeight(src, 0);
    const int cw = vsapi->getFrameWidth(src, 1);
    const int ch = vsapi->getFrameHeight(src, 1);

    // Extract planes to normalized float (chroma zero-centered)
    const bool isFloat = fmt->sampleType == stFloat;

#if LGCR_ENABLE_CUDA
    // Only auto, fit and hard require the CPU estimator below when BP is enabled.
    auto gpuFrame = [&](BPEstimate model) -> VSFrame * {
        VSFrame *result = nullptr;
#ifdef LGCR_GPU_IO
        if (residentOutput)
            result = residentOutput;
        else
#endif
            result = newChromaFrame(d->viOut, src, core, vsapi);
        bool async = false;
        if (!result || !reconstructCuda(*d, src, result, vsapi, core, model, async)) {
            if (result) vsapi->freeFrame(result);
            return nullptr;
        }
        writeCudaProps(result, *d, model, async, vsapi);
        if (metrics) {
            auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - frameStart).count();
            writeProfile(result, *metrics, uint64_t(ns), vsapi);
        }
        vsapi->freeFrame(src);
        return result;
    };
    const bool hostEstimate = d->needsHostEstimate();
    if (d->cudaV4 && !hostEstimate) {
        BPEstimate model;
        if (d->bp > 0 && d->bpKernel != BPKernel::Adaptive)
            model = estimateDegradation(*d, {}, {}, {});
        if (auto *f = gpuFrame(model)) return f;
        if (d->resident) {
            vsapi->freeFrame(src);
            vsapi->setFilterError("LGCR: GPU interop failed, check CUDA and Vulkan device UUIDs", frameCtx);
            return nullptr;
        }
    }
#endif

    VSCoreInfo coreInfo{};
    vsapi->getCoreInfo(core, &coreInfo);
    FrameWorkspaceLease workspaceLease = d->workspacePool->acquire(coreInfo.numThreads);
    FrameWorkspace &workspace = workspaceLease.get();
    Plane yView, uView, vView;
    Plane &y = isFloat ? yView : workspace.sourceY;
    Plane &cb = isFloat ? uView : workspace.sourceU;
    Plane &cr = isFloat ? vView : workspace.sourceV;
    const bool sameSize = d->outW == sw && d->outH == sh;
    // The competing model keeps source luma live through detail transfer.
    const bool refine = d->usesCompetingModels() && d->strength > 0 && (cw != sw || ch != sh);
    // Same-size detail transfer consumes the tensor once, in display order.
    // Sparse selection still needs the full trust seed before that pass.
    const bool streamTensor = refine && sameSize && d->sigma > 0 &&
                              sw <= (1 << 23) && sh <= (1 << 23);
    GuideMaps gm;
#if LGCR_SIMD
    const bool fuseGuide = streamTensor && d->sparse && d->area && !d->radial &&
                           !d->cudaRequested && !isFloat && fmt->bitsPerSample == 16 &&
                           sw == 2LL * cw && sh == 2LL * ch && d->shiftY == 0;
    if (fuseGuide) {
        y.resizeDiscard(sw, sh);
        gm = buildP16GuideMaps(y, vsapi->getReadPtr(src, 0), vsapi->getStride(src, 0),
                               d->shiftX, d->sigma, &workspace.scratch, metrics);
    }
#else
    constexpr bool fuseGuide = false;
#endif
    {
        ScopedStageTimer timer(metrics, Stage::ConvertInput);
        if (!fuseGuide) readInputPlane(y, src, 0, sw, sh, fmt, vsapi);
        readInputPlane(cb, src, 1, cw, ch, fmt, vsapi);
        readInputPlane(cr, src, 2, cw, ch, fmt, vsapi);
    }
    if (metrics && !isFloat)
        metrics->addWork(Stage::ConvertInput, uint64_t(sw) * sh + 2 * uint64_t(cw) * ch);

#if LGCR_ENABLE_CUDA
    if (d->cudaV4 && hostEstimate) {
        BPEstimate model;
        {
            ScopedCpuTimer timer(metrics, CpuProfileSlot::V4Estimate);
            model = estimateDegradation(*d, y, cb, cr);
        }
        if (auto *f = gpuFrame(model)) return f;
    }
#endif

    const double rw = double(sw) / cw;
    const double rh = double(sh) / ch;

    // Output frame
    const VSFrame *planeSources[3] = { sameSize ? src : nullptr, nullptr, nullptr };
    const int sourcePlanes[3] = { 0, 0, 0 };
    VSFrame *dst = vsapi->newVideoFrame2(
        &d->viOut.format, d->outW, d->outH, planeSources, sourcePlanes, src, core);
    auto *props = spatialProps(dst, vsapi);
    if (d->cudaRequested) {
        vsapi->mapSetInt(props, "_LGCR_cuda_pipeline", 0, maReplace);
        vsapi->mapSetInt(props, "_LGCR_bp_cuda", 0, maReplace);
        vsapi->mapSetInt(props, "_LGCR_gpu_io", 0, maReplace);
        vsapi->mapSetInt(props, "_LGCR_gpu_async", 0, maReplace);
    }
    // Luma: same size -> verbatim copy (a same-size jinc pass would LOW-PASS:
    // jinc(1)=0.18 != 0); scaled -> separable kernel or true 2D radial.
    {
        Plane outputYView;
        Plane *outputY = nullptr;
        {
            ScopedStageTimer timer(metrics, Stage::ResampleLuma);
            if (!sameSize && isFloat) {
                outputYView = Plane::writableView(
                    reinterpret_cast<float *>(vsapi->getWritePtr(dst, 0)),
                    d->outW, d->outH,
                    int(vsapi->getStride(dst, 0) / sizeof(float)));
                outputY = &outputYView;
            } else if (!sameSize) {
                workspace.fullSlot0.resizeDiscard(d->outW, d->outH);
                outputY = &workspace.fullSlot0;
            }
            if (outputY && d->radial) {
                resampleRadial(y, *outputY, *d);
            } else if (outputY) {
                const auto th = cachedWeights(d, sw, d->outW, 0.0);
                const auto tv = cachedWeights(d, sh, d->outH, 0.0);
                workspace.fullSlot1.resizeDiscard(d->outW, sh);
                resampleH(y, workspace.fullSlot1, *th);
                resampleV(workspace.fullSlot1, *outputY, *tv);
            }
        }
        if (metrics && !sameSize)
            metrics->addWork(Stage::ResampleLuma, uint64_t(d->outW) * d->outH);

        if (outputY && !isFloat) {
            ScopedStageTimer timer(metrics, Stage::ConvertOutput);
            if (fmt->bytesPerSample == 1)
                floatToPlane<uint8_t>(*outputY, vsapi->getWritePtr(dst, 0), vsapi->getStride(dst, 0),
                                      d->outW, d->outH, double((1 << fmt->bitsPerSample) - 1), 0.0, 0, 255);
            else
                floatToPlane<uint16_t>(*outputY, vsapi->getWritePtr(dst, 0), vsapi->getStride(dst, 0),
                                       d->outW, d->outH, double((1 << fmt->bitsPerSample) - 1), 0.0,
                                       0, uint16_t((1 << fmt->bitsPerSample) - 1));
            if (metrics)
                metrics->addWork(Stage::ConvertOutput,
                                 uint64_t(d->outW) * d->outH);
        }
    }

    // Guide maps from the SOURCE luma (see recon.cpp for why output-space
    // was tried and rejected); Lc footprint also from the source plane.
    SparseWorkset sparseWorkset;
    bool hasSparseWorkset = false;
    std::shared_ptr<const ChromaAxis> frameAxisX, frameAxisY;
    if (d->strength > 0.0) {
        const double trustThreshold = d->algo == 4 ? 0.25 * d->sigma : d->sigma;
        if (!fuseGuide) {
            ScopedStageTimer timer(metrics, Stage::BuildGuideMaps);
            gm = buildGuideMaps(y, y, cw, ch, rw, rh, d->shiftX, d->shiftY,
                                metrics, d->sparse ? trustThreshold : -1.0,
                                &workspace.scratch, d->area, streamTensor, streamTensor && !d->radial);
        }
        if (metrics)
            metrics->addWork(Stage::BuildGuideMaps,
                             uint64_t(sw) * sh + uint64_t(cw) * ch);
        if (d->sparse) {
            assert(!streamTensor || gm.trustSeed.size() == size_t(sw) * sh);
            const int dil = int(std::ceil(d->support * std::max(rw, rh))) + 8;
            frameAxisX = cachedChromaAxis(d, sw, d->outW, rw, d->shiftX);
            frameAxisY = cachedChromaAxis(d, sh, d->outH, rh, d->shiftY);
            if (streamTensor) {
                sparseWorkset = buildTrustWorkset(std::move(gm.trustSeed), sw, sh, dil,
                                                  *frameAxisX, *frameAxisY, cw, ch, metrics);
            } else {
                std::vector<uint8_t> trustMask;
                {
                    ScopedStageTimer timer(metrics, Stage::BuildTrustMask);
                    trustMask = gm.trustSeed.empty()
                        ? buildTrustMask(gm, sw, sh, trustThreshold, dil, metrics)
                        : dilateTrustMask(std::move(gm.trustSeed), sw, sh, dil, metrics);
                }
                ScopedCpuTimer workTimer(metrics, CpuProfileSlot::Workset);
                sparseWorkset = buildSparseWorkset(
                    std::move(trustMask), sw, sh, d->outW, d->outH,
                    *frameAxisX, *frameAxisY, cw, ch, d->algo != 6 && !d->usesCompetingModels());
            }
            if (metrics) {
                metrics->addWork(Stage::BuildTrustMask, uint64_t(sw) * sh);
                metrics->sparseTotalPixels += uint64_t(sw) * sh;
                metrics->sparseActivePixels += sameSize ? sparseWorkset.activeOutputPixels
                    : std::count(sparseWorkset.mask.begin(), sparseWorkset.mask.end(), uint8_t{1});
            }
            hasSparseWorkset = true;
        }
        uint64_t mutualPixels = uint64_t(cw) * ch;
        if (d->ms > 0.0) {
            ScopedStageTimer timer(metrics, Stage::BuildMutualGate);
            if (hasSparseWorkset)
                mutualPixels = sparseWorkset.activeChromaPixels;
            gm.ms = buildMutualGate(gm.lc, cb, cr, d->sigma,
                                    hasSparseWorkset ? sparseWorkset.chromaMask.data() : nullptr,
                                    cw, hasSparseWorkset ? &sparseWorkset : nullptr,
                                    metrics, &workspace.scratch);
        }
        if (metrics && d->ms > 0.0)
            metrics->addWork(Stage::BuildMutualGate, mutualPixels,
                             mutualPixels * 7 * 6);
    }

    // Chroma: guided reconstruction (output 444 grid == output luma grid).
    // Both planes are processed in one pass — guide weights depend only on
    // luma and geometry, so U and V share them.
    const bool needsBackProjection = d->bp > 0.0 && d->outW == sw &&
        d->outH == sh && cw * 2 == sw && ch * 2 == sh;
    Plane outputUView, outputVView;
    Plane *outputU = &workspace.fullSlot0;
    Plane *outputV = &workspace.fullSlot1;
    if (isFloat && !d->bm) {
        outputUView = Plane::writableView(
            reinterpret_cast<float *>(vsapi->getWritePtr(dst, 1)),
            d->outW, d->outH,
            int(vsapi->getStride(dst, 1) / sizeof(float)));
        outputVView = Plane::writableView(
            reinterpret_cast<float *>(vsapi->getWritePtr(dst, 2)),
            d->outW, d->outH,
            int(vsapi->getStride(dst, 2) / sizeof(float)));
        outputU = &outputUView;
        outputV = &outputVView;
    } else {
        workspace.fullSlot0.resizeDiscard(d->outW, d->outH);
        workspace.fullSlot1.resizeDiscard(d->outW, d->outH);
    }
    Plane &cOutU = *outputU;
    Plane &cOutV = *outputV;
    AffineMaps af;
    if (d->algo == 4) {
        // Selector: plain base + guided metadata pass. LGF is intentionally
        // delayed until w3 has identified a diagonal-edge ROI.
        {
            ScopedStageTimer timer(metrics, Stage::BuildBaseChroma);
            plainChroma(d, cb, cr, y, gm, sw, sh, cw, ch, cOutU, cOutV, metrics);
        }
        if (d->strength > 0.0) {
            if (!isFloat) {
                // Keep the original single-expression selector for integer
                // output. Materializing the guided pass in a float plane can
                // move an otherwise equivalent value across a 16-bit rounding
                // boundary, which violates Recon's numerical contract.
                LGFMaps lgf;
                {
                    ScopedStageTimer timer(metrics, Stage::BuildLGF);
                    lgf = buildLGFMaps(
                        d, y, cb, cr, cw, ch, rw, rh, metrics,
                        nullptr, 0, &workspace.scratch);
                }
                if (metrics)
                    metrics->addWork(Stage::BuildLGF, uint64_t(cw) * ch);
                if (gm.ms.w > 0)
                    for (int j = 0; j < ch; ++j)
                        for (int i = 0; i < cw; ++i) {
                            const float f = 1.0f - float(d->ms) *
                                (1.0f - gm.ms.at(i, j));
                            lgf.confU.at(i, j) *= f;
                            lgf.confV.at(i, j) *= f;
                        }

                LGCRData integerSelector = *d;
                integerSelector.algo = 2;
                integerSelector.strength = 1.0;
                ChromaJob job;
                job.srcU = &cb; job.srcV = &cr; job.srcY = &y; job.gm = &gm;
                job.dstU = &cOutU; job.dstV = &cOutV;
                job.srcLumaW = sw; job.srcLumaH = sh;
                job.rw = rw; job.rh = rh;
                job.shiftX = d->shiftX; job.shiftY = d->shiftY;
                job.d = &integerSelector;
                job.selectorMaps = &lgf;
                job.selectorStrength = float(d->strength);
                job.plainU = &cOutU;
                job.plainV = &cOutV;
                job.metrics = metrics;
                if (hasSparseWorkset)
                    job.workset = &sparseWorkset;
                {
                    ScopedStageTimer timer(metrics, Stage::ApplyGuidedCorrection);
                    reconstructChroma(job);
                }
                if (metrics)
                    metrics->addWork(Stage::ApplySelector,
                                     uint64_t(d->outW) * d->outH);
            } else {
                LGCRData d4 = *d;
                d4.algo = 2;
                d4.strength = 1.0; // fades still apply; lam applied once in blend
                const bool compressedSelector = hasSparseWorkset &&
                    !sparseWorkset.outputDenseFallback();
                Plane guidedU, guidedV, w2, w3;
                CompressedSelector selector;
                if (compressedSelector)
                    selector.resize(sparseWorkset.activeOutputPixels);
                else {
                    guidedU = Plane(d->outW, d->outH);
                    guidedV = Plane(d->outW, d->outH);
                    w2 = Plane(d->outW, d->outH);
                    w3 = Plane(d->outW, d->outH);
                }
                ChromaJob job;
                job.srcU = &cb; job.srcV = &cr; job.srcY = &y; job.gm = &gm;
                job.dstU = compressedSelector ? &cOutU : &guidedU;
                job.dstV = compressedSelector ? &cOutV : &guidedV;
                job.srcLumaW = sw; job.srcLumaH = sh;
                job.rw = rw; job.rh = rh; job.shiftX = d->shiftX; job.shiftY = d->shiftY;
                job.d = &d4;
                job.selectorStrength = float(d->strength);
                job.selectorMetadata = true;
                if (compressedSelector) {
                    job.compressedSelector = &selector;
                    job.plainU = &cOutU;
                    job.plainV = &cOutV;
                } else {
                    job.selectorW2 = &w2;
                    job.selectorW3 = &w3;
                }
                job.metrics = metrics;
                if (hasSparseWorkset)
                    job.workset = &sparseWorkset;
                {
                    ScopedStageTimer timer(metrics, Stage::ApplyGuidedCorrection);
                    reconstructChroma(job);
                }

                const auto ax = frameAxisX ? frameAxisX
                    : cachedChromaAxis(d, sw, d->outW, rw, d->shiftX);
                const auto ay = frameAxisY ? frameAxisY
                    : cachedChromaAxis(d, sh, d->outH, rh, d->shiftY);
                std::vector<uint8_t> roi(size_t(cw) * ch, 0);
                auto markRoi = [&](int ox, int oy, float selectorW3) {
                    if (selectorW3 < 1e-4f)
                        return;
                    const int cx0 = ax->chromaBilin.i0[ox];
                    const int cx1 = std::min(cx0 + 1, cw - 1);
                    const int cy0 = ay->chromaBilin.i0[oy];
                    const int cy1 = std::min(cy0 + 1, ch - 1);
                    roi[size_t(cy0) * cw + cx0] = 1;
                    roi[size_t(cy0) * cw + cx1] = 1;
                    roi[size_t(cy1) * cw + cx0] = 1;
                    roi[size_t(cy1) * cw + cx1] = 1;
                };
                if (compressedSelector) {
                    for (int oy = 0; oy < d->outH; ++oy) {
                        size_t index = sparseWorkset.outputIndexRowOffsets[oy];
                        for (size_t spanIndex = sparseWorkset.outputRowOffsets[oy];
                             spanIndex < sparseWorkset.outputRowOffsets[oy + 1]; ++spanIndex) {
                            const SparseSpan span = sparseWorkset.outputSpans[spanIndex];
                            for (int ox = span.begin; ox < span.end; ++ox, ++index)
                                markRoi(ox, oy, selector.w3[index]);
                        }
                    }
                } else if (hasSparseWorkset) {
                    for (int oy = 0; oy < d->outH; ++oy)
                        for (size_t spanIndex = sparseWorkset.outputRowOffsets[oy];
                             spanIndex < sparseWorkset.outputRowOffsets[oy + 1]; ++spanIndex) {
                            const SparseSpan span = sparseWorkset.outputSpans[spanIndex];
                            for (int ox = span.begin; ox < span.end; ++ox)
                                markRoi(ox, oy, w3.row(oy)[ox]);
                        }
                } else {
                    for (int oy = 0; oy < d->outH; ++oy)
                        for (int ox = 0; ox < d->outW; ++ox)
                            markRoi(ox, oy, w3.row(oy)[ox]);
                }
                LGFMaps lgf;
                {
                    ScopedStageTimer timer(metrics, Stage::BuildLGF);
                    lgf = buildLGFMaps(d, y, cb, cr, cw, ch, rw, rh, metrics,
                                       roi.data(), cw, &workspace.scratch);
                }
                if (metrics)
                    metrics->addWork(Stage::BuildLGF, uint64_t(std::count(
                        roi.begin(), roi.end(), uint8_t{1})));
                {
                    ScopedCpuTimer timer(metrics, CpuProfileSlot::LGFFinalize);
                    if (gm.ms.w > 0)
                        for (int j = 0; j < ch; ++j)
                            for (int i = 0; i < cw; ++i) {
                                if (roi[size_t(j) * cw + i] == 0)
                                    continue;
                                const float f = 1.0f - float(d->ms) * (1.0f - gm.ms.at(i, j));
                                lgf.confU.at(i, j) *= f;
                                lgf.confV.at(i, j) *= f;
                            }
                }
                {
                    ScopedStageTimer timer(metrics, Stage::ApplySelector);
                    if (compressedSelector)
                        blendSelectorCompressed(
                            cOutU, cOutV, selector, lgf.aU, lgf.bU, lgf.aV, lgf.bV,
                            lgf.confU, lgf.confV, y, *ax, *ay, sparseWorkset,
                            float(d->strength), metrics);
                    else
                        blendSelector(cOutU, cOutV, guidedU, guidedV,
                                      lgf.aU, lgf.bU, lgf.aV, lgf.bV,
                                      lgf.confU, lgf.confV, y, *ax, *ay, w2, w3,
                                      cw, ch, float(d->strength),
                                      hasSparseWorkset ? &sparseWorkset : nullptr, metrics);
                }
                if (metrics)
                    metrics->addWork(Stage::ApplySelector, compressedSelector
                        ? sparseWorkset.activeOutputPixels
                        : uint64_t(d->outW) * d->outH);
            }
        }
    } else if (d->algo == 6 || d->usesCompetingModels()) {
        // Constrained detail transfer: plain kernel base + g*a*(Y - P(D(Y))).
        // Low frequency and color reference come from the plain kernel; the
        // affine model only supplies the detail the plain path lost.
        const bool fuseBase = refine && !d->radial && d->kernel != Kernel::Bilinear;
        if (!fuseBase) {
            ScopedStageTimer timer(metrics, Stage::BuildBaseChroma);
            plainChroma(d, cb, cr, y, gm, sw, sh, cw, ch, cOutU, cOutV, metrics);
        }
        if (d->strength > 0.0) {
            {
                ScopedStageTimer timer(metrics, Stage::BuildAffineMaps);
                af = buildAffineMaps(
                    d, y, cb, cr, cw, ch, rw, rh, metrics, &gm,
                    hasSparseWorkset ? &sparseWorkset : nullptr,
                    &workspace.scratch);
            }
            if (metrics)
                metrics->addWork(Stage::BuildAffineMaps, uint64_t(cw) * ch);
            // These planes are dead before the full-resolution detail stage.
            // Releasing them here lets the allocator reuse their storage.
            if (!refine)
                gm.lc.clear();
            if (!needsBackProjection && !refine) {
                cb = Plane();
                cr = Plane();
            }
            {
                ScopedStageTimer timer(metrics, Stage::BuildDetail);
                buildDetailMap(d, y, cw, ch, rw, rh, af, metrics, &workspace.scratch,
                               hasSparseWorkset ? &sparseWorkset : nullptr);
            }
            if (metrics)
                metrics->addWork(Stage::BuildDetail, uint64_t(d->outW) * d->outH);
            if (!d->bm && !refine)
                y = Plane();
            const auto ax = frameAxisX ? frameAxisX
                : cachedChromaAxis(d, sw, d->outW, rw, d->shiftX);
            const auto ay = frameAxisY ? frameAxisY
                : cachedChromaAxis(d, sh, d->outH, rh, d->shiftY);
            const uint8_t *mp = nullptr;
            int mw = 0, mh = 0;
            if (hasSparseWorkset) {
                mp = sparseWorkset.mask.data();
                mw = sw;
                mh = sh;
            }
            detailTransfer(d, cOutU, cOutV, af, gm, *ax, *ay, mp, mw, mh,
                           hasSparseWorkset ? &sparseWorkset : nullptr, metrics,
                           fuseBase ? &cb : nullptr, fuseBase ? &cr : nullptr,
                           streamTensor ? &y : nullptr);
            if (metrics)
                metrics->addWork(Stage::ApplyDetailTransfer,
                                 uint64_t(d->outW) * d->outH);
            if (refine) {
                af.aU.clear();
                af.aV.clear();
                af.g.clear();
                af.rng.clear();
                af.detail.clear();
                gm.jxx.clear();
                gm.jxy.clear();
                gm.jyy.clear();
                gm.ms.clear();
            } else {
                af = AffineMaps();
            }
        }
    } else if (d->strength == 0.0 && !d->temporalGuided) {
        // Pure kernel A/B reference
        ScopedStageTimer timer(metrics, Stage::BuildBaseChroma);
        plainChroma(d, cb, cr, y, gm, sw, sh, cw, ch, cOutU, cOutV, metrics);
    } else {
        // algo=2 guided path. Sparse mode: plain kernel everywhere, guided
        // correction only where luma structure makes it worthwhile.
        CompressedChromaHull plainHull;
        const bool reusePlainHull = hasSparseWorkset &&
            !sparseWorkset.outputDenseFallback() && !d->radial &&
            d->kernel != Kernel::Bilinear;
        if (hasSparseWorkset) {
            if (reusePlainHull)
                plainHull.resize(sparseWorkset.activeOutputPixels);
            {
                ScopedStageTimer timer(metrics, Stage::BuildBaseChroma);
                plainChroma(
                    d, cb, cr, y, gm, sw, sh, cw, ch, cOutU, cOutV, metrics,
                    reusePlainHull ? &plainHull : nullptr,
                    reusePlainHull ? &sparseWorkset : nullptr);
            }
        }
        TemporalWindow window(vsapi);
        std::vector<TemporalNbr> neighbors;
        if (radius) {
            ScopedCpuTimer timer(metrics, CpuProfileSlot::MotionSearch);
            window.load(d->node, src, n, d->viIn->numFrames, radius, frameCtx);
            neighbors.reserve(window.frames.size());
            Plane ny;
            for (const auto &other : window.frames) {
                // The guided kernel consumes actual neighboring samples on
                // the same chroma lattice. A changed siting invalidates it.
                double sx = -0.5, sy = 0.;
                chromaSiting(sx, sy, false, fmt, other.frame, vsapi);
                if (!d->locSet && (sx != d->shiftX || sy != d->shiftY)) continue;
                auto &nb = neighbors.emplace_back();
                readInputPlane(ny, other.frame, 0, sw, sh, fmt, vsapi);
                readInputPlane(nb.u, other.frame, 1, cw, ch, fmt, vsapi);
                readInputPlane(nb.v, other.frame, 2, cw, ch, fmt, vsapi);
                blockMatch(y, ny, nb.block, d->tsearch, float(d->tsad), nb.mvx, nb.mvy,
                           nb.tconf, nb.bw, nb.bh);
                applyChromaConsistency(cb, cr, nb.u, nb.v, sw, sh, nb.block,
                                       nb.mvx, nb.mvy, nb.bw, nb.bh, nb.tconf);
                nb.lc = buildLcMap(ny, cw, ch, rw, rh, d->shiftX, d->shiftY);
            }
        }
        ChromaJob job;
        if (!neighbors.empty()) job.nbrs = &neighbors;
        job.srcU = &cb;
        job.srcV = &cr;
        job.srcY = &y;
        job.gm = &gm;
        job.dstU = &cOutU;
        job.dstV = &cOutV;
        job.srcLumaW = sw;
        job.srcLumaH = sh;
        job.rw = rw;
        job.rh = rh;
        job.shiftX = d->shiftX;
        job.shiftY = d->shiftY;
        job.d = d;
        job.metrics = metrics;
        if (hasSparseWorkset) {
            job.workset = &sparseWorkset;
            job.plainU = &cOutU;
            job.plainV = &cOutV;
            if (reusePlainHull)
                job.plainHull = &plainHull;
        }
        {
            ScopedStageTimer timer(metrics, Stage::ApplyGuidedCorrection);
            reconstructChroma(job);
        }
    }
    if (d->bm) {
        ScopedStageTimer timer(metrics, Stage::ApplyCollaborativeFilter);
        collaborativeChromaFilter(y, cOutU, cOutV, float(d->sigma), metrics);
    }

    // The estimator reads only the source. A vetoed frame needs neither
    // the refinement activity map nor a guard against BP restoring fringes.
    BPEstimate model;
    if (needsBackProjection) {
        ScopedStageTimer timer(metrics, Stage::BackProject);
        ScopedCpuTimer estimateTimer(metrics, CpuProfileSlot::V4Estimate);
        model = estimateDegradation(*d, y, cb, cr);
    }
    const bool applyBP = needsBackProjection && model.gain > 0;
    Plane activity;
    if (refine) {
        ScopedStageTimer timer(metrics, Stage::ApplyGuidedCorrection);
        refineCompetingModels(applyBP && d->adaptiveBP ? &activity : nullptr,
                              *d, y, cb, cr, cOutU, cOutV, gm.lc, af,
                              hasSparseWorkset ? &sparseWorkset : nullptr, &workspace.scratch, metrics);
        if (metrics)
            metrics->addWork(Stage::ApplyGuidedCorrection,
                             hasSparseWorkset ? sparseWorkset.activeOutputPixels
                                              : uint64_t(d->outW) * d->outH);
    }

    FringeMask fringeMask;
    if (d->fringe || (d->fringeBP && applyBP)) {
        ScopedStageTimer timer(metrics, Stage::ApplyGuidedCorrection);
        ScopedCpuTimer detectTimer(metrics, CpuProfileSlot::FringeDetect);
        detectFringe(y, cOutU, cOutV, cb, cr, d->shiftX, d->shiftY, fringeMask);
    }

    // Back-projection data consistency: re-downsample the reconstruction and
    // return a fraction of the residual, D_h(C + delta) ~= C_src.
    bool packedByBP = false;
    if (needsBackProjection) {
        ScopedStageTimer timer(metrics, Stage::BackProject);
        if (d->bpKernel != BPKernel::Area) {
            vsapi->mapSetFloat(props, "_LGCR_bp_lanczos", model.lanczos, maReplace);
            vsapi->mapSetFloat(props, "_LGCR_bp_triangle", model.triangle, maReplace);
            vsapi->mapSetFloat(props, "_LGCR_bp_confidence", model.gain, maReplace);
        }
        if (applyBP) {
            BPOutput16 packed{};
            packedByBP = !isFloat && fmt->bitsPerSample == 16;
            if (packedByBP) {
                if (!fringeMask.empty())
                    packed.fringe = &fringeMask;
                for (int p = 0; p < 2; ++p) {
                    packed.plane[p] = vsapi->getWritePtr(dst, p + 1);
                    packed.stride[p] = vsapi->getStride(dst, p + 1);
                }
            }
            backProject(model, activity, cOutU, cOutV, cb, cr, *d, &workspace.scratch, metrics,
                        packedByBP ? &packed : nullptr);
        }
        if (metrics)
            metrics->addWork(Stage::BackProject, 2 * uint64_t(cw) * ch, 8 * uint64_t(cw) * ch);
    }

    // Work on the final chroma so the consistency step cannot undo the correction.
    if (!packedByBP && !fringeMask.empty()) {
        ScopedStageTimer timer(metrics, Stage::ApplyGuidedCorrection);
        applyFringe(fringeMask, cOutU, cOutV, d->fringeBP, d->fringe);
    }

    if (!packedByBP && (!isFloat || d->bm)) {
        ScopedStageTimer timer(metrics, Stage::ConvertOutput);
        for (int p = 0; p < 2; ++p) {
            const Plane &cOut = (p == 0) ? cOutU : cOutV;
            const double outScale = isFloat ? 1.0 : double((1 << fmt->bitsPerSample) - 1);
            const double outOffset = isFloat ? 0.0 : 0.5 * outScale; // zero-centered -> neutral
            if (isFloat)
                floatToPlane<float>(cOut, vsapi->getWritePtr(dst, p + 1), vsapi->getStride(dst, p + 1),
                                    d->outW, d->outH, 1.0, 0.0, -1e30f, 1e30f);
            else if (fmt->bytesPerSample == 1)
                floatToPlane<uint8_t>(cOut, vsapi->getWritePtr(dst, p + 1), vsapi->getStride(dst, p + 1),
                                      d->outW, d->outH, outScale, outOffset, 0, 255);
            else
                floatToPlane<uint16_t>(cOut, vsapi->getWritePtr(dst, p + 1), vsapi->getStride(dst, p + 1),
                                       d->outW, d->outH, outScale, outOffset,
                                       0, uint16_t((1 << fmt->bitsPerSample) - 1));
        }
    }

    if (metrics) {
        // Fused P16 conversion still processes both planes. Its time belongs to BP.
        if (!isFloat || d->bm)
            metrics->addWork(Stage::ConvertOutput, 2 * uint64_t(d->outW) * d->outH);
        const auto totalNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - frameStart).count();
        writeProfile(dst, *metrics, static_cast<uint64_t>(totalNs), vsapi, packedByBP);
    }

    vsapi->freeFrame(src);
    return dst;
}

static void VS_CC lgcrFree(void *instanceData, VSCore *, const VSAPI *vsapi) {
    LGCRData *d = static_cast<LGCRData *>(instanceData);
    vsapi->freeNode(d->node);
    delete d;
}

template <bool temporal>
static void VS_CC lgcrCreate(const VSMap *in, VSMap *out, void *, VSCore *core,
                             const VSAPI *vsapi) {
    auto d = std::make_unique<LGCRData>();
    FloatOptions read{in, vsapi};
    int err = 0;

    d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
    d->viIn = vsapi->getVideoInfo(d->node);
    const VSVideoFormat *fmt = &d->viIn->format;

    auto fail = [&](const char *msg) {
        vsapi->mapSetError(out, msg);
        vsapi->freeNode(d->node);
    };

    if (fmt->colorFamily != cfYUV || (fmt->sampleType == stFloat && fmt->bitsPerSample != 32)) {
        fail("LGCR: input must be planar YUV (8-16 bit int or 32 bit float)");
        return;
    }
    if (fmt->subSamplingW > 1 || fmt->subSamplingH > 1) {
        fail("LGCR: only 4:4:4 / 4:2:2 / 4:2:0 input is supported");
        return;
    }
    if (d->viIn->width == 0 || d->viIn->height == 0) {
        fail("LGCR: constant input dimensions required");
        return;
    }

    d->outW = vsapi->mapGetIntSaturated(in, "width", 0, &err);
    if (err) d->outW = d->viIn->width;
    d->outH = vsapi->mapGetIntSaturated(in, "height", 0, &err);
    if (err) d->outH = d->viIn->height;
    if (d->outW <= 0 || d->outH <= 0) {
        fail("LGCR: invalid width/height");
        return;
    }

    const int algorithm = vsapi->mapGetIntSaturated(in, "algo", 0, &err);
    if (!err) d->algo = algorithm;
    else if (temporal) d->algo = 2;
    if (temporal && (d->algo != 2 && d->algo != 6 && !d->usesCompetingModels())) {
        fail("TRecon: algo must be 2, 6, 7 or 8");
        return;
    }
    if (d->algo != 2 && d->algo != 4 && d->algo != 6 && !d->usesCompetingModels()) {
        fail("LGCR: algo must be 2 (guided), 4 (selector), 6 (detail transfer), 7 (competing models) or 8 (fringe protection)");
        return;
    }
    // Preserve the historical Lanczos shorthand Recon(src, taps=N)
    // and the original kernel for scripts that pin an older algorithm.
    const bool v4 = d->usesCompetingModels();
    const bool defaultSpline = v4 && vsapi->mapNumElements(in, "taps") <= 0;
    const auto k = stringOption(in, vsapi, "kernel", defaultSpline ? "spline36" : "lanczos");
    if (k == "bilinear") {
        d->kernel = Kernel::Bilinear;
        d->support = 1.0;
    } else if (k == "bicubic") {
        d->kernel = Kernel::Bicubic;
        d->support = 2.0;
        d->kp1 = read("b", 0.0);
        d->kp2 = read("c", 0.6);
    } else if (k == "lanczos") {
        d->kernel = Kernel::Lanczos;
        const int64_t taps = vsapi->mapGetIntSaturated(in, "taps", 0, &err);
        const int64_t checkedTaps = err ? 3 : taps;
        if (checkedTaps < 1 || checkedTaps > 64) {
            fail("LGCR: lanczos taps must be in the range 1..64");
            return;
        }
        d->kp1 = double(checkedTaps);
        d->support = d->kp1;
    } else if (k == "spline16") {
        d->kernel = Kernel::Spline16;
        d->support = 2.0;
    } else if (k == "spline36") {
        d->kernel = Kernel::Spline36;
        d->support = 3.0;
    } else if (k == "jinc") {
        d->kernel = Kernel::Jinc;
        d->radial = true;
        const int64_t taps = vsapi->mapGetIntSaturated(in, "taps", 0, &err);
        const int64_t checkedTaps = err ? 3 : taps;
        if (checkedTaps < 1 || checkedTaps > 64) {
            fail("LGCR: jinc taps must be in the range 1..64");
            return;
        }
        d->kp1 = double(checkedTaps);
        d->support = d->kp1;
        // Radial profile LUT, 1024 entries per unit distance
        const int n = static_cast<int>(d->support * 1024) + 2;
        d->lut.resize(n);
        for (int i = 0; i < n; ++i)
            d->lut[i] = static_cast<float>(jincWindowed(double(i) / 1024.0, d->support));
        d->lutScale = 1024.0f;
    } else {
        fail("LGCR: kernel must be \"bilinear\", \"bicubic\", \"lanczos\", \"spline16\", \"spline36\" or \"jinc\"");
        return;
    }
    d->taps = 2 * static_cast<int>(std::ceil(d->support));

    d->strength = read("strength", 0.8);
    d->sigma = read("sigma", 0.01);
    d->sratio = read("sratio", 0.15);
    if (temporal) {
        d->temporalGuided = d->algo == 2;
        d->trad = vsapi->mapGetIntSaturated(in, "trad", 0, &err);
        if (err) d->trad = 1;
        d->tsearch = vsapi->mapGetIntSaturated(in, "tsearch", 0, &err);
        if (err) d->tsearch = 6;
        d->tsad = read("tsad", .02);
        const float sad = static_cast<float>(d->tsad);
        if (d->viIn->numFrames < 1 || d->trad < 0 || d->trad > TemporalWindow::maxRadius ||
            d->tsearch < 0 || d->tsearch > 64 || sad <= 0 ||
            !std::isnormal(sad * sad)) {
            fail("TRecon: known frame count, trad=0..8, tsearch=0..64 and tsad>0 required");
            return;
        }
    }
    d->sdb = read("sdb", 3.0);
    d->stretch = read("stretch", 1.0);
    d->gsigma = read("gsigma", 2.5);
    d->rescue = read("rescue", 1.0);
    {
        const int64_t ridgeInt = vsapi->mapGetIntSaturated(in, "ridge", 0, &err);
        d->ridge = err ? true : (ridgeInt != 0);
        const int64_t ce = vsapi->mapGetIntSaturated(in, "cedge", 0, &err);
        d->cedge = err ? false : (ce != 0);
    }
    d->ms = read("ms", 1.0);
    d->qgate = read("qgate", 1.0);
    d->arMargin = read("ar", 0.0);
    d->reg = read("reg", 0.005);

    if (vsapi->mapNumElements(in, "loc") > 0) {
        const auto l = stringOption(in, vsapi, "loc", "");
        if (l == "left") d->shiftX = -0.5;
        else if (l == "center") d->shiftX = 0.0;
        else {
            fail("LGCR: loc must be \"left\" or \"center\"");
            return;
        }
        d->locSet = true;
    } else {
        d->shiftX = -0.5; // MPEG-2 style horizontal siting (may be overridden
    }                     // per-frame by the _ChromaLocation prop)
    {
        const int64_t sp = vsapi->mapGetIntSaturated(in, "sparse", 0, &err);
        d->sparse = err ? !(temporal && d->algo == 2) : (sp != 0);
        const int64_t bm = vsapi->mapGetIntSaturated(in, "bm", 0, &err);
        d->bm = err ? false : (bm != 0);
    }
    auto flag = [&](const char *key, bool fallback) {
        const int64_t value = vsapi->mapGetIntSaturated(in, key, 0, &err);
        return err ? fallback : value != 0;
    };
    d->fringe = flag("fringe", d->algo == 8);
    d->fringeBP = flag("fringebp", d->fringe);
    d->area = flag("area", v4);
    d->soft = flag("soft", true);
    d->texture = flag("texture", true);
    d->fallback = flag("fallback", true);
    d->adaptiveBP = flag("abp", v4);
    const auto backend = stringOption(in, vsapi, "backend", "cpu");
    const bool vulkan = backend == "vulkan";
    if (vulkan && !v4) {
        fail("LGCR: Vulkan requires algo=7 or 8");
        return;
    }
#if !LGCR_ENABLE_VULKAN
    if (vulkan) {
        fail("LGCR: Vulkan requested without Vulkan support (build with -Dvulkan=true)");
        return;
    }
#endif
    if (backend != "cpu" && backend != "cuda" && !vulkan) {
        fail("LGCR: backend must be cpu, cuda or vulkan");
        return;
    }
    if (backend == "cuda") {
#if LGCR_ENABLE_CUDA
        if (!v4) {
            fail("LGCR: CUDA requires algo=7 or 8");
            return;
        }
        d->cudaRequested = true;
#else
        fail("LGCR: CUDA requested without CUDA support (build with -Dcuda=true)");
        return;
#endif
    }
    d->bpFrame = flag("bpframe", true);
    d->bpSoft = flag("bpsoft", true);
    d->bpLocal = flag("bplocal", true);
    d->bpBleed = flag("bpbleed", true);
    const auto model = stringOption(in, vsapi, "bpkernel", v4 ? "adaptive" : "area");
    if (model == "area") d->bpKernel = BPKernel::Area;
    else if (model == "lanczos") d->bpKernel = BPKernel::Lanczos;
    else if (model == "triangle") d->bpKernel = BPKernel::Triangle;
    else if (model == "mix") d->bpKernel = BPKernel::Mix;
    else if (model == "adaptive") d->bpKernel = BPKernel::Adaptive;
    else if (model == "auto") d->bpKernel = BPKernel::Auto;
    else if (model == "fit") d->bpKernel = BPKernel::Fit;
    else if (model == "hard") d->bpKernel = BPKernel::Hard;
    else {
        fail("LGCR: bpkernel must be area, lanczos, triangle, mix, auto, adaptive, fit or hard");
        return;
    }
    if (!d->usesCompetingModels() && d->bpKernel != BPKernel::Area) {
        fail("LGCR: non-area bpkernel requires algo=7 or 8");
        return;
    }
    // Fade the implicit correction to zero with guidance. An explicit
    // BP gain remains independent, including at strength=0.
    d->bp = read("bp", v4 ? std::min(d->strength / 0.8, 1.0) : 0.0);
    if (fmt->subSamplingW == 0)
        d->shiftX = 0.0;
    if (fmt->subSamplingH == 0)
        d->shiftY = 0.0;

    if (!read.valid) {
        fail("LGCR: floating-point parameters must be finite and fit in FP32");
        return;
    }
    if (d->strength < 0.0 || d->strength > 1.0 || d->sigma <= 0.0 || d->sratio <= 0.0 ||
        d->sdb <= 0.0 || d->stretch < 0.0 || d->gsigma <= 0.0 || d->reg <= 0.0 ||
        d->bp < 0.0 || d->bp > 1.0 || d->ms < 0.0 || d->ms > 1.0 ||
        d->qgate < 0.0 || d->qgate > 1.0 || d->rescue < 0.0 || d->rescue > 1.0) {
        fail("LGCR: invalid parameter range (need 0<=strength/rescue<=1, 0<=bp/ms/qgate<=1, "
             "sigma/sratio/sdb/gsigma/reg>0, stretch>=0)");
        return;
    }

    // Output video info: YUV444, same depth/type
    d->viOut = *d->viIn;
    d->viOut.width = d->outW;
    d->viOut.height = d->outH;
    if (!vsapi->queryVideoFormat(&d->viOut.format, cfYUV, fmt->sampleType,
                                 fmt->bitsPerSample, 0, 0, core)) {
        fail("LGCR: failed to query 4:4:4 output format");
        return;
    }

    if ((d->fringe || d->fringeBP) &&
        (!v4 || d->strength <= 0 || fmt->subSamplingW != 1 || fmt->subSamplingH != 1 ||
         d->outW != d->viIn->width || d->outH != d->viIn->height)) {
        fail("LGCR: experimental fringe correction requires algo=7 or 8, same-size 420 and strength>0");
        return;
    }
    if ((d->cudaRequested || vulkan) && (d->kernel != Kernel::Spline36 || !d->area || !d->soft || !d->fallback ||
                      !d->texture || d->strength <= 0 || fmt->subSamplingW != 1 ||
                      fmt->subSamplingH != 1 || d->outW != d->viIn->width || d->outH != d->viIn->height)) {
        fail("LGCR: CUDA and Vulkan require same-size 420 algo 7 or 8 with Spline36, strength>0 "
             "and area, soft, fallback and texture enabled");
        return;
    }
    // Keep the published selector reproducible for scripts that explicitly
    // request it. Never reuse its ID or change their output silently.
    if (d->algo == 4) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set(std::memory_order_relaxed))
            vsapi->logMessage(mtWarning, "LGCR Recon algo=4 is deprecated and retained for reproduction. "
                                        "Use algo=7 for new scripts.", core);
    }
    const bool fuse = temporal && d->algo != 2 && d->trad && d->strength > 0 && d->viIn->numFrames > 1;
#ifdef LGCR_GPU_IO
    // Older hosts end their API table before getNodeResidency. They can
    // still run either GPU backend using ordinary host frames.
    d->resident = vsapi->getAPIVersion() >= VS_MAKE_VERSION(4, 3) &&
                  vsapi->getNodeResidency(d->node) == nrGPU;
    if (d->resident) {
        VSCoreInfo info{};
        vsapi->getCoreInfo(core, &info);
        if (info.core < 81) {
            fail("LGCR: external GPU frame handoff requires R81 or later");
            return;
        }
        if ((!d->cudaRequested && !vulkan) || d->needsHostEstimate()) {
            fail("LGCR: GPU frames require backend='cuda' or 'vulkan' with adaptive or fixed BP or bp=0");
            return;
        }
    }
#endif
    // Host GPU filters keep reconstructed neighbors in a small device cache.
    // With R81 the core already caches resident 4:4:4 frames for us.
    std::shared_ptr<VulkanBackend> vkTemporal;
#if LGCR_ENABLE_VULKAN
    if (vulkan) {
        try {
            if (fuse) {
                vkTemporal = makeVulkanBackend(*d, core, vsapi, true);
                if (vkTemporal && !d->resident) {
                    createTemporalFilter(out, d->node, *d, profilingEnabled(), core, vsapi, {},
                                         std::move(vkTemporal));
                    return;
                }
            }
            // A host TRecon that found no device uses the CPU for both
            // passes. Avoid probing the same unavailable driver twice.
            if (!fuse || d->resident)
                d->vulkan = makeVulkanBackend(*d, core, vsapi, false);
        } catch (const std::exception &e) {
            fail((std::string("LGCR Vulkan: ") + e.what()).c_str());
            return;
        }
    }
#endif
    std::shared_ptr<CudaTemporal> gpu;
#if LGCR_ENABLE_CUDA
    if (d->cudaRequested) {
        // Host frames can use the CPU for both passes. A resident frame
        // cannot be read by the CPU without an explicit download.
        if (const char *error = setupCudaV4(*d); error && d->resident) {
            fail(error);
            return;
        }
    }
    if (fuse && d->cudaV4) {
        gpu = makeCudaTemporal(*d);
        if (d->resident && !gpu) {
            fail("TRecon: resident frames require an available CUDA device");
            return;
        }
        if (!d->resident && gpu) {
            createTemporalFilter(out, d->node, *d, profilingEnabled(), core, vsapi, std::move(gpu));
            return;
        }
    }
#endif
    LGCRData *data = d.release();
    VSFilterDependency deps[] = {{data->node, data->resident ? rpStrictSpatial : rpGeneral}};
#ifdef LGCR_GPU_IO
    if (data->resident && !fuse) {
        vsapi->createVideoFilterEx(out, "LGCR", &data->viOut, lgcrGetFrame, lgcrFree,
                                   fmParallel, ffGPUOutput, deps, 1, data, core);
        return;
    }
#endif
    if (fuse) {
        VSNode *spatial;
#ifdef LGCR_GPU_IO
        if (data->resident)
            spatial = vsapi->createVideoFilterEx2("LGCR", &data->viOut, lgcrGetFrame, lgcrFree,
                                                  fmParallel, ffGPUOutput, deps, 1, data, core);
        else
#endif
            spatial = vsapi->createVideoFilter2("LGCR", &data->viOut, lgcrGetFrame, lgcrFree,
                                                fmParallel, deps, 1, data, core);
        if (!spatial) {
            vsapi->mapSetError(out, "TRecon: could not create spatial reconstruction");
            return;
        }
        // Each cached R81 frame may also retain an exportable copy. Start
        // with the reference window plus four frames for parallel requests,
        // leaving the core free to shrink the cache under memory pressure.
        if (data->resident)
            vsapi->setCacheOptions(spatial, 0, std::min(2 * data->trad + 5, data->viOut.numFrames), -1);
        createTemporalFilter(out, spatial, *data, profilingEnabled(), core, vsapi, std::move(gpu),
                             std::move(vkTemporal));
        return;
    }
    vsapi->createVideoFilter(out, temporal ? "TRecon" : "LGCR", &data->viOut, lgcrGetFrame, lgcrFree,
                             fmParallel, deps, 1, data, core);
}

VS_EXTERNAL_API(void)
VapourSynthPluginInit2(VSPlugin *plugin, const VSPLUGINAPI *vspapi) {
    // The :all modifier and GPU filter flags arrived together in API 4.3.
    // Negotiate per host so the same binary also loads on Classic and R78.
#ifdef LGCR_GPU_IO
    const bool gpuFrames = vspapi->getAPIVersion() >= VS_MAKE_VERSION(4, 3);
#else
    constexpr bool gpuFrames = false;
#endif
    const std::string clip = gpuFrames ? "clip:vnode:all;" : "clip:vnode;";
    vspapi->configPlugin("dev.bsflab.lgcr" LGCR_SUFFIX, "lgcr" LGCR_SUFFIX,
                         "Luma-guided chroma reconstruction with direction-aware kernels",
                         VS_MAKE_VERSION(LGCR_VERSION_MAJOR, LGCR_VERSION_MINOR),
                         gpuFrames ? VS_MAKE_VERSION(4, 3) : VS_MAKE_VERSION(4, 0), 0, plugin);
    const std::string recon = clip +
        "width:int:opt;height:int:opt;kernel:data:opt;taps:int:opt;algo:int:opt;"
        "b:float:opt;c:float:opt;strength:float:opt;sigma:float:opt;sratio:float:opt;"
        "sdb:float:opt;stretch:float:opt;gsigma:float:opt;rescue:float:opt;ridge:int:opt;cedge:int:opt;ar:"
        "float:opt;reg:float:opt;loc:data:opt;sparse:int:opt;bp:float:opt;ms:float:opt;qgate:float:opt;bm:"
        "int:opt;"
        "area:int:opt;soft:int:opt;texture:int:opt;fallback:int:opt;abp:int:opt;bpkernel:data:opt;"
        "bpframe:int:opt;bpsoft:int:opt;bplocal:int:opt;bpbleed:int:opt;backend:data:opt;"
        "fringe:int:opt;fringebp:int:opt";
    vspapi->registerFunction("Recon", recon.c_str(), clip.c_str(), lgcrCreate<false>, nullptr, plugin);
    vspapi->registerFunction(
        "Sharpen",
        "clip:vnode;alpha:float:opt;sigma:float:opt;sratio:float:opt;"
        "gspatial:float:opt;ar:float:opt",
        "clip:vnode", sharpenCreate, nullptr, plugin);
    const std::string temporal = clip +
        "strength:float:opt;sigma:float:opt;sratio:float:opt;sdb:float:opt;"
        "gsigma:float:opt;stretch:float:opt;ar:float:opt;ridge:int:opt;sparse:int:opt;ms:float:opt;"
        "trad:int:opt;tsearch:int:opt;tsad:float:opt;bm:int:opt;"
        "algo:int:opt;kernel:data:opt;loc:data:opt;bp:float:opt;bpkernel:data:opt;"
        "fringe:int:opt;fringebp:int:opt;backend:data:opt";
    vspapi->registerFunction("TRecon", temporal.c_str(), clip.c_str(), lgcrCreate<true>, nullptr, plugin);
    registerDownsample(plugin, vspapi);
}
