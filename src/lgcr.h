// LGCR — Luma-Guided Chroma Reconstruction: shared declarations.
// See plugin.cpp for the pipeline overview and README.md for the algorithm
// documentation and the design-decision history.
#pragma once

#include <VapourSynth4.h>
#include <VSHelper4.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pipeline.h"
#include "backend.h"

#ifndef LGCR_SUFFIX
#define LGCR_SUFFIX ""
#endif
#ifndef LGCR_ENABLE_VULKAN
#define LGCR_ENABLE_VULKAN 0
#endif

namespace lgcr {

// VS data properties are byte strings. Compare the entire option, including
// any embedded NUL, so a valid prefix cannot hide an invalid suffix.
inline std::string stringOption(const VSMap *in, const VSAPI *api, const char *key, const char *fallback) {
    int error;
    const char *value = api->mapGetData(in, key, 0, &error);
    if (error) return fallback;
    return std::string(value, api->mapGetDataSize(in, key, 0, nullptr));
}

struct GeometryCache;
std::shared_ptr<GeometryCache> makeGeometryCache();
class FrameWorkspacePool;
std::shared_ptr<FrameWorkspacePool> makeFrameWorkspacePool();

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

enum class Kernel { Bilinear, Bicubic, Lanczos, Spline16, Spline36, Jinc };

enum class DownsampleKernel { Spline36, Lanczos3, Binomial };

// Jinc is radially symmetric and evaluated through a 1D profile LUT.
inline bool kernelIsRadial(Kernel k) { return k == Kernel::Jinc; }

inline constexpr double pi = 3.14159265358979323846;

inline double sinc(double x) {
    if (std::fabs(x) < 1e-8)
        return 1.0;
    x *= pi;
    return std::sin(x) / x;
}

inline double kernelEval(Kernel k, double x, double p1, double p2) {
    x = std::fabs(x);
    switch (k) {
    case Kernel::Bilinear:
        return x < 1.0 ? 1.0 - x : 0.0;
    case Kernel::Bicubic: {
        // Keys family, p1 = B, p2 = C
        const double b = p1, c = p2;
        if (x < 1.0)
            return ((12 - 9 * b - 6 * c) * x * x * x + (-18 + 12 * b + 6 * c) * x * x + (6 - 2 * b)) / 6.0;
        if (x < 2.0)
            return ((-b - 6 * c) * x * x * x + (6 * b + 30 * c) * x * x + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6.0;
        return 0.0;
    }
    case Kernel::Lanczos:
        return x < p1 ? sinc(x) * sinc(x / p1) : 0.0;
    case Kernel::Spline16:
        // fmtconv coefficients
        if (x < 1.0)
            return ((x - 9.0 / 5.0) * x - 1.0 / 5.0) * x + 1.0;
        if (x < 2.0)
            return ((-1.0 / 3.0 * (x - 1.0) + 4.0 / 5.0) * (x - 1.0) - 7.0 / 15.0) * (x - 1.0);
        return 0.0;
    case Kernel::Spline36:
        if (x < 1.0)
            return ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0;
        if (x < 2.0)
            return ((-6.0 / 11.0 * (x - 1.0) + 270.0 / 209.0) * (x - 1.0) - 156.0 / 209.0) * (x - 1.0);
        if (x < 3.0)
            return ((1.0 / 11.0 * (x - 2.0) - 45.0 / 209.0) * (x - 2.0) + 26.0 / 209.0) * (x - 2.0);
        return 0.0;
    case Kernel::Jinc:
        break; // handled via LUT (see jincWindowed / LGCRData::lut)
    }
    return 0.0;
}

// Normalized jinc: 2*J1(pi*x)/(pi*x), windowed by a sinc lobe (jinc-lanczos)
inline double jincWindowed(double x, double taps) {
    x = std::fabs(x);
    if (x >= taps)
        return 0.0;
    if (x < 1e-8)
        return sinc(x / taps);
    const double z = pi * x;
#ifdef __APPLE__
    // Apple's libc++ lacks the C++17 special functions. Darwin's libm
    // provides the same order-one Bessel function directly.
    const double j = ::j1(z);
#else
    const double j = std::cyl_bessel_j(1.0, z);
#endif
    return (2.0 * j / z) * sinc(x / taps);
}

inline double kernelSupport(Kernel k, double p1) {
    switch (k) {
    case Kernel::Bilinear: return 1.0;
    case Kernel::Bicubic:  return 2.0;
    case Kernel::Lanczos:  return p1;
    case Kernel::Spline16: return 2.0;
    case Kernel::Spline36: return 3.0;
    case Kernel::Jinc:     return p1;
    }
    return 1.0;
}

// ---------------------------------------------------------------------------
// Filter data
// ---------------------------------------------------------------------------

enum class BPKernel { Area, Lanczos, Triangle, Mix, Auto, Fit, Hard, Adaptive };

struct BPEstimate {
    float lanczos = 0;
    float triangle = 0;
    float gain = 1;
};

struct CudaV4;
struct VulkanBackend;
struct LGCRData {
    std::shared_ptr<CudaV4> cudaV4;
    std::shared_ptr<VulkanBackend> vulkan;
    bool cudaRequested = false; // Keep fallback diagnostics when no CUDA image can be loaded.
    bool resident = false;
    VSNode *node = nullptr;
    const VSVideoInfo *viIn = nullptr;
    VSVideoInfo viOut{};

    int outW = 0, outH = 0;          // output (luma) dimensions
    Kernel kernel = Kernel::Spline36;
    double kp1 = 3.0, kp2 = 0.6;     // lanczos taps / bicubic b,c
    int taps = 6;                    // support width in taps (even)
    double support = 3.0;
    bool radial = false;             // jinc: 2D radially symmetric kernel
    std::vector<float> lut;          // radial kernel profile (jinc-lanczos)
    float lutScale = 0.0f;           // LUT entries per unit distance

    double strength = 0.8;           // lambda0
    double sigma = 0.01;             // luminance similarity sigma floor (normalized)
    double sratio = 0.15;            // adaptive sigma = max(sigma, sratio * window luma range)
    double sdb = 3.0;                // sigma multiplier (x window range) on ramps vs steps
    double reg = 0.005;              // algo=4/6 regression regularization (normalized units)
    double stretch = 1.0;            // along-edge support stretch (0 = isotropic)
    double gsigma = 2.5;             // guided-bump width sigma (luma px)
    double rescue = 1.0;             // phase-zero additive rescue scale [0,1]
    int algo = 7;                    // 2=guided, 4=hybrid selector, 6=detail transfer, 7=competing models, 8=fringe protection
    bool ridge = true;               // thin-line (ridge) detection (algo 2/4)
    bool cedge = false;              // EXPERIMENTAL: wide-chroma-transition fade (off, see README)
    double ms = 1.0;                 // mutual-structure gate strength (algo 2/4/6, TRecon)
    double qgate = 1.0;              // algo=6 affine-credibility gate strength [0,1]
    bool sparse = true;              // sparse correction: guide only near luma structure
    bool area = false;             // pixel coverage instead of half-open footprint
    bool soft = true;              // algo7: test the soft-edge alternative
    bool texture = true;           // algo7: reject inconsistent gradient directions
    bool fallback = true;          // fade to the Algo 6 base on evidence of chroma blur
    BPKernel bpKernel = BPKernel::Area;
    bool needsHostEstimate() const {
        return bp > 0 && (bpKernel == BPKernel::Auto || bpKernel == BPKernel::Fit ||
                          bpKernel == BPKernel::Hard);
    }
    bool bpFrame = true, bpSoft = true, bpLocal = true, bpBleed = true; // adaptive model only
    bool usesCompetingModels() const { return algo == 7 || algo == 8; }
    bool fringe = false;            // suppress complementary fringes on bright lines
    bool fringeBP = false;          // limit reinforcing updates on the reconstructed grid
    bool adaptiveBP = false;       // attenuate unreliable LR residuals jointly in U/V
    bool locSet = false;             // loc param explicitly given (else read _ChromaLocation)
    double bp = 0.0;                 // back-projection data-consistency gain (420 same-size)
    bool bm = false;                 // optional BM3D-style collaborative chroma refinement
    bool temporalGuided = false;     // Preserve Algo 2 TRecon accumulation, even at strength=0
    int trad = 0;                    // TRecon defaults to one frame on each side
    int tsearch = 6;                 // TRecon: ME search range (luma px, integer)
    double tsad = 0.02;              // TRecon: ME SAD-per-pixel confidence scale
    double arMargin = 0.0;           // anti-ringing hull margin (<0 disables)
    double shiftX = -0.5;            // src chroma siting, luma units ("left")
    double shiftY = 0.0;             // vertical siting (from _ChromaLocation / loc)
    // Shared across frame requests, including temporary per-frame siting
    // copies. The cache is filter-instance local and internally locked.
    std::shared_ptr<GeometryCache> geometryCache = makeGeometryCache();
    std::shared_ptr<FrameWorkspacePool> workspacePool = makeFrameWorkspacePool();
};

// ---------------------------------------------------------------------------
// Small float plane helper
// ---------------------------------------------------------------------------

template <class T>
struct NoInitAllocator {
    using value_type = T;

    NoInitAllocator() noexcept = default;
    template <class U>
    NoInitAllocator(const NoInitAllocator<U> &) noexcept {}

    T *allocate(size_t count) {
        return std::allocator<T>{}.allocate(count);
    }
    void deallocate(T *pointer, size_t count) noexcept {
        std::allocator<T>{}.deallocate(pointer, count);
    }
    template <class U>
    void construct(U *pointer) {
        ::new (static_cast<void *>(pointer)) U;
    }
    template <class U, class... Args>
    void construct(U *pointer, Args &&...args) {
        ::new (static_cast<void *>(pointer)) U(std::forward<Args>(args)...);
    }
    template <class U>
    struct rebind { using other = NoInitAllocator<U>; };
};

template <class T, class U>
bool operator==(const NoInitAllocator<T> &, const NoInitAllocator<U> &) noexcept {
    return true;
}
template <class T, class U>
bool operator!=(const NoInitAllocator<T> &, const NoInitAllocator<U> &) noexcept {
    return false;
}

class FrameScratchAllocator;

struct Plane {
    using Storage = std::vector<float, NoInitAllocator<float>>;

    int w = 0, h = 0, stride = 0;

    Plane() = default;
    Plane(int width, int height) { resizeDiscard(width, height); }
    Plane(const Plane &other) { copyFrom(other); }
    Plane &operator=(const Plane &other) {
        if (this != &other) {
            Plane copy(other);
            swapState(copy);
        }
        return *this;
    }
    Plane(Plane &&other) noexcept { moveFrom(std::move(other)); }
    Plane &operator=(Plane &&other) noexcept {
        if (this != &other) {
            Plane moved(std::move(other));
            swapState(moved);
        }
        return *this;
    }
    ~Plane() { recycleStorage(); }

    static Plane readOnlyView(const float *data, int width, int height,
                              int rowStride) {
        return Plane(data, nullptr, width, height, rowStride);
    }
    static Plane writableView(float *data, int width, int height,
                              int rowStride) {
        return Plane(data, data, width, height, rowStride);
    }

    void resizeDiscard(int width, int height) {
        if (width < 0 || height < 0)
            throw std::invalid_argument("negative Plane dimensions");
        if (borrowed_) {
            Storage detached;
            storage_.swap(detached);
            borrowed_ = false;
        }
        w = width;
        h = height;
        stride = width;
        storage_.resize(size_t(stride) * h);
        syncOwnedPointers();
    }
    void clear() noexcept {
        Plane empty;
        swapState(empty);
    }
    void fill(float value) {
        for (int y = 0; y < h; ++y)
            std::fill(row(y), row(y) + w, value);
    }
    void swapOwnedStorage(Plane &other) {
        if (borrowed_ || other.borrowed_ || w != other.w || h != other.h ||
            stride != other.stride)
            throw std::logic_error("incompatible Plane storage swap");
        storage_.swap(other.storage_);
        std::swap(recycleContext_, other.recycleContext_);
        std::swap(recycleFn_, other.recycleFn_);
        syncOwnedPointers();
        other.syncOwnedPointers();
    }
    size_t retainedBytes() const {
        return borrowed_ ? 0 : storage_.capacity() * sizeof(float);
    }
    bool isView() const { return borrowed_; }
    bool isWritable() const { return writeData_ != nullptr; }
    float *row(int y) {
        if (!writeData_)
            throw std::logic_error("write access to read-only Plane view");
        return writeData_ + size_t(y) * stride;
    }
    const float *row(int y) const { return readData_ + size_t(y) * stride; }
    float &at(int x, int y) {
        x = std::clamp(x, 0, w - 1);
        y = std::clamp(y, 0, h - 1);
        return row(y)[x];
    }
    float at(int x, int y) const {
        x = std::clamp(x, 0, w - 1);
        y = std::clamp(y, 0, h - 1);
        return row(y)[x];
    }

private:
    friend class FrameScratchAllocator;
    using RecycleFn = void (*)(void *, Storage &&);

    Plane(const float *readData, float *writeData, int width, int height,
          int rowStride)
        : w(width), h(height), stride(rowStride), readData_(readData),
          writeData_(writeData), borrowed_(true) {
        if (width < 0 || height < 0 || rowStride < width ||
            ((width != 0 && height != 0) && !readData))
            throw std::invalid_argument("invalid Plane view");
    }
    Plane(Storage storage, int width, int height, void *recycleContext,
          RecycleFn recycleFn)
        : w(width), h(height), stride(width), storage_(std::move(storage)),
          recycleContext_(recycleContext), recycleFn_(recycleFn) {
        storage_.resize(size_t(width) * height);
        syncOwnedPointers();
    }

    void copyFrom(const Plane &other) {
        resizeDiscard(other.w, other.h);
        for (int y = 0; y < h; ++y)
            std::copy_n(static_cast<const Plane &>(other).row(y), w, row(y));
    }
    void moveFrom(Plane &&other) noexcept {
        w = other.w;
        h = other.h;
        stride = other.stride;
        storage_ = std::move(other.storage_);
        readData_ = other.readData_;
        writeData_ = other.writeData_;
        borrowed_ = other.borrowed_;
        recycleContext_ = other.recycleContext_;
        recycleFn_ = other.recycleFn_;
        if (!borrowed_)
            syncOwnedPointers();
        other.w = other.h = other.stride = 0;
        other.readData_ = nullptr;
        other.writeData_ = nullptr;
        other.borrowed_ = false;
        other.recycleContext_ = nullptr;
        other.recycleFn_ = nullptr;
    }
    void syncOwnedPointers() noexcept {
        readData_ = storage_.empty() ? nullptr : storage_.data();
        writeData_ = storage_.empty() ? nullptr : storage_.data();
    }
    void swapState(Plane &other) noexcept {
        using std::swap;
        swap(w, other.w);
        swap(h, other.h);
        swap(stride, other.stride);
        storage_.swap(other.storage_);
        swap(readData_, other.readData_);
        swap(writeData_, other.writeData_);
        swap(borrowed_, other.borrowed_);
        swap(recycleContext_, other.recycleContext_);
        swap(recycleFn_, other.recycleFn_);
    }
    void recycleStorage() noexcept {
        if (recycleFn_ && !borrowed_ && storage_.capacity() != 0)
            recycleFn_(recycleContext_, std::move(storage_));
        recycleContext_ = nullptr;
        recycleFn_ = nullptr;
    }

    Storage storage_;
    const float *readData_ = nullptr;
    float *writeData_ = nullptr;
    bool borrowed_ = false;
    void *recycleContext_ = nullptr;
    RecycleFn recycleFn_ = nullptr;
};

class FrameScratchAllocator {
public:
    Plane acquire(int width, int height);
    size_t retainedBytes() const { return retainedBytes_; }
    size_t largestBytes() const {
        return idle_.empty() ? 0 : idle_.rbegin()->first * sizeof(float);
    }
    bool releaseLargest();

private:
    static void recycleThunk(void *context, Plane::Storage &&storage) {
        static_cast<FrameScratchAllocator *>(context)->recycle(std::move(storage));
    }
    void recycle(Plane::Storage &&storage);

    std::map<size_t, std::vector<Plane::Storage>> idle_;
    size_t retainedBytes_ = 0;
};

inline Plane scratchPlane(FrameScratchAllocator *scratch, int width, int height) {
    return scratch ? scratch->acquire(width, height) : Plane(width, height);
}

struct FrameWorkspace {
    Plane sourceY;
    Plane sourceU;
    Plane sourceV;
    Plane fullSlot0;
    Plane fullSlot1;
    FrameScratchAllocator scratch;

    size_t retainedBytes() const {
        return sourceY.retainedBytes() + sourceU.retainedBytes() +
               sourceV.retainedBytes() + fullSlot0.retainedBytes() +
               fullSlot1.retainedBytes() + scratch.retainedBytes();
    }
    void trimTo(size_t retainedLimit) {
        std::array<Plane *, 5> planes{{
            &sourceY, &sourceU, &sourceV, &fullSlot0, &fullSlot1
        }};
        while (retainedBytes() > retainedLimit) {
            auto largest = std::max_element(
                planes.begin(), planes.end(), [](const Plane *left, const Plane *right) {
                    return left->retainedBytes() < right->retainedBytes();
                });
            const size_t planeBytes = largest == planes.end()
                ? 0 : (*largest)->retainedBytes();
            if (scratch.largestBytes() > planeBytes) {
                if (!scratch.releaseLargest())
                    break;
                continue;
            }
            if (planeBytes == 0)
                break;
            (*largest)->clear();
        }
    }
};

class FrameWorkspaceLease;

class FrameWorkspacePool : public std::enable_shared_from_this<FrameWorkspacePool> {
public:
    explicit FrameWorkspacePool(size_t idleBudgetBytes);
    FrameWorkspaceLease acquire(int workerCount);

private:
    friend class FrameWorkspaceLease;
    void release(std::unique_ptr<FrameWorkspace> workspace);

    std::mutex mutex_;
    std::vector<std::unique_ptr<FrameWorkspace>> idle_;
    size_t idleBytes_ = 0;
    size_t idleBudgetBytes_ = 0;
    int workerLimit_ = 1;
};

class FrameWorkspaceLease {
public:
    FrameWorkspaceLease() = default;
    FrameWorkspaceLease(FrameWorkspaceLease &&) noexcept = default;
    FrameWorkspaceLease &operator=(FrameWorkspaceLease &&) noexcept = default;
    ~FrameWorkspaceLease();

    FrameWorkspace &get() const { return *workspace_; }

private:
    friend class FrameWorkspacePool;
    FrameWorkspaceLease(std::shared_ptr<FrameWorkspacePool> pool,
                        std::unique_ptr<FrameWorkspace> workspace)
        : pool_(std::move(pool)), workspace_(std::move(workspace)) {}

    std::shared_ptr<FrameWorkspacePool> pool_;
    std::unique_ptr<FrameWorkspace> workspace_;
};

// Bilinear sample of a plane at fractional position (coords in sample units)
inline float bilinear(const Plane &p, double x, double y) {
    // Tangent sampling can reach beyond the integer range for a very
    // large stretch. Leave room for the adjacent tap before adding one.
    if (!(x >= INT32_MIN && x < INT32_MAX && y >= INT32_MIN && y < INT32_MAX)) {
        x = std::min(double(INT32_MAX - 1), std::max(double(INT32_MIN), x));
        y = std::min(double(INT32_MAX - 1), std::max(double(INT32_MIN), y));
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float fx = static_cast<float>(x - x0);
    const float fy = static_cast<float>(y - y0);
    const float a = p.at(x0, y0), b = p.at(x0 + 1, y0);
    const float c = p.at(x0, y0 + 1), d = p.at(x0 + 1, y0 + 1);
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}

// Precomputed bilinear sampling axis: clamped index + fraction per output
// sample, so per-pixel guide sampling needs no branches or clamps.
struct BilinAxis {
    struct Phase2x {
        bool enabled = false;
        int simdBegin = 0;
        int simdEnd = 0;
        std::array<float, 2> fraction{{0.0f, 0.0f}};
    } phase2x;
    int n = 0;
    std::vector<int> i0;
    std::vector<float> f;
};

BilinAxis buildBilinAxis(const std::vector<float> &pos, int srcN);

// Fast bilinear: 4 direct loads, indices pre-clamped via BilinAxis
inline float bilinearFast(const Plane &p, int x0, float fx, int y0, float fy) {
    if (p.w == 1) {
        const float a = p.row(y0)[0];
        if (p.h == 1)
            return a;
        const float c = p.row(y0 + 1)[0];
        return a + (c - a) * fy;
    }
    const float *r0 = p.row(y0) + x0;
    if (p.h == 1)
        return r0[0] + (r0[1] - r0[0]) * fx;
    const float *r1 = p.row(y0 + 1) + x0;
    const float a = r0[0], b = r0[1], c = r1[0], d = r1[1];
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
}

struct TensorDirection {
    float coherence = 0.0f;
    float nx = 1.0f;
    float ny = 0.0f;
};

inline TensorDirection principalTensorDirection(float jxx, float jxy, float jyy) {
    TensorDirection direction;
    // Squaring the tensor can overflow even with finite signed luma.
    // A common power of two preserves its axes and relative eigenvalues.
    if (jxx + jyy > 0x1p62f) {
        jxx *= 0x1p-68f;
        jxy *= 0x1p-68f;
        jyy *= 0x1p-68f;
    }
    const float difference = jxx - jyy;
    const float sum = jxx + jyy;
    const float cross = 2.0f * jxy;
    const float discriminant = std::sqrt(difference * difference + cross * cross);
    direction.coherence = discriminant / (sum + 1e-12f);
    if (discriminant <= 1e-20f)
        return direction;

    float vx, vy;
    if (difference >= 0.0f) {
        vx = discriminant + difference;
        vy = cross;
    } else {
        vx = cross;
        vy = discriminant - difference;
    }
    const float inverseLength = 1.0f / std::sqrt(vx * vx + vy * vy);
    direction.nx = vx * inverseLength;
    direction.ny = vy * inverseLength;
    return direction;
}

// ---------------------------------------------------------------------------
// Luma structure maps (maps.cpp)
// ---------------------------------------------------------------------------

struct GuideMaps {
    Plane jxx;  // full-res structure tensor components (3x3 box-smoothed
    Plane jxy;  //   outer products of the Sobel gradient). Orientation and
    Plane jyy;  //   coherence come from the eigensystem, not raw gradients.
    Plane lc;   // chroma-res luma level of each chroma sample (footprint average)
    Plane ms;   // chroma-res mutual-structure co-edge gate [0,1] (empty if off)
    std::vector<uint8_t> trustSeed; // optional tensor-energy seed generated hot
};

struct SparseWorkset;

GuideMaps buildGuideMaps(const Plane &structY, const Plane &lcY, int cw, int ch,
                         double rw, double rh, double shiftX, double shiftY,
                         PipelineMetrics *metrics = nullptr,
                         double trustSigma = -1.0,
                         FrameScratchAllocator *scratch = nullptr, bool area = false,
                         bool deferTensor = false, bool reuseDetail = false);

#if LGCR_SIMD
// Populate a pre-sized luma plane and its sparse guides for vertically
// centered 4:2:0. The source stride is in bytes.
GuideMaps buildP16GuideMaps(Plane &y, const uint8_t *src, ptrdiff_t stride, double shiftX,
                            double trustSigma, FrameScratchAllocator *scratch,
                            PipelineMetrics *metrics = nullptr);
#endif

// Three cached gradient rows and their vertical products. For same-size
// detail transfer, prepare a short tensor band including bilinear lookahead.
struct TensorRows {
    std::array<std::vector<float>, 3> gxRows, gyRows;
    std::array<int, 3> rowIds{{-1, -1, -1}};
    std::vector<float> verticalXX, verticalXY, verticalYY;
    int first = -1;
    int prepare(const Plane &src, GuideMaps &band, int y, PipelineMetrics *metrics,
                const SparseWorkset *workset);
};

// Mutual-structure co-edge gate at chroma res (maps.cpp). rho-correlation of
// luma/chroma gradient profiles along the luma edge normal; 1 = confirmed
// co-edge (direction + position + width agree), 0 = no chroma-side evidence.
Plane buildMutualGate(const Plane &lc, const Plane &U, const Plane &V, double sigma,
                      const uint8_t *activeMask = nullptr, int activeStride = 0,
                      const SparseWorkset *workset = nullptr,
                      PipelineMetrics *metrics = nullptr,
                      FrameScratchAllocator *scratch = nullptr);

// Footprint-averaged luma at each chroma sample (standalone, for TRecon).
Plane buildLcMap(const Plane &lcY, int cw, int ch, double rw, double rh,
                 double shiftX, double shiftY,
                 FrameScratchAllocator *scratch = nullptr);

// Candidate encoder degradation D^(Y) to the chroma grid:
// kind 0 = box footprint (== buildLcMap), 1 = triangle/bilinear, 2 = bicubic.
Plane buildYcMap(const Plane &Y, int cw, int ch, double rw, double rh,
                 double shiftX, double shiftY, int kind);

std::array<Plane, 3> buildYcMaps(const LGCRData *owner, const Plane &Y, int cw, int ch,
                                 double rw, double rh,
                                 double shiftX, double shiftY,
                                 PipelineMetrics *metrics = nullptr);

std::array<Plane, 2> buildYcFilteredMaps(
    const LGCRData *owner, const Plane &Y, int cw, int ch, double rw, double rh,
    double shiftX, double shiftY, PipelineMetrics *metrics = nullptr,
    FrameScratchAllocator *scratch = nullptr);

// Optional consumer sees the completed prefix [0, end) of both guide planes.
using GuideRowsReady = std::function<void(const std::array<Plane, 2> &, int end)>;
std::array<Plane, 2> buildYcFiltered420Pair(
    const LGCRData *owner, const Plane &Y, int cw, int ch, double shiftX, double shiftY,
    PipelineMetrics *metrics, FrameScratchAllocator *scratch, const GuideRowsReady &ready = {});

// Sparse trust mask: 1 where the output pixel's support window may touch a
// luma structure worth guiding by (tensor energy over threshold), dilated by
// the support radius. 0 = plain kernel is provably sufficient.
std::vector<uint8_t> dilateTrustMask(std::vector<uint8_t> mask, int outW, int outH,
                                     int dilateRadius, PipelineMetrics *metrics);
std::vector<uint8_t> buildTrustMask(const GuideMaps &gm, int outW, int outH,
                                    double sigma, int dilateRadius,
                                    PipelineMetrics *metrics = nullptr);

// ---------------------------------------------------------------------------
// Resampling (kernels.cpp)
// ---------------------------------------------------------------------------

struct WeightTable {
    int n = 0;              // number of output samples
    int sup = 0;            // exact taps per sample (2/4/6/8 for fixed kernels)
    std::vector<int> start; // first source tap index per output sample
    std::vector<float> w;   // n * sup weights, normalized
};

// Pixel coverage of a width-2 aperture, truncated and normalized at borders.
WeightTable areaWeights(int sourceSize, int targetSize, double shift);
Plane areaGuide(const Plane &source, int cw, int ch, double sx, double sy,
                FrameScratchAllocator *scratch, bool reuseDetail = false);

// Standalone 4:4:4 -> 4:2:0 filter. It deliberately does not share the Recon
// frame pipeline: source samples are read in place and only short row rings are
// allocated for the separable base and high-quality candidates.
struct DownsampleData {
    VSNode *node = nullptr;
    const VSVideoInfo *viIn = nullptr;
    VSVideoInfo viOut{};
    int quality = 0;
    DownsampleKernel kernel = DownsampleKernel::Spline36;
    float strength = 1.0f;
    float shiftX = -0.5f;
    float shiftY = 0.0f;
    int chromaLocation = 0;
    WeightTable xWeights;
    WeightTable yWeights;
};

WeightTable buildWeights(int srcN, int dstN, Kernel k, double kp1, double kp2,
                         double support, double shift /* source units */);

WeightTable softened(const WeightTable &aperture);
VSMap *spatialProps(VSFrame *dst, const VSAPI *api);
BPEstimate initialModel(const LGCRData &d, const VSFrame *frame, const VSAPI *api);
void applyFrameChromaSiting(LGCRData &d, const VSVideoFormat *fmt, const VSFrame *frame, const VSAPI *api);
#if LGCR_ENABLE_CUDA
const char *setupCudaV4(LGCRData &d);
bool reconstructCuda(const LGCRData &d, const VSFrame *src, VSFrame *dst, const VSAPI *api,
                     VSCore *core, BPEstimate &model, bool &async, unsigned char *packed444 = nullptr);
void writeCudaProps(VSFrame *dst, const LGCRData &d, const BPEstimate &model, bool async, const VSAPI *api);
#endif
void resampleRegion(const Plane &src, Plane &tmp, Plane &dst, const WeightTable &tx,
                    const WeightTable &ty, int left, int top, int right, int bottom);
void resampleH(const Plane &src, Plane &dst, const WeightTable &t);
void resampleV(const Plane &src, Plane &dst, const WeightTable &t);

// Registers the standalone Downsample filter. Its implementation lives in
// downsample.cpp so no Recon/algo dispatch is reachable from this API.
void registerDownsample(VSPlugin *plugin, const VSPLUGINAPI *vspapi);

// Radial (jinc) profile LUT lookups
inline float lutLookup(const float *lut, int n, float idx) {
    int i0 = static_cast<int>(idx);
    i0 = std::clamp(i0, 0, n - 2);
    const float fr = std::min(idx - float(i0), 1.0f);
    return lut[i0] + (lut[i0 + 1] - lut[i0]) * fr;
}

#if LGCR_SIMD
inline FloatVec lutLookupVec(const float *lut, int n, FloatVec idx) {
    IndexVec i0 = hn::ConvertTo(di, idx);
    i0 = hn::Max(i0, hn::Zero(di));
    i0 = hn::Min(i0, hn::Set(di, n - 2));
    const FloatVec fi0 = hn::ConvertTo(df, i0);
    const FloatVec fr = hn::Min(hn::Sub(idx, fi0), hn::Set(df, 1.0f));
    const IndexVec one = hn::Set(di, 1);
    const FloatVec a = hn::GatherIndex(df, lut, i0);
    const FloatVec b = hn::GatherIndex(df, lut, hn::Add(i0, one));
    return hn::MulAdd(hn::Sub(b, a), fr, a);
}

inline FloatVec rcpNR(FloatVec x) {
    return NativeBackend::rcp(x);
}
#endif

// Full 2D resample with a radially symmetric kernel (jinc), for luma.
void resampleRadial(const Plane &src, Plane &dst, const LGCRData &d);

// ---------------------------------------------------------------------------
// Guided chroma reconstruction (recon.cpp)
// ---------------------------------------------------------------------------

struct TemporalNbr;
struct LGFMaps;
struct SparseWorkset;

struct CompressedSelector {
    std::vector<float> guidedDeltaU;
    std::vector<float> guidedDeltaV;
    std::vector<float> w3;

    void resize(size_t size) {
        guidedDeltaU.resize(size);
        guidedDeltaV.resize(size);
        w3.resize(size);
    }
};

struct CompressedChromaHull {
    std::vector<float> minimumU;
    std::vector<float> maximumU;
    std::vector<float> minimumV;
    std::vector<float> maximumV;

    void resize(size_t size) {
        minimumU.resize(size);
        maximumU.resize(size);
        minimumV.resize(size);
        maximumV.resize(size);
    }
};

struct ChromaJob {
    const Plane *srcU, *srcV;  // source chroma (chroma res)
    const Plane *srcY;         // source luma (full res, for tap-level stats)
    const GuideMaps *gm;       // guide maps (built in output space)
    Plane *dstU, *dstV;        // output chroma (output luma res)
    int srcLumaW, srcLumaH;    // source luma dimensions
    double rw, rh;             // luma/chroma ratio (subsample factors)
    double shiftX, shiftY;     // src chroma siting, luma units
    const LGCRData *d;
    const LGFMaps *selectorMaps = nullptr; // optional fused algo4 selector
    float selectorStrength = 0.0f;
    Plane *selectorW2 = nullptr; // algo4 routing weights, output resolution
    Plane *selectorW3 = nullptr;
    CompressedSelector *compressedSelector = nullptr;
    const CompressedChromaHull *plainHull = nullptr;
    bool selectorMetadata = false;
    const SparseWorkset *workset = nullptr; // shared sparse mask/spans when available
    const uint8_t *mask = nullptr; // sparse trust mask (SOURCE luma res, row-major);
    int maskW = 0, maskH = 0;      //   mask dimensions (indexed by mapped coords)
    const Plane *plainU = nullptr; //   pixels with mask==0 keep plainU/plainV
    const Plane *plainV = nullptr; //   (dst must be pre-filled with them)
    const std::vector<TemporalNbr> *nbrs = nullptr; // temporal taps (TRecon)
    PipelineMetrics *metrics = nullptr; // optional per-frame profiling counters
    Stage metricStage = Stage::ApplyGuidedCorrection;
};

// One motion-compensated neighbor frame for TRecon. Motion is integer-pel
// block matching on luma; each neighbor contributes its actual chroma
// samples (phase diversity: odd luma-pel motion shifts the 420 phase).
struct TemporalNbr {
    Plane u, v, lc;                    // chroma and footprint luma
    std::vector<int16_t> mvx, mvy;      // block motion in luma pixels
    std::vector<float> tconf;           // per-block confidence
    int bw = 0, bh = 0;          // block grid dimensions
    int block = 16;              // block size in luma px
};

// Per-output-x precomputed data: chroma source position, base weights, tap start
struct ChromaAxis {
    int n = 0;
    int sup = 0;               // exact logical support; SIMD tails are local
    std::vector<int> start;    // first tap (clamped-safe range handled at load)
    std::vector<float> w;      // base kernel weights, n * sup
    std::vector<float> am;     // tap activity mask, n * sup: 1 inside the
                               // logical kernel support, otherwise 0
    std::vector<float> tapWeights;  // active weights transposed as sup * n
    std::vector<float> tapActivity; // activity transposed as sup * n
    std::vector<float> weightSum;
    std::vector<float> absoluteWeightSum;
    std::vector<uint16_t> activeTaps;
    std::vector<float> pos;    // source center position per output sample (chroma units)
    std::vector<float> lpos;   // source center position per output sample (luma units)
    BilinAxis chromaBilin;     // pos mapped to the source chroma grid
    BilinAxis lumaBilin;       // lpos mapped to the source luma grid
};

struct SparseSpan {
    int begin = 0;
    int end = 0;
};

// Per-frame sparse routing shared by mutual gating and all Recon algorithms.
// The full-resolution mask owns the quality decision; projected spans and
// indices are traversal accelerators and never broaden the corrected output.
struct SparseWorkset {
    int maskWidth = 0, maskHeight = 0;
    int outputWidth = 0, outputHeight = 0;
    int chromaWidth = 0, chromaHeight = 0;
    std::vector<uint8_t> mask;
    std::vector<SparseSpan> outputSpans;
    std::vector<size_t> outputRowOffsets;
    std::vector<size_t> outputIndexRowOffsets;
    std::vector<uint32_t> outputIndices;
    std::vector<uint8_t> chromaMask;
    std::vector<SparseSpan> chromaSpans;
    std::vector<size_t> chromaRowOffsets;
    size_t activeOutputPixels = 0;
    size_t activeChromaPixels = 0;

    bool outputDenseFallback() const {
        return activeOutputPixels * 2 >= size_t(outputWidth) * outputHeight;
    }
    bool chromaDenseFallback() const {
        return activeChromaPixels * 2 >= size_t(chromaWidth) * chromaHeight;
    }

    // Reconstruction and the final Nyquist pass must cover the same
    // tangent, bilinear and filter halo. Include the masked SIMD tail
    // and align to pairs of vectors to preserve the sampling phase.
    SparseSpan detailExtent(int first, int end, int lanes) const {
        constexpr int pad = 6;
        const int align = 2 * lanes;
        int left = outputWidth, right = 0;
        for (int y = std::max(0, first - pad); y < std::min(outputHeight, end + pad); ++y) {
            const size_t begin = outputRowOffsets[y], limit = outputRowOffsets[y + 1];
            if (begin == limit) continue;
            // Spans are sorted, so only the outermost endpoints matter.
            left = std::min(left, outputSpans[begin].begin);
            right = std::max(right, outputSpans[limit - 1].end);
        }
        // Empty bands still need to advance the row pipeline.
        if (!right) return {0, std::min(outputWidth, align)};
        return {std::max(0, left - pad) / align * align,
                std::min(outputWidth, (right + pad + lanes + align - 1) / align * align)};
    }
};

// Equal-size detail transfer consumes spans directly and leaves mask empty.
SparseWorkset buildTrustWorkset(std::vector<uint8_t> seed, int width, int height,
                                int dilateRadius, const ChromaAxis &ax, const ChromaAxis &ay,
                                int chromaWidth, int chromaHeight, PipelineMetrics *metrics = nullptr);
SparseWorkset buildSparseWorkset(std::vector<uint8_t> mask, int maskWidth,
                                 int maskHeight, int outputWidth, int outputHeight,
                                 const ChromaAxis &ax, const ChromaAxis &ay,
                                 int chromaWidth, int chromaHeight, bool indices = true);

struct RadialWeightTable {
    int supportX = 0, supportY = 0;
    int phaseCountX = 0, phaseCountY = 0;
    std::vector<uint16_t> xPhase;
    std::vector<uint16_t> yPhase;
    std::vector<float> weights;
    std::vector<double> weightSum;
    std::vector<double> absoluteWeightSum;

    size_t phaseAt(int x, int y) const {
        return size_t(yPhase[y]) * phaseCountX + xPhase[x];
    }

    const float *at(int x, int y) const {
        if (weights.empty())
            return nullptr;
        return weights.data() + phaseAt(x, y) * supportX * supportY;
    }
};

ChromaAxis buildChromaAxis(int srcLumaN, int dstLumaN, double r, double sitShift,
                           const LGCRData *d);

std::shared_ptr<const WeightTable> cachedWeights(const LGCRData *d, int srcN,
                                                 int dstN, double shift);
std::shared_ptr<const ChromaAxis> cachedChromaAxis(const LGCRData *d,
                                                   int srcLumaN, int dstLumaN,
                                                   double r, double sitShift);
std::shared_ptr<const RadialWeightTable> cachedRadialWeights(
    const LGCRData *d, const ChromaAxis &ax, const ChromaAxis &ay,
    int sourceWidth, int sourceHeight);

void reconstructChroma(const ChromaJob &job);

// Plain (unguided) chroma reconstruction: separable fast path for separable
// kernels, 2D radial path for jinc. Base for algo 4/6 and the strength=0
// A/B reference.
void plainChroma(const LGCRData *d, const Plane &cb, const Plane &cr,
                 const Plane &y, const GuideMaps &gm,
                 int sw, int sh, int cw, int ch,
                 Plane &cOutU, Plane &cOutV,
                 PipelineMetrics *metrics = nullptr,
                 CompressedChromaHull *hull = nullptr,
                 const SparseWorkset *workset = nullptr);

void plainPlane(const LGCRData *d, const Plane &src,
                int sw, int sh, int cw, int ch, Plane &dst);

using PlainPlaneRowSink = void (*)(void *context, int y, const float *row);
void plainPlaneRows(const LGCRData *d, const Plane &src,
                    int sw, int sh, int cw, int ch,
                    PlainPlaneRowSink sink, void *context, const SparseWorkset *workset = nullptr);

// ---------------------------------------------------------------------------
// Alternative algorithms (algos.cpp)
// ---------------------------------------------------------------------------

// Internal LGF coefficient planes for the algo=4 selector branch.
struct LGFMaps {
    Plane aU, bU, confU, aV, bV, confV;
    LGFMaps() = default;
    LGFMaps(int cw, int ch) : aU(cw, ch), bU(cw, ch), confU(cw, ch),
                              aV(cw, ch), bV(cw, ch), confV(cw, ch) {}
};

void buildLGF(const Plane &Y, int cw, int ch, double rw, double rh,
              double shiftX, double shiftY, const Plane &C, int radius, double eps,
              Plane &a, Plane &b, Plane &conf, bool cedge);

void buildLGFPair(const Plane &Y, int cw, int ch, double rw, double rh,
                  double shiftX, double shiftY, const Plane &U, const Plane &V,
                  int radius, double eps,
                  Plane &aU, Plane &bU, Plane &confU,
                  Plane &aV, Plane &bV, Plane &confV, bool cedge,
                  const uint8_t *roiMask = nullptr, int roiStride = 0);

LGFMaps buildLGFMaps(const LGCRData *d, const Plane &y, const Plane &cb,
                     const Plane &cr, int cw, int ch, double rw, double rh,
                     PipelineMetrics *metrics = nullptr,
                     const uint8_t *roiMask = nullptr, int roiStride = 0,
                     FrameScratchAllocator *scratch = nullptr);

void blendSelector(Plane &outU, Plane &outV,
                   const Plane &gU, const Plane &gV,
                   const Plane &aU, const Plane &bU, const Plane &aV, const Plane &bV,
                   const Plane &confU, const Plane &confV, const Plane &Y,
                   const ChromaAxis &ax, const ChromaAxis &ay,
                   const Plane &w2, const Plane &w3,
                   int cw, int ch, float lam,
                   const SparseWorkset *workset = nullptr,
                   PipelineMetrics *metrics = nullptr);

void blendSelectorCompressed(Plane &outU, Plane &outV,
                             const CompressedSelector &selector,
                             const Plane &aU, const Plane &bU,
                             const Plane &aV, const Plane &bV,
                             const Plane &confU, const Plane &confV,
                             const Plane &Y, const ChromaAxis &ax,
                             const ChromaAxis &ay,
                             const SparseWorkset &workset, float lam,
                             PipelineMetrics *metrics = nullptr);

BPEstimate estimateDegradation(const LGCRData &d, const Plane &y, const Plane &u, const Plane &v);
WeightTable bpWeights(int n, double shift, BPKernel kernel);
WeightTable bpTranspose(const WeightTable &forward);

// Only detected samples need their pre-BP chroma preserved.
struct FringeSample {
    int x, y;
    float before, weight;
};
using FringeMask = std::vector<FringeSample>;

// Optional final P16 destination. The float planes stay uncorrected when
// BP writes directly to these chroma planes. Strides are in bytes.
struct BPOutput16 {
    uint8_t *plane[2];
    ptrdiff_t stride[2];
    const FringeMask *fringe = nullptr;
};

void backProject(const BPEstimate &model, const Plane &activity, Plane &outU, Plane &outV, const Plane &u, const Plane &v,
                 const LGCRData &d, FrameScratchAllocator *scratch, PipelineMetrics *metrics = nullptr,
                 const BPOutput16 *packed = nullptr);

// ---------------------------------------------------------------------------
// algo=6: constrained detail transfer (maps + application)
//
//   C0 = P(C420)            plain kernel base (low freq / color reference)
//   Yc = consensus_k D_k(Y), Yb = P(Yc)
//   C1 = C0 + g * a * R(lp_source(Y - Yb))
//
// a is the median chroma-grid regression slope over candidate degradation
// kernels {box, triangle, bicubic}; g composites the joint-U/V
// affine credibility q, multi-kernel stability, chroma significance, and
// (at application time) the mutual-structure gate and strength. The detail
// field is binomially low-passed on the SOURCE luma grid along each subsampled
// axis before output scaling. Each dyadic stage uses its own stride, rejecting
// that stage's axis-alias frequency; this is deliberately not claimed to span
// the full null space of an unknown encoder.
struct AffineMaps {
    Plane aU, aV;      // regression slope per chroma sample (chroma res)
    Plane g;           // composite confidence before ms/strength (chroma res)
    Plane detail;      // constrained luma detail, resampled to output space
    Plane mnU, mxU, mnV, mxV; // 5x5 window hull per plane (chroma res)
    Plane rng;         // max(U,V) window range, for the magnitude cap
    Plane degradedLuma; // consensus D(Y), consumed by BuildDetail
    std::array<Plane, 2> guides; // algo7 reuses triangle and cubic guides
    std::vector<uint8_t> possibleFit; // Conservative algo7 candidates. Empty disables pruning.
    AffineMaps() = default;
};

AffineMaps buildAffineMaps(const LGCRData *d, const Plane &y, const Plane &cb,
                           const Plane &cr, int cw, int ch, double rw, double rh,
                           PipelineMetrics *metrics = nullptr,
                           const GuideMaps *guideMaps = nullptr,
                           const SparseWorkset *workset = nullptr,
                           FrameScratchAllocator *scratch = nullptr);

void buildDetailMap(const LGCRData *d, const Plane &y, int cw, int ch,
                    double rw, double rh, AffineMaps &maps,
                    PipelineMetrics *metrics = nullptr,
                    FrameScratchAllocator *scratch = nullptr,
                    const SparseWorkset *workset = nullptr);

// Run the detail correction once both base rows for a given y are ready.
void plainChromaRows(const LGCRData &d, const Plane &cb, const Plane &cr,
                     Plane &outU, Plane &outV, const ChromaAxis &ax, const ChromaAxis &ay,
                     void (*consume)(void *, int), void *context, PipelineMetrics *metrics);

void detailTransfer(const LGCRData *d, Plane &outU, Plane &outV,
                    const AffineMaps &af, const GuideMaps &gm,
                    const ChromaAxis &ax, const ChromaAxis &ay,
                    const uint8_t *mask, int maskW, int maskH,
                    const SparseWorkset *workset = nullptr,
                    PipelineMetrics *metrics = nullptr,
                    const Plane *cb = nullptr, const Plane *cr = nullptr,
                    const Plane *tensorSource = nullptr);

void refineCompetingModels(Plane *activity, const LGCRData &d, const Plane &luma,
                           const Plane &u, const Plane &v, Plane &outU, Plane &outV,
                           const Plane &box, const AffineMaps &af,
                           const SparseWorkset *workset, FrameScratchAllocator *scratch,
                           PipelineMetrics *metrics = nullptr);

// Integer-pel luma block matching (TRecon). Fills mvx/mvy/conf on a
// blockSize grid; conf = matchQuality x observability, where observability
// comes from the luma block variance (flat blocks have no observable motion
// -> conf ~ 0). Equal-SAD ties and near-ties resolve toward zero motion.
void blockMatch(const Plane &cur, const Plane &nbr, int blockSize, int search,
                float tsad, std::vector<int16_t> &mvx, std::vector<int16_t> &mvy,
                std::vector<float> &conf, int &bw, int &bh);

// Fold a robust, joint-U/V consistency score into the luma match confidence.
// Motion vectors are in luma pixels and confidence is on the same block grid.
void applyChromaConsistency(const Plane &curU, const Plane &curV,
                            const Plane &nbrU, const Plane &nbrV,
                            int lumaW, int lumaH, int blockSize,
                            const std::vector<int16_t> &mvx,
                            const std::vector<int16_t> &mvy,
                            int bw, int bh, std::vector<float> &conf);

// Optional BM3D-inspired basic stage. Similar 8x8 patches are grouped using
// luma and reconstructed chroma, collaboratively hard-thresholded with a
// separable 3D Haar transform, then overlap-aggregated. This is an independent
// implementation; no third-party BM3D source code is included.
void collaborativeChromaFilter(const Plane &guide, Plane &u, Plane &v,
                               float guideSigma, PipelineMetrics *metrics = nullptr);

// ---------------------------------------------------------------------------
// Sharpen: gated Laplacian (bilateral USM)
// ---------------------------------------------------------------------------

struct SharpenData {
    VSNode *node = nullptr;
    const VSVideoInfo *vi = nullptr;
    double alpha = 0.3;
    double sigma = 0.01;
    double sratio = 0.15;
    double gspatial = 1.2; // spatial bump sigma, in plane pixels
    double arMargin = 0.0;
};

void sharpenPlane(Plane &p, const Plane *guideLc, const Plane &guideY,
                  double rw, double rh, double shiftX, double shiftY,
                  const SharpenData &d);

// ---------------------------------------------------------------------------
// Format conversion helpers (templates — header)
// ---------------------------------------------------------------------------

template <typename T>
void planeToFloat(const uint8_t *src, ptrdiff_t srcStride, Plane &dst, int w, int h,
                  double scale, double offset) {
    for (int y = 0; y < h; ++y) {
        const T *s = reinterpret_cast<const T *>(src + srcStride * y);
        float *drow = dst.row(y);
        for (int x = 0; x < w; ++x)
            drow[x] = static_cast<float>(s[x] * scale + offset);
    }
}

// Use the host's float planes directly. Integer planes are normalized
// once into the caller's reusable storage.
inline void readInputPlane(Plane &plane, const VSFrame *frame, int p, int w, int h,
                           const VSVideoFormat *fmt, const VSAPI *api) {
    const auto *data = api->getReadPtr(frame, p);
    const auto stride = api->getStride(frame, p);
    if (fmt->sampleType == stFloat) {
        plane = Plane::readOnlyView(reinterpret_cast<const float *>(data), w, h,
                                    int(stride / sizeof(float)));
        return;
    }
    plane.resizeDiscard(w, h);
    const double scale = 1. / ((1 << fmt->bitsPerSample) - 1);
    const double offset = p ? -.5 : 0.;
    if (fmt->bytesPerSample == 1)
        planeToFloat<uint8_t>(data, stride, plane, w, h, scale, offset);
    else
        planeToFloat<uint16_t>(data, stride, plane, w, h, scale, offset);
}

template <typename T>
void floatToPlane(const Plane &src, uint8_t *dst, ptrdiff_t dstStride, int w, int h,
                  double scale, double offset, T lo, T hi) {
    for (int y = 0; y < h; ++y) {
        T *drow = reinterpret_cast<T *>(dst + dstStride * y);
        const float *s = src.row(y);
        if constexpr (std::is_same_v<T, float>) {
            for (int x = 0; x < w; ++x)
                drow[x] = static_cast<float>(s[x] * scale + offset);
        } else {
            for (int x = 0; x < w; ++x) {
                // An unclamped high-pass can exceed even the signed integer
                // range. Saturate in float before the conversion.
                const float v = s[x] * float(scale) + float(offset) + 0.5f;
                drow[x] = static_cast<T>(std::min(std::max(float(lo), v), float(hi)));
            }
        }
    }
}

} // namespace lgcr
