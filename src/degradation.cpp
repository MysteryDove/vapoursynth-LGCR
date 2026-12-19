#include "lgcr.h"
#include "degradation.h"

namespace lgcr {
namespace {

// Center is in luma pixels relative to index 2*i. These are the encoder
// filters, independent of the kernel used to render the 444 image.
double tap(BPKernel k, double distance) {
    if (k == BPKernel::Area)
        return std::clamp(1.5 - std::abs(distance), 0., 1.);
    if (k == BPKernel::Triangle)
        return std::max(0., 1 - .5 * std::abs(distance));
    return kernelEval(Kernel::Lanczos, .5 * distance, 3., 0.);
}

using namespace estimator;
BlurFilter guideFilter(BPKernel k, double shift, double sigma) {
    const int r = int(std::ceil(4*sigma));
    double sum = 0;
    BlurFilter f;
    for (int i = -6; i <= 6; ++i) {
        const double weight = tap(k, i - .5 - shift);
        if (std::abs(weight) < 1e-12) continue;
        for (int j = -r; j <= r; ++j) {
            const double v = weight * (r ? std::exp(-.5*j*j/(sigma*sigma)) : 1.);
            const int pos = radius + i + j;
            f.first = std::min(f.first, pos);
            f.last = std::max(f.last, pos);
            f.w[pos] += float(v);
            sum += v;
        }
    }
    for (float &v : f.w) v /= float(sum);
    return f;
}

struct Bank {
    BlurFilter filters[3][levels][2];
    Bank(double sx, double sy) {
        constexpr BPKernel kernels[] = {BPKernel::Area, BPKernel::Lanczos, BPKernel::Triangle};
        constexpr double sigma[] = {0, .62, .9, 1.2, 1.5, 1.85, 2.2};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < levels; ++j) {
                filters[i][j][0] = guideFilter(kernels[i], sx, sigma[j]);
                filters[i][j][1] = guideFilter(kernels[i], sy, sigma[j]);
            }
    }
};

// Only sample selected patches. Load the halo once for all 21 filters.
constexpr int side = filterWidth + 8;
#if LGCR_SIMD && HWY_ARCH_X86 && HWY_NATIVE_FMA
// Each lane accumulates a separate patch column. Seven extra samples at
// the end of the halo allow two full vector loads at the rightmost tap.
using Tile = std::array<std::array<float, side + 7>, side>;

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
template<class Samples>
inline FloatVec predictRow(const BlurFilter &f, Samples samples) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    // Match the original AVX2 dot product: four separately rounded
    // products in tap order, then up to three fused multiply-adds.
    auto sum = hn::Zero(df);
    int k = f.first;
    for (; k + 3 <= f.last; k += 4)
        for (int i = k; i < k + 4; ++i)
            sum = hn::Add(sum, hn::Mul(hn::Set(df, f.w[i]), samples(i)));
    for (; k <= f.last; ++k)
        sum = hn::MulAdd(hn::Set(df, f.w[k]), samples(k), sum);
    return sum;
}

Patch predict(const Tile &tile, const BlurFilter &fx, const BlurFilter &fy) {
    FloatVec tmp[side];
    for (int j = fy.first; j <= fy.last + 8; ++j) {
        tmp[j] = predictRow(fx, [&](int k) {
            const float *row = tile[j].data() + k;
            return hn::ConcatEven(df, hn::LoadU(df, row + 8), hn::LoadU(df, row));
        });
    }
    Patch p;
    for (int j = 0; j < 5; ++j) {
        auto row = predictRow(fy, [&](int k) { return tmp[2 * j + k]; });
        hn::StoreN(row, df, p.data() + 5 * j, 5);
    }
    return p;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#else
using Tile = std::array<std::array<float, side>, side>;

inline float predictDot(const BlurFilter &f, const float *samples) {
    float value = 0;
    int k = f.first;
    for (; k <= f.last; ++k)
        value += f.w[k] * samples[k];
    return value;
}

Patch predict(const Tile &tile, const BlurFilter &fx, const BlurFilter &fy) {
    float tmp[5][side];
    for (int j = fy.first; j <= fy.last + 8; ++j)
        for (int i = 0; i < 5; ++i)
            tmp[i][j] = predictDot(fx, tile[j].data() + 2 * i);
    Patch p{};
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j)
            p[5 * j + i] = predictDot(fy, tmp[i] + 2 * j);
    return p;
}

#endif

// Look for a reversal followed by recovery on the quiet side of a strong
// transition. A single opposite gradient also occurs on a thin colored line.
// Use both UV components so the test is independent of hue and polarity.
float lobeEvidence(const Plane &u, const Plane &v) {
    int samples = 0, hits = 0;
    auto scan = [&](int dx, int dy) {
        for (int y = 2*dy; y < u.h-3*dy; ++y) {
            const float *a = u.row(y), *b = v.row(y);
            const float *c = u.row(y+dy), *d = v.row(y+dy);
            auto check = [&](int x) {
                const float du = c[x+dx]-a[x], dv = d[x+dx]-b[x];
                const float e = du*du+dv*dv;
                if (e <= .04f*.04f) return;
                auto delta = [&](const Plane &p, int k) {
                    return p.row(y+(k+1)*dy)[x+(k+1)*dx] - p.row(y+k*dy)[x+k*dx];
                };
                for (int k : {-1,1}) {
                    const float u1 = delta(u,k), v1 = delta(v,k);
                    if (u1*u1+v1*v1 >= .2f*e) continue;
                    const float u2 = delta(u,2*k), v2 = delta(v,2*k);
                    const float recovery = u2*du+v2*dv;
                    if (u2*u2+v2*v2 >= .1f*e || std::abs(recovery) >= .15f*e) continue;
                    ++samples;
                    hits += u1*du+v1*dv < -.05f*e && recovery > 0;
                }
            };
            int x = 2*dx;
            const int end = u.w - 3*dx;
#if LGCR_SIMD
            // Most UV gradients are far below the threshold. Skip only
            // groups safely below it, and retain the scalar comparison for
            // every possible transition, including fused-rounding ties.
            const auto quiet = hn::Set(df, .00159f);
            for (; x + kLanes <= end; x += kLanes) {
                const auto du = hn::Sub(hn::LoadU(df, c+x+dx), hn::LoadU(df, a+x));
                const auto dv = hn::Sub(hn::LoadU(df, d+x+dx), hn::LoadU(df, b+x));
                const auto e = hn::MulAdd(du, du, hn::Mul(dv, dv));
                if (hn::AllTrue(df, hn::Lt(e, quiet))) continue;
                for (int i = 0; i < kLanes; ++i) check(x+i);
            }
#endif
            for (; x < end; ++x) check(x);
        }
    };
    scan(1,0);
    scan(0,1);
    if (samples == 0) return 0;
    const float rate = float(hits)/samples;
    return std::clamp((rate-.045f)/.03f, 0.f, 1.f)*std::min(1.f, samples/128.f);
}

// A quantized transform tends to leave gaps in the distribution of AC
// coefficients at block boundaries. Compare with the same test shifted
// by half a block, so smooth content alone does not trigger suppression.
struct Counts { int strong = 0, weak = 0; };
void acCount(const Plane &p, int x, int y, Counts &counts) {
    float bands[3][4];
    for (int j = 0; j < 4; ++j) {
        const float *s = p.row(y+j)+x;
        const float a = s[0]-s[3], b = s[1]-s[2];
        bands[0][j] = 2*a+b;
        bands[1][j] = (s[0]-s[1])+(s[3]-s[2]);
        bands[2][j] = a-2*b;
    }
    auto count = [&](float value) {
        counts.strong += std::abs(value) > 22.5f/255;
        counts.weak += std::abs(value) > 5.5f/255;
    };
    for (int k = 0; k < 3; ++k) {
        const float *s = bands[k];
        const float a = s[0]-s[3], b = s[1]-s[2];
        if (k) count(2*a+b);
        count((s[0]-s[1])+(s[3]-s[2]));
        count(a-2*b);
    }
}

struct Quality {
    Counts aligned, shifted;
    double curvature = 0, energy = 0;
    void add(const Plane &p) {
        // Bound the work on UHD. Keep the sampling stride block-aligned.
        const int dx = 4*std::max(1,p.w/192), dy = 4*std::max(1,p.h/192);
        for (int y = 0; y+5 < p.h; y += dy) {
            for (int x = 4*((y/dy)%(dx/4)); x+5 < p.w; x += dx) {
                acCount(p,x,y,aligned);
                acCount(p,x+2,y+2,shifted);
                for (int j = y+1; j <= y+4; ++j) {
                    const float *a = p.row(j-1), *b = p.row(j), *c = p.row(j+1);
                    for (int i = x+1; i <= x+4; ++i) {
                        const float u = b[i]-b[i-1], v = b[i]-a[i];
                        const float lap = u+v + (b[i]-b[i+1]) + (b[i]-c[i]);
                        energy += u*u+v*v;
                        curvature += lap*lap;
                    }
                }
            }
        }
    }
    float gain() const {
        const float ratio = (aligned.strong+8.f)/(shifted.strong+8.f);
        const float detail = (aligned.weak+8.f)/(shifted.weak+8.f);
        const float soft = std::clamp(float(1.7-curvature/(energy+1e-10)),0.f,1.f);
        const float light = std::clamp((.68f-detail)/.20f,0.f,1.f);
        const float trust = std::clamp(1.f-soft*light/.55f,0.f,1.f);
        return std::clamp((ratio-.51f)/.27f,0.f,1.f)*trust;
    }
};

// Compare the high-frequency tail with the lower-frequency curvature.
// Energy ratios cancel contrast. A smooth spectrum with a relatively
// strong tail is evidence against a sharp cutoff near Nyquist.
float bandLimit(const Plane &u, const Plane &v) {
    double energy[8]{};
    for (const Plane *p : {&u,&v}) {
        auto scan = [&](int dx, int dy) {
            const int length = dx ? p->w : p->h;
            const int count = dx ? p->h : p->w;
            const int stride = std::max(1,count/64);
            std::vector<float> t(length);
            for (int j = 0; j < count; j += stride) {
                for (int i = 0; i < length; ++i)
                    t[i] = p->row(i*dy+j*dx)[i*dx+j*dy];
                for (int order = 1; order <= 7; ++order) {
                    for (int i = 0; i < length-order; ++i) t[i] = t[i+1]-t[i];
                    if (order == 2 || order == 3 || order >= 6) {
                        double sum = 0;
                        for (int i = 0; i < length-order; ++i) sum += double(t[i])*t[i];
                        energy[order] += sum/(length-order);
                    }
                }
            }
        };
        scan(1,0);
        scan(0,1);
    }
    const double mid = energy[3]/(energy[2]+1e-12);
    const double tail = energy[7]/(energy[6]+1e-12);
    // Quadratic mid-to-tail fit on the development set. Use only in
    // the smooth regime covered by the fit, with a soft decision margin.
    if (mid < .65 || mid > 1.9) return 1;
    const double expected = .65+mid*(2.26-.47*mid);
    return float(std::clamp((expected+.085-tail)/.06,0.,1.));
}

struct Evidence {
    double cost[3]{};
    double support = 0;

    void add(const Bank &bank, const Plane &y, const Plane &u, const Plane &v, int x, int r) {
        Patch a, b;
        for (int j = 0; j < 5; ++j) {
            std::copy_n(u.row(r+j) + x, 5, a.data()+5*j);
            std::copy_n(v.row(r+j) + x, 5, b.data()+5*j);
        }
        const float energy = detrend(a) + detrend(b);
        if (energy < .0025f) return;
        Tile tile;
        for (int j = 0; j < side; ++j) {
            std::fill(tile[j].begin() + side, tile[j].end(), 0.f);
            const int k = std::clamp(2*r+j-radius, 0, y.h-1);
            const int left = 2*x-radius;
            if (left >= 0 && left+side <= y.w)
                std::copy_n(y.row(k)+left, side, tile[j].data());
            else
                for (int i = 0; i < side; ++i) tile[j][i] = y.at(left+i, k);
        }
        float maxY = 0;
        double error[3] = {1,1,1};
        for (int i = 0; i < 3; ++i) {
            Patch last{};
            double prevU = 0, prevV = 0;
            for (int l = 0; l < levels; ++l) {
                const auto &axis = bank.filters[i][l];
                Patch p = predict(tile, axis[0], axis[1]);
                const float norm2 = detrend(p);
                maxY = std::max(maxY, norm2);
                const float inv = 1.f / std::sqrt(norm2 + 1e-12f);
                double cu = 0, cv = 0, dot = 0;
                for (int j = 0; j < 25; ++j) {
                    p[j] *= inv;
                    cu += a[j]*p[j];
                    cv += b[j]*p[j];
                    dot += last[j]*p[j];
                }
                double explained = cu*cu+cv*cv;
                // Maximize explained UV energy along the segment between
                // neighboring unit guides. Endpoints are already tested.
                if (l) {
                    const double aa = prevU*prevU+prevV*prevV;
                    const double ab = prevU*cu+prevV*cv;
                    const double first = ab-aa*dot, second = ab-explained*dot;
                    if (first > 0 && second > 0) {
                        const double t = first/(first+second);
                        const double u0 = prevU + t*(cu-prevU), v0 = prevV + t*(cv-prevV);
                        const double length = 1-2*t*(1-t)*(1-dot);
                        if (length > 1e-6)
                            explained = std::max(explained, (u0*u0+v0*v0)/length);
                    }
                }
                error[i] = std::min(error[i], std::max(0., 1-explained/energy));
                last = p;
                prevU = cu;
                prevV = cv;
            }
        }
        const double best = std::min({error[0], error[1], error[2]});
        if (best >= .25 || maxY < .0025f) return;
        const double weight = std::min(1.f, energy / .015f) * (1-best)*(1-best) / (1+best/.015);
        support += weight;
        for (int i = 0; i < 3; ++i)
            cost[i] += weight * std::min(2., std::log((error[i]+.0001)/(best+.0001)));
    }
};
} // namespace

void estimator::makeFilters(BlurFilter *dst, double sx, double sy) {
    const Bank bank(sx, sy);
    for (int i = 0; i < 3; ++i)
        for (int l = 0; l < levels; ++l)
            for (int axis = 0; axis < 2; ++axis)
                *dst++ = bank.filters[i][l][axis];
}

BPEstimate estimateDegradation(const LGCRData &d, const Plane &y, const Plane &u, const Plane &v) {
    switch (d.bpKernel) {
        case BPKernel::Area: return {};
        case BPKernel::Lanczos: return {1,0,1};
        case BPKernel::Triangle: return {0,1,1};
        case BPKernel::Mix: return {.5f,0,1};
        default: break;
    }
    if (u.w < 11 || u.h < 11) return {0,0,0};
    const bool adaptive = d.bpKernel == BPKernel::Adaptive;
    Quality q;
    if (adaptive && (d.bpFrame || d.bpSoft)) {
        q.add(u);
        q.add(v);
        if (d.bpFrame && q.gain() == 0) return {0,0,0};
    }
    static const Bank banks[] = {{-.5,-.5}, {-.5,0}, {-.5,.5}, {0,-.5}, {0,0}, {0,.5}};
    const auto &bank = banks[(d.shiftX < 0 ? 0 : 3) + 1 + int(d.shiftY*2)];
    Evidence e;
    const int sx = std::max(3, (u.w-10+19)/20);
    const int sy = std::max(3, (u.h-10+19)/20);
    for (int j = 3; j <= u.h-8; j += sy)
        for (int i = 3; i <= u.w-8; i += sx)
        {
            // Sparse line art can miss a coarse sampling grid. Search each
            // large cell for a strong UV transition and fit just one patch.
            int x = i, r = j;
            if (sx > 3 || sy > 3) {
                float best = 0;
                for (int b = j; b < std::min(j+sy, u.h-7); b += 4) {
                    for (int a = i; a < std::min(i+sx, u.w-7); a += 4) {
                        auto contrast = [&](const Plane &p) {
                            const float dx = p.row(b+2)[a+4]-p.row(b+2)[a];
                            const float dy = p.row(b+4)[a+2]-p.row(b)[a+2];
                            return dx*dx+dy*dy;
                        };
                        const float value = contrast(u)+contrast(v);
                        if (value > best) {
                            best = value;
                            x = a;
                            r = b;
                        }
                    }
                }
            }
            e.add(bank, y, u, v, x, r);
        }
    if (e.support <= 0) return {0,0,0};
    const float l = float((e.cost[0]-e.cost[1])/e.support);
    const float t = float((e.cost[0]-e.cost[2])/e.support);
    // Triangle is especially hard to distinguish from pre-blurred area.
    // Reserve it for strong evidence. Otherwise interpolate Area/Lanczos.
    const float tri = std::clamp((t-std::max(l,0.f)-.02f)/.05f, 0.f, 1.f);
    const float lanc = std::clamp(.18f + l/.12f, 0.f, 1.f);
    if (d.bpKernel == BPKernel::Hard)
        return {float(tri < .5f && l > 0), float(tri >= .5f), 1};
    const float support = float(std::min(1., e.support/2));
    const float evidence = std::min(1.f, std::max(std::abs(l), t)/.035f);
    const float fit = lanc*std::max(0.f,1-2*tri);
    const float lobe = (adaptive || d.bpKernel == BPKernel::Auto) && fit < 1 ? lobeEvidence(u,v) : 0;
    BPEstimate model{fit + (1-fit)*lobe, tri*(1-lobe), support*(.92f+.08f*evidence)};
    if (adaptive && d.bpFrame) model.gain *= q.gain();
    if (adaptive && d.bpSoft) {
        // The likelihoods become nearly indistinguishable after strong
        // pre-blur. Hedge against the higher cost of assuming a box filter
        // on a band-limited edge. Preserve decisive Area evidence.
        const float rough = float(q.curvature/(q.energy+1e-10));
        const float soft = std::clamp((1.10f-rough)/.30f,0.f,1.f);
        float risk = soft * std::clamp((l+.075f)/.04f,0.f,1.f);
        if (risk > 0 && model.lanczos < .68f) risk *= bandLimit(u,v);
        model.lanczos += risk * std::max(0.f,.68f-model.lanczos);
        model.triangle *= 1-risk;
    }
    return model;
}

WeightTable bpWeights(int n, double shift, BPKernel kernel) {
    WeightTable t;
    t.n = n/2;
    t.sup = kernel == BPKernel::Lanczos ? 12 : 4;
    t.start.resize(t.n);
    t.w.resize(size_t(t.n)*t.sup);
    // Integer and half-integer phases repeat exactly at each 2:1
    // interior position. Truncated apertures still normalize separately.
    const bool fixed = shift == -.5 || shift == 0. || shift == .5;
    const float *interior = nullptr;
    for (int i = 0; i < t.n; ++i) {
        const double center = 2*i + .5 + shift;
        t.start[i] = int(std::ceil(center)) - t.sup/2;
        float *w = t.w.data()+size_t(i)*t.sup;
        if (fixed && t.start[i] >= 0 && t.start[i] + t.sup <= n) {
            if (interior) {
                std::copy_n(interior, t.sup, w);
                continue;
            }
            interior = w;
        }
        double sum = 0;
        for (int j = 0; j < t.sup; ++j) {
            const int x = t.start[i]+j;
            w[j] = x >= 0 && x < n ? float(tap(kernel, x-center)) : 0;
            sum += w[j];
        }
        for (int j = 0; j < t.sup; ++j) w[j] /= float(sum);
    }
    return t;
}

// Normalize the true transpose after truncating each source aperture.
// Every high-resolution phase has at most half the forward tap count.
WeightTable bpTranspose(const WeightTable &t) {
    WeightTable b;
    b.n = 2*t.n;
    b.sup = t.sup/2;
    b.start.resize(b.n);
    b.w.assign(size_t(b.n)*b.sup, 0);
    for (int x = 0; x < b.n; ++x) {
        const int first = (x - t.start[0])/2 - b.sup+1;
        b.start[x] = first;
        float *w = b.w.data()+size_t(x)*b.sup;
        double sum = 0;
        for (int j = 0; j < b.sup; ++j) {
            const int i = first+j;
            if (i < 0 || i >= t.n) continue;
            w[j] = t.w[size_t(i)*t.sup + x-t.start[i]];
            sum += w[j];
        }
        for (int j = 0; j < b.sup; ++j) w[j] /= float(sum);
    }
    return b;
}

} // namespace lgcr
