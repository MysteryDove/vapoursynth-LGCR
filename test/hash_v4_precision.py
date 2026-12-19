"""Print v4 pixel and BP metadata hashes for two builds of the same backend.

Use LGCR_PLUGIN and LGCR_HASH_BACKEND=cpu or cuda. Every argument is explicit so
the two binaries may have different defaults. This complements hash_v4_cpu.py
with all integer depths, near-threshold regression and signed float guides.
"""
import hashlib
import os
import struct

import numpy as np
import vapoursynth as vs

core = vs.core
core.num_threads = 1
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
backend = os.environ.get("LGCR_HASH_BACKEND", "cpu")


def emit(frame, *label):
    digest = hashlib.sha256()
    for plane in (1, 2):
        digest.update(np.asarray(frame[plane]).tobytes())
    for name in ("_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence"):
        if name in frame.props:
            digest.update(struct.pack("!d", frame.props[name]))
    print(*label, digest.hexdigest()[:32])


def evaluate(clip, label, sparse, loc, model, consume):
    src = clip.std.SetFrameProps(_ChromaLocation=loc)
    recon = core.lgcr.Recon(src, algo=7, kernel="spline36", strength=.8, sparse=sparse, backend=backend,
                            bp=float(model != "off"), bpkernel="area" if model == "off" else model)
    for n in range(len(src)):
        f = recon.get_frame(n)
        if backend == "cuda":
            assert f.props["_LGCR_cuda_pipeline"] == 1
        assert np.array_equal(src.get_frame(n)[0], f[0])
        consume(f, label, sparse, loc, model, n)


def integer_case(bits, width, height):
    fmt = core.query_video_format(vs.YUV, vs.INTEGER, bits, 1, 1)
    blank = core.std.BlankClip(width=width, height=height, format=fmt, length=3)

    def fill(n, f):
        out = f.copy()
        rng = np.random.default_rng(137 * bits + n)
        peak = (1 << bits) - 1
        for p in range(3):
            dst = np.asarray(out[p])
            if n == 0:
                dst[:] = rng.integers(0, peak+1, dst.shape, dtype=dst.dtype)
            elif n == 1:
                # Exactly correlated edges, including the ends of warp tiles.
                y, x = np.indices(dst.shape)
                dst[:] = np.where(((x + y//2) * (2 if p else 1)) % 112 > 55, peak, 0)
            else:
                dst[:] = rng.choice([0, 1, 2, peak//2, peak//2+1, peak-1, peak], size=dst.shape)
        return out

    return blank.std.ModifyFrame(blank, fill)


def floats(width):
    height = 70
    y, x = np.mgrid[:height//2, :width//2]
    a = np.sin(2*np.pi*x/5) * np.sqrt(2)
    b = np.cos(2*np.pi*y/5) * np.sqrt(2)
    rng = np.random.default_rng(903 + width)
    signals = []

    def add(u, v, guide=.1*a):
        signals.append((np.repeat(np.repeat(guide, 2, 0), 2, 1), u, v))

    for variance in (9e-11, 9.999999e-11, 1e-10, 1.0000001e-10):
        add(a*np.sqrt(variance), 0*b)
    for explained in (.909, .93, .959, .9599999, .96, .9600001, .97):
        add(.2*a, .2*np.sqrt((.01 / .010001) / explained - 1)*b)
    for amplitude in (1.59999, 1.60001, 2., 8., 1e4, 1e14):
        add(amplitude*a, 0*b)
        add(.2*a, .025*b, amplitude*a)
    for edge in (1, 26, 27, 28, 29):
        add(.25*(x >= edge), .001*b, .1 + .7*(x >= edge))
    # Signed, very small and cancelling samples in the two short guides.
    for limit in (1., 8., 8.001, 2.**-16, 2.**-100, 2.**-149):
        signals.append((rng.uniform(-limit, limit, (height, width)), .2*a, .025*b))
    yuv = core.query_video_format(vs.YUV, vs.FLOAT, 32, 1, 1)
    blank = core.std.BlankClip(width=width, height=height, format=yuv, length=len(signals))

    def fill(n, f):
        result = f.copy()
        for p, data in enumerate(signals[n]):
            np.asarray(result[p])[:] = data
        return result

    return blank.std.ModifyFrame(blank, fill)


def run(consume=emit):
    for bits in range(8, 17):
        for w, h in ((10, 6), (66, 62), (226, 130), (514, 198)):
            clip = integer_case(bits, w, h)
            for loc in range(6):
                for model in ("off", "adaptive", "mix"):
                    evaluate(clip, f"p{bits}-{w}x{h}", int(loc != 3), loc, model, consume)
    for w in (54, 56, 58, 114, 386):
        for sparse in (0, 1):
            for loc in (0, 1):
                evaluate(floats(w), f"float-{w}", sparse, loc, "off", consume)


if __name__ == "__main__":
    run()
