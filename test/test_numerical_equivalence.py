#!/usr/bin/env python3
"""Compare the checked-in candidate against the independent baseline build.

The matrix is deliberately small enough for ``make check`` while exercising
the format, kernel, resize, odd-size, and sparse/dense branches that are most
likely to diverge when a CPU stage is changed. Use BASELINE_REF=5649824
or point LGCR_PLUGIN_BASELINE at a matching build of that revision to
include Algo 7 and 8. Older baselines only cover the legacy algorithms.
"""
import os

import numpy as np
import vapoursynth as vs


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
core = vs.core
core.num_threads = 1
core.std.LoadPlugin(os.environ.get("LGCR_PLUGIN", os.path.join(ROOT, "liblgcr.so")))
baseline_path = os.environ.get("LGCR_PLUGIN_BASELINE", os.path.join(ROOT, "liblgcr_baseline.so"))
if not os.path.exists(baseline_path):
    raise SystemExit("baseline plugin is missing; run 'make baseline-plugin' first")
# Also accept a regular release build with the same plugin ID as the candidate.
baseline_namespace = os.environ.get("LGCR_BASELINE_NAMESPACE", "lgcr_baseline")
core.std.LoadPlugin(baseline_path, forcens=baseline_namespace, forceid="dev.bsflab.numerical.baseline")
candidate = getattr(core, os.environ.get("LGCR_CANDIDATE_NAMESPACE", "lgcr"))
baseline = getattr(core, baseline_namespace)

W, H = 35, 27
YY, XX = np.mgrid[0:H, 0:W]
edge = (XX >= 17).astype(np.float32)
diagonal = (XX * H > YY * W).astype(np.float32)
texture = (0.02 * np.sin(XX * 0.37) * np.cos(YY * 0.29)).astype(np.float32)
planes = (
    (0.17 + 0.31 * edge + 0.04 * diagonal + texture).astype(np.float32),
    (-0.23 + 0.52 * edge + 0.3 * texture).astype(np.float32),
    (0.29 - 0.57 * edge - 0.3 * texture).astype(np.float32),
)


def make_source(fmt, width, height):
    fmt444 = core.query_video_format(vs.YUV, fmt.sample_type,
                                     fmt.bits_per_sample, 0, 0)
    blank = core.std.BlankClip(width=width, height=height, format=fmt444, length=1)
    scale = float((1 << fmt.bits_per_sample) - 1)

    def fill(n, f):
        result = f.copy()
        for plane, values in enumerate(planes):
            values = values[:height, :width]
            target = np.asarray(result[plane])
            if fmt.sample_type == vs.FLOAT:
                np.copyto(target, values)
            else:
                # Float chroma is signed. Center it before clipping to the integer range.
                normalized = values + 0.5 if plane else values
                np.copyto(target, np.rint(np.clip(normalized, 0.0, 1.0) * scale).astype(target.dtype))
        return result

    source444 = blank.std.ModifyFrame(blank, fill)
    return source444 if fmt.subsampling_w == 0 and fmt.subsampling_h == 0 else source444.resize.Bilinear(format=fmt)


FORMATS = (
    (vs.FLOAT, 32, 0, 0, "444-float", 35, 27),
    (vs.FLOAT, 32, 1, 0, "422-float", 34, 27),
    (vs.FLOAT, 32, 1, 1, "420-float", 34, 26),
    (vs.INTEGER, 8, 0, 0, "444-8", 35, 27),
    (vs.INTEGER, 10, 1, 0, "422-10", 34, 27),
    (vs.INTEGER, 12, 1, 1, "420-12", 34, 26),
    (vs.INTEGER, 16, 1, 1, "420-16", 34, 26),
)
KERNELS = (
    ("bilinear", {}),
    ("bicubic", {}),
    ("spline16", {}),
    ("spline36", {}),
    ("lanczos3", {"kernel": "lanczos", "taps": 3}),
    ("lanczos4", {"kernel": "lanczos", "taps": 4}),
    ("jinc3", {"kernel": "jinc", "taps": 3}),
)

cases = 0
worst_float = (0.0, None)
worst_integer = (0.0, None)


def compare(clip, label, n=0, **kwargs):
    global cases, worst_float, worst_integer
    actual = candidate.Recon(clip, **kwargs).get_frame(n)
    reference = baseline.Recon(clip, **kwargs).get_frame(n)
    tag = (label, n, kwargs)
    if (actual.format.id, actual.width, actual.height) != (
            reference.format.id, reference.width, reference.height):
        raise AssertionError(f"format mismatch {tag}")
    for key in ("_LGCR_bp_confidence", "_LGCR_bp_lanczos", "_LGCR_bp_triangle"):
        if actual.props.get(key) != reference.props.get(key):
            raise AssertionError(f"baseline mismatch {tag} {key}")
    floating = actual.format.sample_type == vs.FLOAT
    for p in range(3):
        delta = np.asarray(actual[p], dtype=np.float64) - np.asarray(reference[p])
        error = float(np.max(np.abs(delta)))
        if not error <= (1e-5 if floating else 0):
            raise AssertionError(f"baseline mismatch {tag} plane {p}: {error}")
        if floating and error > worst_float[0]:
            worst_float = (error, tag)
        if not floating and error > worst_integer[0]:
            worst_integer = (error, tag)
    cases += 1
    return actual


for sample_type, bits, sw, sh, label, width, height in FORMATS:
    fmt = core.query_video_format(vs.YUV, sample_type, bits, sw, sh)
    source = make_source(fmt, width, height)
    for kernel_name, kernel_options in KERNELS:
        options = dict(kernel_options)
        options.setdefault("kernel", kernel_name)
        for algo in (2, 4, 6):
            for sparse in (0, 1):
                resize = (width - 4, height - (2 if sh else 0))
                for out_size in ((width, height), resize):
                    compare(source, label, **options, width=out_size[0], height=out_size[1],
                            algo=algo, sparse=sparse, strength=0.8)

# Collaborative filtering moves and reallocates its output Plane. It must keep
# the owning scratch fallback even when all other float outputs write directly.
for sample_type, bits, sw, sh, label, width, height in (
        FORMATS[0], FORMATS[-1]):
    fmt = core.query_video_format(vs.YUV, sample_type, bits, sw, sh)
    source = make_source(fmt, width, height)
    for algo in (2, 6):
        compare(source, label, kernel="lanczos", taps=3, width=width, height=height,
                algo=algo, sparse=1, strength=0.8, bm=1)


def block_chroma(n, f):
    out = f.copy()
    for p in (1, 2):
        uv = np.asarray(out[p])
        uv[:] = uv[::4, ::4].repeat(4, axis=0).repeat(4, axis=1)
    return out


def sparse_highlight():
    # A displaced highlight straddles the Spline36 strip and a 16-row band.
    y, x = np.ogrid[:66, :2080]
    x = x - 2047

    def ridge(shift):
        return .65 * np.exp(-.5 * ((x + shift) / 1.7)**2) * ((y >= 26) & (y < 40))

    t = x[:, ::2]
    bg = .052 * np.tanh(t / 2.) - .11 * np.exp(-.5 * (t / 1.7)**2) + .08
    tint = .33 * (ridge(.35) - ridge(-.35))
    # Left-sited area sampling. Each pair of rows is identical.
    q = (np.roll(tint, 1, 1) + 2 * tint + np.roll(tint, -1, 1))[::2, ::2] / 4

    def fill(n, f):
        out = f.copy()
        out.props["_ChromaLocation"] = 0
        for p, value in enumerate((.25 + ridge(0), .5 + bg + q, .5 - bg + q)):
            np.asarray(out[p])[:] = np.rint(value * 65535)
        return out

    blank = core.std.BlankClip(width=2080, height=66, length=1, format=vs.YUV420P16)
    return blank.std.ModifyFrame(blank, fill)


def check_modern():
    from gpu_temporal import source as motion_source

    # Fractional Lanczos weights expose fused multiply-add changes in BP.
    # The P16 and P12 cases each caught a one-code rounding error on AVX2.
    for bits, n in ((16, 0), (12, 2), (32, 3)):
        clip = motion_source(bits, 256, 144, 6, (1, 0), correlated=True)
        for opts in ({}, {"algo": 8}):
            frame = compare(clip, f"default-{bits}", n, **opts)
            assert frame.props["_LGCR_bp_confidence"] > 0
            assert 0 < frame.props["_LGCR_bp_lanczos"] < 1
            if bits == 16:
                blocked = clip.std.ModifyFrame(clip, block_chroma)
                veto = compare(blocked, "veto", **opts)
                assert veto.props["_LGCR_bp_confidence"] == 0

    for width in (110, 112, 114, 144):
        clip = motion_source(16, width, 66, 6, (1, 0), correlated=True)
        for algo in (7, 8):
            compare(clip, f"mixed-{width}", 5, algo=algo, bpkernel="mix", sparse=0)
            compare(clip, f"no-bp-{width}", 1, algo=algo, bp=0)

    clip = sparse_highlight()
    plain = compare(clip, "sparse")
    for opts in (dict(algo=8), dict(fringebp=1)):
        protected = compare(clip, "sparse", **opts)
        assert not np.array_equal(plain[1], protected[1]), opts
    compare(clip, "dense", algo=8, sparse=0, bpkernel="mix")


if "fringe:int:" in baseline.Recon.signature:
    check_modern()
else:
    print("Legacy baseline, skipping Algo 7/8 comparisons")

print(f"baseline numerical matrix: {cases} cases, "
      f"float max={worst_float[0]:.3e} at {worst_float[1]}, "
      f"integer max={worst_integer[0]:.3e} at {worst_integer[1]}")
