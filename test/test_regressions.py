#!/usr/bin/env python3
"""Safety and correctness regressions for Recon and TRecon."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import vapoursynth as vs

from benchmark import bp_output_sample, bp_output_summary, compare_profiles, frame_profile

core = vs.core
core.num_threads = 2
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
core.std.LoadPlugin(os.environ.get("LGCR_PLUGIN", os.path.join(ROOT, "liblgcr.so")))

F444 = core.query_video_format(vs.YUV, vs.FLOAT, 32, 0, 0)
F420 = core.query_video_format(vs.YUV, vs.FLOAT, 32, 1, 1)


def arrays(frame):
    return [np.asarray(frame[p]).copy() for p in range(3)]


def assert_finite(frame, label):
    for p in range(3):
        assert np.isfinite(np.asarray(frame[p])).all(), f"{label}: non-finite plane {p}"


def test_profile_accounting():
    # The two component medians sum to 4, whereas the paired median is 11.
    samples = []
    for bp, output in ((1, 10), (2, 2), (10, 1)):
        frame = SimpleNamespace(props={
            "_LGCR_backProject_us": bp, "_LGCR_output_conversion_us": output,
            "_LGCR_bp_packed_output": 0, "_LGCR_cpu_fringe_detect_us": 3,
        })
        stages, _, _, cpu = frame_profile(frame)
        assert cpu["fringe_detect"] == 3 and sum(stages.values()) == bp + output
        samples.append(bp_output_sample(frame, stages))
    prior = bp_output_summary(samples)
    assert prior == {"bp_output_median_us": 11, "bp_packed_output": 0}
    prior["stage_median_us"] = {"backProject": 2, "output_conversion": 2, "buildDetail": 4}
    packed = {"bp_output_us": 5.5, "bp_packed_output": 1}
    current = bp_output_summary([packed])
    current["stage_median_us"] = {"backProject": 5.5, "output_conversion": 0, "buildDetail": 2}
    compare_profiles(current, prior)
    assert current["bp_output_speedup"] == 2 and current["stage_speedup"] == {"buildDetail": 2}
    assert bp_output_summary([{}]) == {}
    assert bp_output_summary([packed, samples[0]])["bp_packed_output"] is None


def test_degenerate_axes():
    for width, height in ((2, 2), (2, 64), (64, 2)):
        clip = core.std.BlankClip(width=width, height=height, format=F420, length=2,
                                  color=[0.4, 0.1, -0.1])
        assert_finite(core.lgcr.Recon(clip).get_frame(0), f"Recon {width}x{height}")
        assert_finite(core.lgcr.TRecon(clip).get_frame(0), f"TRecon {width}x{height}")
    print("degenerate 420 axes: OK")


def test_invalid_taps():
    clip = core.std.BlankClip(width=16, height=16, format=F420, length=1)
    for kernel in ("lanczos", "jinc"):
        for taps in (-1, 0, 65):
            try:
                core.lgcr.Recon(clip, kernel=kernel, taps=taps).get_frame(0)
            except vs.Error as exc:
                assert "1..64" in str(exc), str(exc)
            else:
                raise AssertionError(f"{kernel} taps={taps} was accepted")
    assert_finite(core.lgcr.Recon(clip, kernel="lanczos", taps=3).get_frame(0),
                  "host after invalid taps")
    print("invalid taps are recoverable: OK")


def test_retired_algorithms():
    clip = core.std.BlankClip(width=16, height=16, format=F420, length=1)
    for algo in (1, 3, 5):
        try:
            core.lgcr.Recon(clip, algo=algo).get_frame(0)
        except vs.Error as exc:
            assert "2 (guided), 4 (selector), 6 (detail transfer), 7 (competing models) or 8" in str(exc), str(exc)
        else:
            raise AssertionError(f"retired algo={algo} was accepted")
    assert_finite(core.lgcr.Recon(clip, algo=2).get_frame(0),
                  "host after retired algorithms")
    print("retired algorithms are rejected: OK")


def make_420(width, height, length, fill):
    blank = core.std.BlankClip(width=width, height=height, format=F420, length=length)

    def modify(n, f):
        f = f.copy()
        fill(n, f)
        return f

    return blank.std.ModifyFrame(blank, modify)


def test_invalid_floats():
    clip = core.std.BlankClip(width=32, height=32, format=F420, length=1)
    for name in ("reg", "sigma", "rescue", "qgate", "strength", "sdb", "ar", "b", "c", "bp"):
        for invalid in (float("inf"), float("nan")):
            try:
                core.lgcr.Recon(clip, kernel="bicubic", **{name: invalid})
            except vs.Error:
                continue
            raise AssertionError(f"unexpectedly accepted {name}={invalid}")


def test_large_float_tensor():
    # Finite gradients can produce a tensor whose squared terms overflow.
    # Exercise a non-vector-width tail and mixed ordinary / very large lanes.
    width, height = 54, 70
    y, x = np.mgrid[:height//2, :width//2]
    a = np.sin(2 * np.pi * x / 5) * np.sqrt(2)
    signal = np.where(x < 18, 1e14, .1) * a

    def fill(n, frame):
        np.asarray(frame[0])[:] = np.repeat(np.repeat(signal, 2, 0), 2, 1)
        np.asarray(frame[1])[:] = .2 * a
        np.asarray(frame[2])[:] = .025 * np.cos(2 * np.pi * y / 5)

    clip = make_420(width, height, 1, fill)
    for algo in (6, 7, 8):
        for sparse in (0, 1):
            out = core.lgcr.Recon(clip, algo=algo, bp=0, sparse=sparse)
            assert_finite(out.get_frame(0), f"large tensor algo={algo} sparse={sparse}")


def test_temporal_chroma_gate():
    width = height = 64
    yy, xx = np.mgrid[0:height, 0:width]
    y = (0.35 + 0.08 * np.sin(xx * 0.31) * np.cos(yy * 0.27)).astype(np.float32)

    def fill(n, frame):
        np.copyto(np.asarray(frame[0]), y)
        np.asarray(frame[1])[:] = 0.0 if n == 0 else 0.2
        np.asarray(frame[2])[:] = 0.0 if n == 0 else -0.2

    clip = make_420(width, height, 2, fill)
    single = core.lgcr.Recon(clip, strength=0.8, algo=2, sparse=0).get_frame(0)
    temporal = core.lgcr.TRecon(clip, strength=0.8, trad=3).get_frame(0)
    for p in range(3):
        assert np.array_equal(np.asarray(single[p]), np.asarray(temporal[p])), (
            f"chroma-inconsistent neighbor affected plane {p}")
    print("temporal block chroma gate: OK")


def test_boundary_deduplication():
    rng = np.random.default_rng(19)
    width = height = 64
    y = rng.random((height, width), dtype=np.float32)
    u = rng.uniform(-0.3, 0.3, (height // 2, width // 2)).astype(np.float32)
    v = rng.uniform(-0.3, 0.3, (height // 2, width // 2)).astype(np.float32)

    def fill(n, frame):
        np.copyto(np.asarray(frame[0]), y)
        np.copyto(np.asarray(frame[1]), u)
        np.copyto(np.asarray(frame[2]), v)

    clip = make_420(width, height, 2, fill)
    for n in (0, 1):
        reference = arrays(core.lgcr.TRecon(clip, trad=1).get_frame(n))
        for trad in (2, 3):
            candidate = core.lgcr.TRecon(clip, trad=trad).get_frame(n)
            for p in range(3):
                assert np.array_equal(reference[p], np.asarray(candidate[p])), (
                    f"boundary frame {n} changed with trad={trad}, plane {p}")
    print("temporal boundary deduplication: OK")


def test_444_identity():
    rng = np.random.default_rng(23)
    width, height = 48, 32
    expected = [rng.uniform(-0.4 if p else 0.0, 0.4 if p else 1.0,
                            (height, width)).astype(np.float32) for p in range(3)]
    blank = core.std.BlankClip(width=width, height=height, format=F444, length=1)

    def fill(n, f):
        f = f.copy()
        for p in range(3):
            np.copyto(np.asarray(f[p]), expected[p])
        return f

    clip = blank.std.ModifyFrame(blank, fill)
    output = core.lgcr.TRecon(clip, strength=0).get_frame(0)
    for p in range(3):
        assert np.array_equal(expected[p], np.asarray(output[p])), f"444 identity plane {p}"
    print("TRecon 444 strength=0 identity: OK")


test_profile_accounting()
test_degenerate_axes()
test_invalid_taps()
test_retired_algorithms()
test_invalid_floats()
test_large_float_tensor()
if "--asan" not in sys.argv:
    test_temporal_chroma_gate()
    test_boundary_deduplication()
    test_444_identity()
print("OK")
