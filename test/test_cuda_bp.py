"""Exercise BP inside the full CUDA pipeline, including CPU fallback."""
import os

import numpy as np

from evaluation.algo7_study import mixed
from evaluation.common import SITING, downsample_plane
from evaluation.run import CORE, make_420_clip

CORE.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
CORE.num_threads = 4
fallback = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
# Compare the whole reconstruction with the same bound as test_cuda_v4.
tolerance = 0.0 if fallback else 2e-5


def compare(ref, out):
    assert out.props["_LGCR_cuda_pipeline"] == int(not fallback)
    assert out.props["_LGCR_bp_cuda"] == int(not fallback)
    error = max(np.max(abs(np.asarray(ref[i]) - np.asarray(out[i]))) for i in (1, 2))
    assert error <= tolerance, error
    return error


worst = 0.0
cases = 0
y, u, v = mixed(10001)
sources = []
options = dict(algo=7, kernel="spline36", bp=1, bpkernel="adaptive")
for loc in SITING:
    for k in ("lanczos", "area"):
        src = make_420_clip(y, downsample_plane(u, k, loc), downsample_plane(v, k, loc), loc)
        sources.append(src)
        for mode in ("adaptive", "area", "triangle", "mix", "lanczos", "auto"):
            for abp, margin in [(0, -1), (1, 0)]:
                opts = dict(options, bpkernel=mode, abp=abp, ar=margin)
                ref = CORE.lgcr.Recon(src, **opts).get_frame(0)
                assert ref.props.get("_LGCR_bp_confidence", 1) > 0
                out = CORE.lgcr.Recon(src, backend="cuda", **opts).get_frame(0)
                worst = max(worst, compare(ref, out))
                cases += 1

# Exercise different observations and chroma phases on concurrent requests.
src = CORE.std.Splice(sources).std.Loop()
cpu = CORE.lgcr.Recon(src, **options)
gpu = CORE.lgcr.Recon(src, backend="cuda", **options)
frames = [future.result() for future in [gpu.get_frame_async(n) for n in range(2 * len(sources))]]
for n, frame in enumerate(frames):
    compare(cpu.get_frame(n), frame)
    for i in (1, 2):
        np.testing.assert_array_equal(frame[i], frames[n % len(sources)][i])

# Reuse one plan with different plane contents, then change the phase and
# return to the original geometry. Fixed mixture forces a two-operator plan.
sequence = CORE.std.Splice([sources[i] for i in (0, 1, 0, 2, 3, 0, 1)])
opts = dict(options, bpkernel="mix")
cpu = CORE.lgcr.Recon(sequence, **opts)
gpu = CORE.lgcr.Recon(sequence, backend="cuda", **opts)
for n in range(sequence.num_frames):
    compare(cpu.get_frame(n), gpu.get_frame(n))

# Small axes and odd chroma widths exercise truncated filters and pitched rows.
for w, h in [(2, 2), (6, 22), (74, 58)]:
    src = make_420_clip(y[:h, :w], u[:h:2, :w:2], v[:h:2, :w:2], "left")
    for mode in ("area", "mix", "triangle"):
        opts = dict(options, bpkernel=mode, sparse=0)
        compare(CORE.lgcr.Recon(src, **opts).get_frame(0),
                CORE.lgcr.Recon(src, backend="cuda", **opts).get_frame(0))

# The tiled projection groups four rows and 32 columns per block.
# Cross the first full group of rows and both 32- and 128-column tails.
rng = np.random.default_rng(428)
for w, h in [(62, 20), (64, 22), (66, 24), (254, 30), (256, 32), (258, 34)]:
    luma = rng.random((h, w), dtype=np.float32)
    uv = rng.uniform(-.35, .35, (2, h // 2, w // 2)).astype(np.float32)
    for loc in SITING:
        clip = make_420_clip(luma, *uv, loc)
        for mode in ("mix", "lanczos", "triangle"):
            opts = dict(options, bpkernel=mode, ar=-1, abp=0)
            ref = CORE.lgcr.Recon(clip, **opts).get_frame(0)
            actual = CORE.lgcr.Recon(clip, backend="cuda", **opts).get_frame(0)
            worst = max(worst, compare(ref, actual))
            cases += 1

flat = CORE.std.BlankClip(src, length=1)
abstain = CORE.lgcr.Recon(flat, backend="cuda", **options).get_frame(0)
assert abstain.props["_LGCR_bp_confidence"] == 0
assert abstain.props["_LGCR_bp_cuda"] == 0
print(f"CUDA fallback={fallback}, {cases} matrix comparisons, max absolute error {worst:.3g}")
