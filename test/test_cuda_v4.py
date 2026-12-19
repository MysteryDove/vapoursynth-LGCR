"""Full CUDA v4, including padded strides, per-frame siting and model abstention."""
import os
from unittest.mock import patch

import numpy as np
import vapoursynth as vs

from evaluation.algo7_study import mixed
from evaluation.common import SITING, downsample_plane
from evaluation.run import PRESETS, CORE, make_420_clip
from gpu_temporal import source

CORE.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
CORE.num_threads = 4
resident = os.environ.get("LGCR_TEST_GPU_IO") == "1"
hidden = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
opts = dict(algo=7, kernel="spline36", bp=1, bpkernel="adaptive")
worst = 0.
models = 0.
count = 0


def render(src, options):
    if resident:
        src = src.std.GPUUpload()
    out = CORE.lgcr.Recon(src, backend="cuda", **options)
    if resident:
        assert out.gpu_resident
        return out.std.GPUDownload()
    return out


def compare(ref, out):
    global worst, models, count
    assert out.props["_LGCR_cuda_pipeline"] == int(not hidden)
    assert out.props["_LGCR_gpu_io"] == int(resident)
    if not resident or os.environ.get("LGCR_GPU_ASYNC") == "0":
        assert out.props["_LGCR_gpu_async"] == 0
    elif os.environ.get("LGCR_REQUIRE_ASYNC") == "1":
        assert out.props["_LGCR_gpu_async"] == 1
    assert "_ChromaLocation" not in out.props
    assert np.array_equal(ref[0], out[0])
    for prop in ("_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence"):
        if prop in ref.props:
            models = max(models, abs(out.props[prop] - ref.props[prop]))
    for p in (1, 2):
        error = np.abs(np.asarray(ref[p], dtype=float) - np.asarray(out[p]))
        if ref.format.sample_type == vs.SampleType.INTEGER:
            assert error.max() <= int(not hidden), (error.max(), ref.format)
        else:
            worst = max(worst, error.max())
            assert error.max() <= (0 if hidden else 2e-5), (error.max(), ref.props, out.props)
    count += 1


y, u, v = mixed(10001)
clips = []
for loc in SITING:
    for k in ("area", "lanczos", "bilinear"):
        src = make_420_clip(y, downsample_plane(u, k, loc), downsample_plane(v, k, loc), loc)
        clips.append(src)
        for cfg in (opts, dict(opts, bpkernel="mix", sparse=0, ar=-1)):
            compare(CORE.lgcr.Recon(src, **cfg).get_frame(0), render(src, cfg).get_frame(0))

sequence = CORE.std.Splice(clips)
cpu = CORE.lgcr.Recon(sequence, **opts)
cuda = render(sequence, opts)
pending = [cuda.get_frame_async(i) for i in range(len(clips))]
for i, f in enumerate(pending):
    compare(cpu.get_frame(i), f.result())


def check_workspace_reuse():
    # P16 at this width has aligned luma and padded 4:2:0 chroma on R81.
    # Fix siting so switching plans cannot serialize the adaptive readbacks.
    clip = source(16, 1056, 514, 8, (1, 0), correlated=True).std.SetFrameProps(_ChromaLocation=0)
    keys = ("_LGCR_bp_cuda", "_LGCR_bp_confidence", "_LGCR_bp_lanczos", "_LGCR_bp_triangle")
    for algo in (7, 8):
        with patch.dict(os.environ, LGCR_CUDA_SLOTS="1"):
            serial = CORE.lgcr.Recon(clip, algo=algo, backend="cuda")
            expected = [serial.get_frame(n) for n in range(len(clip))]
        assert len({tuple(f.props[k] for k in keys) for f in expected}) > 1
        actual = render(clip.std.Loop(times=2), dict(algo=algo))
        order = (5, 13, 2, 11, 8, 1, 15, 3, 7, 12, 0, 14, 6, 9, 4, 10)
        pending = [(i, actual.get_frame_async(i)) for i in order]
        for i, future in reversed(pending):
            n = i % len(clip)
            ref, out = expected[n], future.result(timeout=60)
            assert out.props["SequenceIndex"] == n
            compare(ref, out)
            for k in keys:
                assert ref.props[k] == out.props[k], (algo, i, k)
            for p in (1, 2):
                assert np.array_equal(ref[p], out[p]), (algo, i, p)


if not hidden:
    check_workspace_reuse()

if not resident:
    # Host TRecon uses CUDA for both passes, with a CPU fallback if hidden.
    for algo in (7, 8):
        for clip in (sequence, sequence.resize.Bilinear(format=PRESETS.YUV420P16)):
            ref = CORE.lgcr.TRecon(clip, algo=algo)
            gpu = CORE.lgcr.TRecon(clip, algo=algo, backend="cuda")
            work = [gpu.get_frame_async(i) for i in range(len(clip))]
            for i in reversed(range(len(work))):
                compare(ref.get_frame(i), work[i].result())

if resident:
    # A fixed BP model has no metadata wait to accidentally serialize the
    # producer. Keep many distinct GPU outputs live past the mapping cache
    # capacity, then read them in reverse order on a separate consumer.
    fixed = dict(opts, bpkernel="area")
    repeated = sequence.std.Loop(times=4)
    gpu = CORE.lgcr.Recon(repeated.std.GPUUpload(), backend="cuda", **fixed)
    held = [gpu.get_frame_async(i) for i in range(len(repeated))]
    frames = [future.result() for future in held]
    download = gpu.std.GPUDownload()
    expected = CORE.lgcr.Recon(sequence, **fixed)
    for i in reversed(range(len(frames))):
        compare(expected.get_frame(i % len(sequence)), download.get_frame(i))
    del frames, held, download, gpu

    # Keep siting fixed to avoid implicit synchronization by plan changes.
    # Vary source data and model vetoes while alternating the two input banks.
    burst = CORE.std.Splice([clips[0], CORE.std.BlankClip(clips[0]), clips[1], clips[2]])
    burst = burst.std.Loop(times=12)
    reference = CORE.lgcr.Recon(burst, backend="cuda", **opts)
    resident_out = render(burst, opts)
    work = [resident_out.get_frame_async(i) for i in range(len(burst))]
    for i in reversed(range(len(work))):
        ref, result = reference.get_frame(i), work[i].result()
        compare(ref, result)
        for p in (1, 2):
            assert np.array_equal(ref[p], result[p]), (i, p)
        assert ref.props["_LGCR_bp_cuda"] == result.props["_LGCR_bp_cuda"]

    # Put a color step at the second BP launch. A cropped CPU reference
    # covers the same boundary without allocating a tall CPU workspace.
    tall = CORE.std.BlankClip(width=16, height=131064, length=1, format=PRESETS.YUV420P16,
                              color=[32000, 40000, 26000])
    tall = tall.std.AddBorders(bottom=32, color=[32000, 26000, 40000])
    cfg = dict(algo=8, bp=1, bpkernel="area")
    ref = CORE.lgcr.Recon(tall.std.Crop(top=130944), **cfg).get_frame(0)
    result = render(tall, cfg).get_frame(0)
    assert result.props["_LGCR_cuda_pipeline"] == 1
    for p in (1, 2):
        error = np.asarray(ref[p])[-48:].astype(int) - np.asarray(result[p])[-48:]
        assert np.abs(error).max() <= 1, (p, np.abs(error).max())

for bits in (8, 10, 12, 14, 16, 32):
    sample_type = vs.SampleType.FLOAT if bits == 32 else vs.SampleType.INTEGER
    fmt = CORE.query_video_format(vs.ColorFamily.YUV, sample_type, bits, 1, 1)
    for w, h in ((2, 2), (18, 10), (62, 66), (126, 94), (402, 226)):
        clip = clips[0].resize.Bilinear(width=w, height=h, format=fmt)
        compare(CORE.lgcr.Recon(clip, **opts).get_frame(0), render(clip, opts).get_frame(0))

# A bare backend="cuda" request must run the full v4 preset. Keep frame numbers and
# sample values changing when the adaptive input banks are reused. Include
# arbitrary integer formats which zimg cannot produce via resize.
for bits in range(8, 17):
    fmt = CORE.query_video_format(vs.ColorFamily.YUV, vs.SampleType.INTEGER, bits, 1, 1)
    blank = CORE.std.BlankClip(width=258, height=130, format=fmt, length=12)

    def fill_integer(n, f, bits=bits):
        out = f.copy()
        rng = np.random.default_rng(1000*bits+n)
        for p in range(3):
            plane = np.asarray(out[p])
            plane[:] = rng.integers(0, 1 << bits, plane.shape, dtype=plane.dtype)
            plane[0, :4] = [0, 1, (1 << bits)-2, (1 << bits)-1]
        out.props["_ChromaLocation"] = n // 2
        return out

    src = blank.std.ModifyFrame(blank, fill_integer)
    expected = CORE.lgcr.Recon(src, **opts)
    explicit = render(src, opts)
    default = render(src, {})
    assert default.format.id == CORE.query_video_format(vs.ColorFamily.YUV, vs.SampleType.INTEGER, bits, 0, 0).id
    pending = [default.get_frame_async(n) for n in range(len(src))]
    for n in reversed(range(len(src))):
        actual = pending[n].result()
        compare(expected.get_frame(n), actual)
        pinned = explicit.get_frame(n)
        for plane in (1, 2):
            assert np.array_equal(pinned[plane], actual[plane]), (bits, n, plane)
        for key in ("_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence"):
            assert pinned.props[key] == actual.props[key]


# Use an actual fringe, including the no-BP and direct float output paths.
x = np.indices((34, 66))[1] - 31
ridge = .25 + .65 * np.exp(-.5 * (x / 1.7)**2)
t = x[::2, ::2]
q = .05 * (np.exp(-.5 * ((t + 2) / 1.1)**2) - np.exp(-.5 * ((t - 2) / 1.1)**2))
# Vary the background along U-V so this tests the tangent detector.
base = .052 * np.tanh(t / 2.) - .11 * np.exp(-.5 * (t / 1.7)**2) + .08
stripe = make_420_clip(ridge, q + base, q - base, "left")
short = ridge.copy()
short[:10] = short[24:] = .25
extended = make_420_clip(short, q + base, q - base, "left")


def bright(s):
    return .65 * np.exp(-.5 * ((x + s) / 1.7)**2) * (short > .25)


shifted = downsample_plane(.33 * (bright(.35) - bright(-.35)), "area", "left")
tip = make_420_clip(short, shifted + base, shifted - base, "left")
for clip in (stripe, extended, tip, tip.resize.Bilinear(format=PRESETS.YUV420P16, dither_type="none")):
    for cfg in (dict(algo=8), dict(algo=8, bp=0), dict(fringebp=True),
                dict(algo=8, bm=True, sparse=False)):
        ref = CORE.lgcr.Recon(clip, **cfg).get_frame(0)
        compare(ref, render(clip, cfg).get_frame(0))

# Put a short highlight across the 208-pixel projection boundary. Both
# output blocks must retain their pre-BP samples even with direct floats.
wide = vs.core.std.StackHorizontal([tip] * 4)
wide = wide.std.Crop(left=22, right=8)
for cfg in (dict(algo=8), dict(algo=8, bp=0), dict(algo=8, bpkernel="area")):
    compare(CORE.lgcr.Recon(wide, **cfg).get_frame(0), render(wide, cfg).get_frame(0))

# Move the highlight across tile boundaries and then remove it. Sparse
# smoothing and the integer fringe mask share storage. A stale tag would
# desaturate the next frame even though its luma is completely flat.
highlight = tip.resize.Bilinear(format=PRESETS.YUV420P16, dither_type="none")
background = [16384, 40000, 38000]
flat = CORE.std.BlankClip(highlight, width=322, height=162, color=background, length=1)
burst = []
for left in (0, 30, 64, 126, 192, 256):
    burst += [highlight.std.AddBorders(left=left, right=256 - left, top=62, bottom=66, color=background), flat]
burst = CORE.std.Splice(burst)
for gain in (0, 1):
    cfg = dict(algo=8, bp=gain, sparse=True, stretch=2)
    ref = CORE.lgcr.Recon(burst, **cfg)
    actual = render(burst, cfg)
    for n in range(len(burst)):
        compare(ref.get_frame(n), actual.get_frame(n))

# Dedicated host slots reuse guide storage for the packed integer output.
# The fringe mask must survive both the BP and no-BP writes into that buffer.
if not resident and not hidden:
    with patch.dict(os.environ, LGCR_CUDA_SLOTS="1"):
        for fmt in (PRESETS.YUV420P8, PRESETS.YUV420P16):
            clip = wide.resize.Bilinear(format=fmt, dither_type="none")
            for gain in (0., 1.):
                cfg = dict(algo=8, bp=gain)
                compare(CORE.lgcr.Recon(clip, **cfg).get_frame(0), render(clip, cfg).get_frame(0))

# Exercise two- and four-patch Haar groups, clamped anchors and the
# transition between bands. Verify that a skipped BM pass would fail.
for w, h in ((8, 8), (12, 8), (32, 32), (130, 390)):
    rng = np.random.default_rng(w)
    src = make_420_clip(np.full((h, w), .4, dtype='f'),
                        rng.normal(.08, .005, (h // 2, w // 2)).astype('f'),
                        rng.normal(-.06, .005, (h // 2, w // 2)).astype('f'), 'left')
    for bits in (16, 32):
        clip = src if bits == 32 else src.resize.Bilinear(format=PRESETS.YUV420P16, dither_type="none")
        for sparse in (0, 1):
            cfg = dict(opts, bm=True, sparse=sparse, bp=float(sparse))
            ref = CORE.lgcr.Recon(clip, **cfg).get_frame(0)
            actual = render(clip, cfg).get_frame(0)
            compare(ref, actual)
            if w >= 32:
                base = CORE.lgcr.Recon(clip, **dict(cfg, bm=False)).get_frame(0)
                assert not np.array_equal(actual[1], base[1])

flat = CORE.std.BlankClip(clips[0])
out = render(flat, opts).get_frame(0)
assert out.props["_LGCR_bp_cuda"] == 0
compare(CORE.lgcr.Recon(flat, **opts).get_frame(0), out)

# Constant U/V have zero variance. The positive noise floor must survive
# squaring in FP32 even when sigma is too small for a normal product.
neutral = make_420_clip(y, np.zeros_like(u[::2, ::2]), np.zeros_like(v[::2, ::2]), "left")
tiny = dict(opts, sigma=1e-30, sparse=False)
compare(CORE.lgcr.Recon(neutral, **tiny).get_frame(0), render(neutral, tiny).get_frame(0))
assert models <= .002, models
print(f"v4 GPU-resident={resident} hidden={hidden} frames={count} worst={worst} model delta={models}")
