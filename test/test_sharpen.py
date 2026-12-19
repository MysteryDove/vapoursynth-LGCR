#!/usr/bin/env python3
"""Check Sharpen against an independent 5x5 bilateral high-pass reference."""
import os
from pathlib import Path

import numpy as np
import vapoursynth as vs


os.environ["LGCR_PROFILE"] = "1"
core = vs.core
core.num_threads = 2
root = Path(__file__).resolve().parents[1]
core.std.LoadPlugin(os.environ.get("LGCR_PLUGIN", str(root / "liblgcr.so")))


def make_source(width, height, sw, sh, bits):
    fmt = core.query_video_format(vs.YUV, vs.FLOAT if bits == 32 else vs.INTEGER, bits, sw, sh)
    blank = core.std.BlankClip(width=width, height=height, format=fmt, length=6)

    def fill(n, f):
        frame = f.copy()
        rng = np.random.default_rng(817)
        for p in range(3):
            plane = np.asarray(frame[p])
            values = rng.uniform(.1, .9, size=plane.shape)
            plane[:] = values - .5 * (p != 0) if bits == 32 else np.rint(values * ((1 << bits) - 1))
        frame.props["_ChromaLocation"] = n
        return frame

    return blank.std.ModifyFrame(blank, fill)


def window(a):
    return np.lib.stride_tricks.sliding_window_view(np.pad(a, 2, mode="edge"), (5, 5))


def sharpen(a, guide=None, center=None, alpha=.3, sigma=.01, sratio=.15, gspatial=1.2, ar=0):
    samples = window(a)
    delta = a[..., None, None] - samples
    levels = delta if guide is None else center[..., None, None] - window(guide)
    slopes = np.abs(delta[..., [2, 2, 1, 3], [1, 3, 2, 2]])
    scale = np.maximum(sigma, sratio * np.abs(levels).max(axis=(-2, -1)))
    scale = np.maximum(scale, 3 * np.median(slopes, axis=-1))
    y, x = np.mgrid[-2:3, -2:3]
    spatial = 1 / (1 + (x*x + y*y) / gspatial**2)
    spatial[2, 2] = 0
    weights = spatial / (1 + (levels / scale[..., None, None])**2)
    result = a + alpha * (weights * delta).sum(axis=(-2, -1)) / weights.sum(axis=(-2, -1))
    if ar >= 0:
        result = np.clip(result, samples.min(axis=(-2, -1)) - ar, samples.max(axis=(-2, -1)) + ar)
    return result


def chroma_guide(y, shape, location):
    h, w = shape
    rh, rw = y.shape[0] // h, y.shape[1] // w
    dx = -.5 if rw > 1 and location in (0, 2, 4) else 0
    dy = [0, 0, -.5, -.5, .5, .5][location] if rh > 1 else 0
    cy = (np.arange(h) + .5) * rh - .5 + dy
    cx = (np.arange(w) + .5) * rw - .5 + dx
    # The point and footprint agree on centered samples only.
    center = np.mean([y[fy(cy).astype(int)[:, None], fx(cx).astype(int)]
                      for fy in (np.floor, np.ceil) for fx in (np.floor, np.ceil)], axis=0)
    r, c = np.indices(y.shape)
    guide = np.array([[y[(r >= yy - rh/2) & (r < yy + rh/2) &
                         (c >= xx - rw/2) & (c < xx + rw/2)].mean()
                       for xx in cx] for yy in cy])
    return dict(guide=guide, center=center)


def check(width, height, sw, sh, bits, **params):
    source = make_source(width, height, sw, sh, bits)
    output = core.lgcr.Sharpen(source, **params)
    assert output.format.id == source.format.id
    assert (output.width, output.height) == (width, height)
    peak = 1 if bits == 32 else (1 << bits) - 1
    frames = [output.get_frame_async(n) for n in range(6)]
    for n, future in enumerate(frames):
        src = source.get_frame(n)
        dst = future.result()
        assert dst.props["_ChromaLocation"] == n
        assert dst.props["_LGCR_taps_visited"] == 24 * sum(np.asarray(src[p]).size for p in range(3))
        inp = [np.asarray(src[p]).astype(np.float64) / peak for p in range(3)]
        y = sharpen(inp[0], **params)
        guide = chroma_guide(y, inp[1].shape, n) if sw or sh else {}
        for p in range(3):
            expected = y if p == 0 else sharpen(inp[p], **guide, **params)
            if bits != 32:
                expected = np.clip(np.rint(expected * peak), 0, peak)
            np.testing.assert_allclose(np.asarray(dst[p]), expected, rtol=0,
                                       atol=2e-6 if bits == 32 else 1,
                                       err_msg=f"{width}x{height} {bits}-bit location {n} plane {p}")


check(1, 1, 0, 0, 32)
check(2, 2, 1, 1, 8)
check(19, 11, 0, 0, 16, alpha=-.2)
check(34, 15, 1, 0, 32, alpha=.7, ar=-1)
check(34, 18, 1, 1, 32)
check(34, 18, 1, 1, 10, alpha=.55, sigma=.05, sratio=.25, ar=.02, gspatial=2)

source = make_source(34, 18, 1, 1, 16)
src = source.get_frame(0)
for params in (dict(alpha=0), dict(gspatial=1e-32)):
    dst = core.lgcr.Sharpen(source, **params).get_frame(0)
    for p in range(3):
        np.testing.assert_array_equal(np.asarray(src[p]), np.asarray(dst[p]))

# With the hull clamp disabled, both signs can exceed the signed int range.
flat = core.std.BlankClip(width=17, height=3, format=vs.YUV444P16, color=[32768] * 3)


def impulses(n, f):
    frame = f.copy()
    np.asarray(frame[0])[1, [4, 12]] = [49152, 16384]
    return frame


extreme = core.lgcr.Sharpen(flat.std.ModifyFrame(flat, impulses), alpha=1e8, ar=-1).get_frame(0)
np.testing.assert_array_equal(np.asarray(extreme[0])[1, [4, 12]], [65535, 0])

for name, value in (("alpha", float("nan")), ("ar", float("inf")),
                    ("sigma", 0), ("sratio", -1), ("gspatial", 0)):
    try:
        core.lgcr.Sharpen(source, **{name: value})
    except vs.Error:
        continue
    raise AssertionError(f"Sharpen accepted {name}={value}")
print("Sharpen reference, formats, chroma siting and frame parallelism: OK")
