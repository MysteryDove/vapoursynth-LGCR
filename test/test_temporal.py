#!/usr/bin/env python3
"""Temporal reconstruction, sample phases, scene boundaries and random access."""
import os
from pathlib import Path

import numpy as np
import vapoursynth as vs

os.environ["LGCR_PROFILE"] = "1"
core = vs.core
core.num_threads = 4
root = Path(__file__).resolve().parents[1]
core.std.LoadPlugin(os.environ.get("LGCR_PLUGIN", str(root / "liblgcr.so")))


def source(w=98, h=82, bits=32, sw=1, sh=1, count=7, noise=0., pan=0, hue=None, cut=None):
    fmt = core.query_video_format(vs.YUV, vs.FLOAT if bits == 32 else vs.INTEGER, bits, sw, sh)
    blank = core.std.BlankClip(width=w, height=h, format=fmt, length=count)

    def fill(n, f):
        out = f.copy()
        rng = np.random.default_rng(87 + n)
        out.props["_ChromaLocation"] = 1
        out.props["SequenceIndex"] = n
        if cut and cut[0] == n:
            out.props[cut[1]] = 1
        for p in range(3):
            a = np.asarray(out[p])
            y, x = np.indices(a.shape)
            if p:
                x = (x + .5) * (1 << sw) - .5
                y = (y + .5) * (1 << sh) - .5
            x -= n * pan
            if p == 0:
                value = .5 + .18 * np.sin(.47 * x + .17 * y) + .11 * np.cos(.37 * y)
            else:
                value = .027 * np.sin(1.23 * x + .13 * y) + .002 * np.cos(y)
                value += rng.normal(0., noise, a.shape)
                if hue:
                    value += hue[n]
                if p == 2:
                    value *= -.75
            a[:] = value if bits == 32 else np.rint((value + (.5 if p else 0.)) * ((1 << bits) - 1))
        return out

    return blank.std.ModifyFrame(blank, fill)


def equal(a, b):
    for p in range(3):
        np.testing.assert_array_equal(np.asarray(a[p]), np.asarray(b[p]))


def test_routing():
    for args in [(2, 2, 8), (34, 18, 10), (70, 50, 16), (20, 18, 32),
                 (34, 19, 12, 1, 0), (17, 31, 32, 0, 0), (1, 1, 16, 0, 0)]:
        clip = source(*args, pan=1)
        clip.std.SetVideoCache(mode=1, fixedsize=1, maxsize=len(clip))
        src = clip.get_frame(3)
        equal(core.lgcr.TRecon(clip).get_frame(3),
              core.lgcr.TRecon(clip, algo=2, kernel="lanczos", sparse=False).get_frame(3))
        for algo in (2, 6, 7, 8):
            if algo == 8 and len(args) > 3:
                continue
            opts = dict(algo=algo, sparse=algo != 2)
            ref = core.lgcr.Recon(clip, **opts).get_frame(3)
            equal(core.lgcr.TRecon(clip, trad=0, **opts).get_frame(3), ref)
            equal(core.lgcr.TRecon(clip[3], trad=8, **opts).get_frame(0), ref)
            f = core.lgcr.TRecon(clip, trad=2, tsearch=3, **opts).get_frame(3)
            assert f.format.id == ref.format.id
            assert f.props["SequenceIndex"] == 3 and "_ChromaLocation" not in f.props
            assert np.asarray(f[0]).ctypes.data == np.asarray(src[0]).ctypes.data
            assert all(np.isfinite(np.asarray(f[p])).all() for p in (1, 2))
            assert f.props["_LGCR_cpu_motion_search_us"] > 0
            assert (f.props["_LGCR_cpu_temporal_fusion_us"] > 0) == (algo != 2)
            a = core.lgcr.TRecon(clip[:2], trad=8, **opts)
            b = core.lgcr.TRecon(clip[:2], trad=1, **opts)
            for i in range(2):
                equal(a.get_frame(i), b.get_frame(i))

    clip = source()
    for opts in [dict(algo=7, bp=0, loc="left", kernel="spline16"),
                 dict(algo=8, fringebp=False, bpkernel="mix"), dict(algo=7, strength=0)]:
        equal(core.lgcr.TRecon(clip, trad=0, **opts).get_frame(3), core.lgcr.Recon(clip, **opts).get_frame(3))
    equal(core.lgcr.TRecon(clip, algo=7, strength=0).get_frame(3),
          core.lgcr.Recon(clip, algo=7, strength=0).get_frame(3))


def test_boundaries():
    # Each of the two flags alone must fence off *all* more distant frames.
    for cut in [(2, "_SceneChangeNext"), (3, "_SceneChangePrev")]:
        clip = source(noise=.003, cut=cut)
        for algo in (2, 6, 7, 8):
            joined = core.lgcr.TRecon(clip, algo=algo, trad=4)
            for start, end, n in [(0, 3, 1), (0, 3, 2), (3, 7, 3), (3, 7, 4)]:
                split = core.lgcr.TRecon(clip[start:end], algo=algo, trad=4)
                equal(joined.get_frame(n), split.get_frame(n - start))

    # No metadata or brightness change to signal this chroma-only cut.
    clip = source(hue=[.15, .15, .15, 0., .15, .15, .15])
    for algo in (6, 7, 8):
        equal(core.lgcr.TRecon(clip, algo=algo, trad=3).get_frame(3),
              core.lgcr.Recon(clip, algo=algo).get_frame(3))


def test_motion():
    def uv(node, n):
        with node.get_frame(n) as f:
            return np.stack([np.asarray(f[p]) for p in (1, 2)])

    def flicker(node):
        # Subtract the known one-pixel translation before measuring phase error.
        return np.abs(uv(node, 2) - np.roll(uv(node, 3), -1, axis=2))[:, 16:-16, 16:-16].mean()

    pan = source(pan=1)
    noise = source(noise=.004)
    for algo in (6, 7, 8):
        spatial = core.lgcr.Recon(pan, algo=algo)
        temporal = core.lgcr.TRecon(pan, algo=algo)
        assert flicker(temporal) < .65 * flicker(spatial)
        clean = uv(core.lgcr.Recon(source(), algo=algo), 3)
        before = uv(core.lgcr.Recon(noise, algo=algo), 3)
        after = uv(core.lgcr.TRecon(noise, algo=algo, tsearch=0), 3)
        assert np.mean((after - clean)**2) < .8 * np.mean((before - clean)**2)
        # Requests arrive out of order and overlap in the spatial node's cache.
        order = [6, 1, 3, 0, 2, 5, 4, 1]
        concurrent = core.lgcr.TRecon(pan, algo=algo)
        requests = [concurrent.get_frame_async(n) for n in order]
        for n, future in zip(order, requests):
            equal(future.result(), temporal.get_frame(n))
    for kernel in ("bilinear", "bicubic", "jinc", "spline16", "spline36", "lanczos"):
        node = core.lgcr.TRecon(noise, algo=2, kernel=kernel)
        assert np.isfinite(uv(node, 2)).all()
        assert not np.array_equal(uv(node, 2), uv(core.lgcr.TRecon(noise, algo=2, kernel=kernel, trad=0), 2))


def test_validation():
    clip = source()
    for opts in [dict(algo=i) for i in (0, 1, 3, 4, 5, 9)] + [
        dict(trad=-1), dict(trad=9), dict(tsearch=-1), dict(tsearch=65),
        dict(tsad=0), dict(tsad=float("nan")), dict(tsad=float("inf")),
        dict(algo=6, bpkernel="mix"), dict(algo=2, backend="cuda"),
        dict(algo=6, backend="vulkan"), dict(algo=7, strength=float("nan")),
    ]:
        try:
            core.lgcr.TRecon(clip, **opts)
        except vs.Error:
            continue
        raise AssertionError(f"accepted invalid arguments {opts}")


test_routing()
test_boundaries()
test_motion()
test_validation()
print("Temporal reconstruction, motion, cuts and validation passed")
