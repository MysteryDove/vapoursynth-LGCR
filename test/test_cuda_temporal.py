"""CUDA motion search and chroma fusion on host and R81 resident frames."""
import os

import numpy as np
import vapoursynth as vs

core = vs.core
core.num_threads = 4
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
resident = os.getenv("LGCR_TEST_GPU_IO") == "1"
hidden = os.getenv("CUDA_VISIBLE_DEVICES") == ""


def source(bits, w, h, count, pan, cut=None, hue_cut=False, correlated=False, periodic=False):
    fmt = core.query_video_format(vs.YUV, vs.FLOAT if bits == 32 else vs.INTEGER, bits, 1, 1)
    blank = core.std.BlankClip(format=fmt, width=w, height=h, length=count)

    def fill(n, f):
        out = f.copy()
        out.props["SequenceIndex"] = n
        # Stale diagnostics from a previous filter must not turn a spatial
        # bypass or a cut into a reported temporal pass.
        out.props["_LGCR_temporal_cuda"] = 1
        out.props["_LGCR_bp_confidence"] = .99
        # Exercise plan changes while previously reconstructed frames remain cached.
        loc = n % 6 if correlated else 1
        out.props["_ChromaLocation"] = loc
        if cut and n == cut[0]:
            for flag in cut[1:]:
                out.props[flag] = 1
        rng = np.random.default_rng(903 + n)
        for p in (0, 1, 2):
            a = np.asarray(out[p])
            y, x = np.indices(a.shape)
            if p:
                x = 2*x + .5*(loc & 1)
                y = 2*y + (.5 if loc < 2 else float(loc >= 4))
            x, y = x - n*pan[0], y - n*pan[1]
            texture = .17*np.sin(.47*x + .17*y) + .11*np.cos(.37*y + .034*x)
            if p == 0:
                value = .5 + texture
                if periodic:
                    value = .35 + .25*(x % 2) + .08*np.sin(.53*y)
            else:
                # Correlated patches produce distinct adaptive BP metadata per frame.
                value = .7*texture if correlated else .023*np.sin(1.23*x + .13*y)
                value += rng.normal(0., .0015 if correlated else .003, a.shape)
                if hue_cut and n != count // 2:
                    value += .15
                if p == 2:
                    value *= -.75
            a[:] = value if bits == 32 else np.rint((value + (.5 if p else 0.)) * ((1 << bits) - 1))
        return out

    return blank.std.ModifyFrame(blank, fill)


def render(clip, temporal, **opts):
    if resident:
        clip = clip.std.GPUUpload()
    filter_ = core.lgcr.TRecon if temporal else core.lgcr.Recon
    node = filter_(clip, backend="cuda", **opts)
    if resident:
        assert node.gpu_resident
        node = node.std.GPUDownload()
    return node


def compare(ref, out, label, exact=False):
    assert out.format.id == ref.format.id and "_ChromaLocation" not in out.props, label
    assert out.props["SequenceIndex"] == ref.props["SequenceIndex"], label
    for key in ("_SceneChangePrev", "_SceneChangeNext"):
        assert out.props.get(key) == ref.props.get(key), (label, key)
    assert np.array_equal(out[0], ref[0]), label
    # On correlated P16 edges the two passes can round in opposite
    # directions. This also occurs with CPU fusion of CUDA spatial taps.
    integer_tol = 2 if out.format.bits_per_sample == 16 else 1
    tol = 0 if exact or hidden else (integer_tol if out.format.sample_type == vs.INTEGER else 2e-5)
    for p in (1, 2):
        error = np.abs(np.asarray(out[p], dtype=float) - np.asarray(ref[p])).max()
        assert error <= tol, (label, p, error)


def check_temporal(bits, w, h, algo, trad, search, pan):
    count = 2*max(1, trad) + 1
    clip = source(bits, w, h, count, pan, correlated=trad in (2, 3))
    opts = dict(algo=algo, bp=int(trad != 1), bpkernel="area" if trad == 8 else "adaptive")
    temporal = dict(opts, trad=trad, tsearch=search, tsad=.05 if trad == 7 else .02)
    cpu = core.lgcr.TRecon(clip, **temporal)
    spatial = render(clip, False, **opts)
    gpu = render(clip, True, **temporal)
    host = core.lgcr.TRecon(clip, backend="cuda", **temporal) if resident else None
    center = count // 2
    # Overlap both one-sided windows, all 16 references and a repeated request.
    order = [center, 0, count - 1, center]
    if trad == 8:
        order += [13, 2, 6, 15, 3, 11, 9, 4]
    requests = [(n, gpu.get_frame_async(n)) for n in order]
    for n, future in reversed(requests):
        label = bits, w, h, algo, trad, search, n
        out = future.result(timeout=90)
        compare(cpu.get_frame(n), out, label)
        if host is not None:
            compare(host.get_frame(n), out, label, exact=True)
        base = spatial.get_frame(n)
        assert out.props["SequenceIndex"] == n, label
        assert out.props["_LGCR_cuda_pipeline"] == int(not hidden), label
        assert out.props["_LGCR_gpu_io"] == int(resident), label
        for prop in ("_LGCR_gpu_async", "_LGCR_bp_cuda"):
            assert out.props[prop] == base.props[prop], (label, prop)
        if opts["bp"] and opts["bpkernel"] == "adaptive":
            for prop in ("_LGCR_bp_confidence", "_LGCR_bp_triangle", "_LGCR_bp_lanczos"):
                assert out.props[prop] == base.props[prop], (label, prop)
        else:
            assert "_LGCR_bp_confidence" not in out.props, label
        if not resident or os.getenv("LGCR_GPU_ASYNC") == "0":
            assert out.props["_LGCR_gpu_async"] == 0, label
        elif os.getenv("LGCR_REQUIRE_ASYNC") == "1":
            assert out.props["_LGCR_gpu_async"] == 1, label
        assert out.props.get("_LGCR_temporal_cuda", 0) == int(bool(trad) and not hidden), label
        if not trad:
            compare(base, out, label, exact=True)
        else:
            changed = any(not np.array_equal(out[p], base[p]) for p in (1, 2))
            if n == center:
                # The noisy center must actually change after fusion.
                assert changed, label


def check_ties():
    # A periodic stripe matches at both -1 and +1. The earliest equal-length
    # displacement wins. One-sided fusion exposes the selected chroma sample.
    clip = source(32, 82, 50, 2, (1, 0), periodic=True)
    opts = dict(algo=7, trad=1, tsearch=1)
    ref = core.lgcr.TRecon(clip, **opts)
    gpu = render(clip, True, **opts)
    for n in (0, 1):
        compare(ref.get_frame(n), gpu.get_frame(n), ("tie", n))


def check_confidence_boundary():
    # For 64 identical chroma residuals a tree reduction and row-order
    # accumulation fall on opposite sides of the 0.05 confidence cutoff.
    fmt = core.query_video_format(vs.YUV, vs.FLOAT, 32, 1, 1)
    a = core.std.BlankClip(format=fmt, width=16, height=16, length=1, color=[.5, 0., 0.])
    for tsad, delta in [(.019, .005408114288002253), (.021, .005977385677397251)]:
        b = core.std.BlankClip(a, color=[.5, delta, 0.])
        clip = core.std.Splice([a.std.SetFrameProps(SequenceIndex=0),
                                b.std.SetFrameProps(SequenceIndex=1)])
        opts = dict(algo=7, bp=0, trad=1, tsearch=0, tsad=tsad)
        ref = core.lgcr.TRecon(clip, **opts)
        gpu = render(clip, True, **opts)
        for n in (0, 1):
            compare(ref.get_frame(n), gpu.get_frame(n), ("confidence", tsad, n))


def check_cuts():
    # Either flag must stop *all* more distant references, in both directions.
    for algo, flag in [(7, (2, "_SceneChangeNext")), (8, (3, "_SceneChangePrev"))]:
        clip = source(16, 66, 50, 7, (0, 0), cut=flag)
        opts = dict(algo=algo, trad=4, tsearch=0)
        full = render(clip, True, **opts)
        for start, end, n in [(0, 3, 2), (3, 7, 3)]:
            split = render(clip[start:end], True, **opts)
            out = full.get_frame(n)
            compare(split.get_frame(n - start), out, (flag, n), exact=True)
            compare(core.lgcr.TRecon(clip, **opts).get_frame(n), out, (flag, n))

    # A color jump with unchanged luma has no scene tag or motion cue.
    clip = source(32, 82, 50, 7, (0, 0), hue_cut=True)
    base = render(clip, False, algo=8).get_frame(3)
    out = render(clip, True, algo=8, trad=3).get_frame(3)
    compare(base, out, "chroma-only cut", exact=True)

    # No usable references, either within a clip or at a singleton.
    clip = source(10, 70, 50, 7, (1, 0), cut=(3, "_SceneChangePrev", "_SceneChangeNext"))
    base = render(clip, False, algo=7).get_frame(3)
    for node, n in [(clip, 3), (clip[3], 0)]:
        out = render(node, True, algo=7, trad=8).get_frame(n)
        compare(base, out, ("isolated", n), exact=True)
        assert not out.props.get("_LGCR_temporal_cuda", 0)


def check_models():
    clip = source(16, 132, 78, 5, (1, 0))
    for mode in ("mix", "auto", "fit", "hard"):
        opts = dict(algo=8, bpkernel=mode, bp=1, bm=mode == "mix")
        if resident and mode != "mix":
            try:
                render(clip, True, **opts)
            except vs.Error as exc:
                assert "adaptive or fixed BP" in str(exc)
            else:
                raise AssertionError(f"resident TRecon accepted a CPU-only estimator: {mode}")
            continue
        out = render(clip, True, **opts).get_frame(2)
        base = render(clip, False, **opts).get_frame(2)
        compare(core.lgcr.TRecon(clip, **opts).get_frame(2), out, mode)
        assert out.props.get("_LGCR_temporal_cuda", 0) == int(not hidden)
        for prop in ("_LGCR_bp_confidence", "_LGCR_bp_triangle", "_LGCR_bp_lanczos"):
            assert out.props[prop] == base.props[prop], (mode, prop)


# Include cropped 16x16 blocks, padded rows and a true 64-pixel displacement.
for case in [(8, 62, 34, 7, 0, 0, (0, 0)), (32, 2, 2, 7, 1, 0, (0, 0)),
             (10, 18, 10, 8, 1, 0, (0, 0)), (16, 82, 50, 8, 1, 32, (1, 0)),
             (16, 66, 50, 7, 2, 6, (1, 0)),
             (16, 192, 96, 7, 1, 6, (1, 0)), (32, 96, 74, 8, 2, 6, (-3, 2)),
             (8, 80, 46, 7, 1, 6, (0, -1)),
             (32, 98, 66, 8, 3, 2, (-1, 1)), (8, 62, 34, 7, 4, 4, (2, 0)),
             (16, 150, 34, 8, 5, 64, (64, 0)), (10, 34, 70, 7, 6, 3, (0, -1)),
             (16, 82, 50, 8, 7, 7, (1, 0)), (32, 98, 82, 7, 8, 8, (1, 0))]:
    check_temporal(*case)
check_ties()
check_confidence_boundary()
check_cuts()
check_models()
print(f"CUDA temporal reconstruction passed, resident={resident}, hidden={hidden}")
