"""CUDA motion search and chroma fusion on host and R81 resident frames."""
import os

import numpy as np
import vapoursynth as vs

from gpu_temporal import check_edges, source

core = vs.core
core.num_threads = 4
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
resident = os.getenv("LGCR_TEST_GPU_IO") == "1"
hidden = os.getenv("CUDA_VISIBLE_DEVICES") == ""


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
    assert not out.props.get("_LGCR_temporal_vulkan", 0), label
    assert out.props["SequenceIndex"] == ref.props["SequenceIndex"], label
    for key in ("_SceneChangePrev", "_SceneChangeNext"):
        assert out.props.get(key) == ref.props.get(key), (label, key)
    assert np.array_equal(out[0], ref[0]), label
    # On correlated P16 edges the two passes can round in opposite
    # directions. This also occurs with CPU fusion of CUDA spatial taps.
    integer_tol = 2 if out.format.bits_per_sample == 16 else 1
    tol = 0 if exact or hidden else (integer_tol if out.format.sample_type == vs.SampleType.INTEGER else 2e-5)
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
check_edges(render, compare, "_LGCR_temporal_cuda")
check_models()
print(f"CUDA temporal reconstruction passed, resident={resident}, hidden={hidden}")
