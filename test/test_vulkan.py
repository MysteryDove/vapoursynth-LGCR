"""Vulkan spatial and temporal reconstruction on host and R81 GPU frames."""
import os

import numpy as np
import vapoursynth as vs

from evaluation.algo7_study import mixed
from evaluation.common import SITING, downsample_plane
from evaluation.run import PRESETS, CORE as core, make_420_clip
from gpu_temporal import check_edges, source

core.num_threads = 4
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
resident = os.getenv("LGCR_TEST_GPU_IO") == "1"
model_props = ("_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence")
worst = {"float": 0., "integer": 0., "model": 0.}


def render(clip, temporal=False, **opts):
    if resident:
        clip = clip.std.GPUUpload()
    op = core.lgcr.TRecon if temporal else core.lgcr.Recon
    node = op(clip, backend="vulkan", **opts)
    if resident:
        assert node.gpu_resident
        return node.std.GPUDownload()
    return node


def compare(ref, out, label, exact=False):
    props = out.props
    assert props["_LGCR_vulkan_pipeline"] == 1, label
    assert props["_LGCR_gpu_io"] == int(resident), label
    if not os.getenv("LGCR_PROFILE"):
        assert props["_LGCR_gpu_async"] == int(resident and os.getenv("LGCR_GPU_ASYNC") != "0"), label
    assert not props.get("_LGCR_temporal_cuda", 0), label
    assert out.format.id == ref.format.id and "_ChromaLocation" not in props, label
    assert np.array_equal(out[0], ref[0]), label
    for key in ("SequenceIndex", "_SceneChangePrev", "_SceneChangeNext"):
        assert props.get(key) == ref.props.get(key), (label, key)
    for key in model_props:
        # Resident work does not read the adaptive model back to the host.
        if resident or key not in ref.props:
            assert key not in props, (label, key)
        else:
            delta = abs(props[key] - ref.props[key])
            assert delta <= .002, (label, key, delta)
            worst["model"] = max(worst["model"], delta)
    # The spatial and temporal passes can round in opposite directions on P16.
    integer = ref.format.sample_type == vs.SampleType.INTEGER
    temporal = props.get("_LGCR_temporal_vulkan", 0)
    limit = 2 if temporal and ref.format.bits_per_sample == 16 else 1
    tol = 0 if exact else (limit if integer else 2e-5)
    metric = "integer" if integer else "float"
    for p in (1, 2):
        error = float(np.abs(np.asarray(ref[p], dtype=float) - np.asarray(out[p])).max())
        assert error <= tol, (label, p, error)
        worst[metric] = max(worst[metric], error)


def check_spatial(clip, **opts):
    cpu = core.lgcr.Recon(clip, **opts)
    gpu = render(clip, **opts)
    pending = [gpu.get_frame_async(n) for n in range(len(clip))]
    for n in reversed(range(len(clip))):
        out = pending[n].result(timeout=90)
        assert not out.props.get("_LGCR_temporal_vulkan", 0)
        compare(cpu.get_frame(n), out, (clip.format, n, opts))
    return gpu


def check_models():
    y, u, v = mixed(10001)
    clips = [make_420_clip(y, downsample_plane(u, k, loc), downsample_plane(v, k, loc), loc)
             for loc in SITING for k in ("area", "lanczos", "bilinear")]
    # Interleave model changes and siting changes in one parallel graph.
    sequence = core.std.Splice(clips)
    check_spatial(sequence)
    check_spatial(sequence, algo=8, sparse=False, bpkernel="mix", ar=-1)
    for frame, soft in [(True, False), (False, True), (False, False)]:
        check_spatial(sequence, bpframe=frame, bpsoft=soft, bplocal=soft, bpbleed=frame)
    for mode in ("area", "triangle", "lanczos"):
        check_spatial(sequence, bpkernel=mode, abp=False)
    neutral = make_420_clip(y, np.zeros_like(u[::2, ::2]), np.zeros_like(v[::2, ::2]), "left")
    check_spatial(neutral, sigma=1e-30, sparse=False)

    for mode in ("auto", "fit", "hard"):
        opts = dict(algo=8, bpkernel=mode)
        for temporal in (False, True):
            if resident:
                try:
                    render(sequence, temporal, **opts)
                except vs.Error as exc:
                    assert "adaptive or fixed BP" in str(exc), exc
                else:
                    raise AssertionError(f"Resident shader accepted CPU-only estimator {mode}")
            else:
                op = core.lgcr.TRecon if temporal else core.lgcr.Recon
                compare(op(sequence, **opts).get_frame(2),
                        render(sequence, temporal, **opts).get_frame(2), (mode, temporal))


def check_sparse_tiles():
    # Move short strokes across 8-, 32- and 64-pixel tile boundaries.
    # A flat frame between strokes also exercises scratch reuse.
    y, x = np.indices((198, 326))
    clips = []
    for i, loc in enumerate(SITING):
        luma = .28 + .001 * np.sin(.07*x + .04*y)
        if i != 2:
            luma[(x == 62+i) & (abs(y-96) <= 11)] += .45
            luma[(y == 126+i) & (abs(x-193) <= 18)] += .32
            luma[((x < 4) & (y < 4)) | ((x >= 323) & (y >= 194))] += .36
        u = .44 * (luma - .28) + .004 * np.cos(.23*y)
        v = -.33 * (luma - .28) + .005 * np.sin(.28*x)
        clips.append(make_420_clip(luma, downsample_plane(u, "area", loc),
                                   downsample_plane(v, "area", loc), loc))
    sequence = core.std.Splice(clips)
    for stretch in (0, 1, 4, 5):
        check_spatial(sequence, stretch=stretch, bp=0, ms=0 if stretch == 0 else 1)
    check_spatial(sequence.resize.Bilinear(format=PRESETS.YUV420P16, dither_type="none"),
                  algo=8, strength=.42, qgate=.25, ar=-1)


def check_integer_fits():
    # Planar ramps put Area and Triangle near a tie. Add sharp correlated
    # patches and flat rows to exercise both the FP64 replay and the screen.
    y, x = np.indices((94, 246))
    luma = .12 + .0017*x + .002*y + .19*((x+2*y) % 53 < 4)
    luma[36:54] = .51
    clips = []
    for loc in SITING:
        c = downsample_plane(luma - .5, "area", loc)
        clips.append(make_420_clip(luma, .48*c, -.31*c, loc))
    clip = core.std.Splice(clips).resize.Bilinear(format=PRESETS.YUV420P16, dither_type="none")
    for reg in (.005, .0005):
        check_spatial(clip, algo=8, sparse=False, reg=reg)


def check_validation(clip):
    stale = clip.std.SetFrameProps(_LGCR_total_us=73., _LGCR_vk_motion_us=42.)
    current = render(stale).get_frame(0)
    assert "_LGCR_vk_motion_us" not in current.props
    assert current.props["SequenceIndex"] == 0
    for opts in [dict(algo=6), dict(kernel="bilinear"), dict(strength=0),
                 dict(width=clip.width*2), dict(soft=False), dict(texture=False)]:
        try:
            render(clip, **opts)
        except vs.Error as exc:
            assert "Vulkan" in str(exc) or "backend='vulkan'" in str(exc), (opts, exc)
        else:
            raise AssertionError(f"Unsupported Vulkan options accepted: {opts}")


def check_optional_passes():
    # Both the painted background and the displaced highlight are necessary
    # to exercise a nonempty fringe mask. An unmodified Algo 7 would fail.
    x = np.indices((34, 66))[1] - 31
    y = .25 + .65 * np.exp(-.5 * (x / 1.7)**2)
    y[:10] = y[24:] = .25
    t = x[::2, ::2]
    base = .052 * np.tanh(t / 2.) - .11 * np.exp(-.5 * (t / 1.7)**2) + .08

    def bright(s):
        return .65 * np.exp(-.5 * ((x + s) / 1.7)**2) * (y > .25)

    q = downsample_plane(.33 * (bright(.35) - bright(-.35)), "area", "left")
    tip = make_420_clip(y, q + base, q - base, "left")
    for clip in (tip, tip.resize.Bilinear(format=PRESETS.YUV420P16, dither_type="none")):
        plain = render(clip).get_frame(0)
        protected = check_spatial(clip, algo=8).get_frame(0)
        assert not np.array_equal(plain[1], protected[1])
        check_spatial(clip, algo=8, bp=0)
        check_spatial(clip, fringebp=True)
    rng = np.random.default_rng(190)
    noisy = make_420_clip(np.full((130, 66), .4), rng.normal(.08, .005, (65, 33)),
                          rng.normal(-.06, .005, (65, 33)), "left")
    for sparse in (True, False):
        denoised = check_spatial(noisy, bm=True, sparse=sparse, algo=8)
        plain = render(noisy, sparse=sparse, algo=8)
        assert not np.array_equal(denoised.get_frame(0)[1], plain.get_frame(0)[1])


def check_temporal(bits, w, h, algo, trad, search, pan):
    count = 2 * max(1, trad) + 1
    clip = source(bits, w, h, count, pan, correlated=trad == 2)
    spatial = dict(algo=algo, bp=int(trad != 1), bpkernel="area" if trad == 8 else "adaptive")
    opts = dict(spatial, trad=trad, tsearch=search)
    cpu = core.lgcr.TRecon(clip, **opts)
    gpu = render(clip, True, **opts)
    host = core.lgcr.TRecon(clip, backend="vulkan", **opts) if resident else None
    center = count // 2
    order = [center, 0, count - 1, center]
    if trad == 8:
        order += [13, 2, 6, 15, 3, 11, 9, 4]
    pending = [(n, gpu.get_frame_async(n)) for n in order]
    center_frame = None
    for n, request in reversed(pending):
        label = bits, w, h, opts, n
        out = request.result(timeout=90)
        assert out.props.get("_LGCR_temporal_vulkan", 0) == int(bool(trad)), label
        compare(cpu.get_frame(n), out, label)
        if host is not None:
            compare(host.get_frame(n), out, label, exact=True)
        if n == center:
            if center_frame is not None:
                compare(center_frame, out, label, exact=True)
            center_frame = out
    base = render(clip, **spatial).get_frame(center)
    changed = any(not np.array_equal(center_frame[p], base[p]) for p in (1, 2))
    assert changed == bool(trad), (bits, w, h, opts)


# Host and resident filters have separate device caches. Keep each in use
# across the small test graphs to avoid measuring repeated compilation.
burst = source(16, 194, 98, 12, (1, 0), correlated=True)
check_validation(burst)
anchor = check_spatial(burst)
if resident:
    host_anchor = core.lgcr.Recon(burst, backend="vulkan")
    producer = core.lgcr.Recon(burst.std.GPUUpload(), backend="vulkan")
    assert producer.gpu_resident
    # Hold the native frames past slot reuse, then consume them in reverse.
    held = [producer.get_frame_async(n) for n in range(len(burst))]
    frames = [f.result(timeout=90) for f in held]
    download = producer.std.GPUDownload()
    for n in reversed(range(len(frames))):
        compare(host_anchor.get_frame(n), download.get_frame(n), ("held", n), exact=True)
    del held, frames, download, producer
for bits in range(8, 17):
    check_spatial(source(bits, 62, 34, 3, (1, 0)))
for w, h in [(2, 2), (2, 18), (34, 2), (8, 8), (10, 10)]:
    check_spatial(source(16, w, h, 2, (0, 0)), algo=8, bm=True, bpkernel="mix")
check_models()
check_sparse_tiles()
check_integer_fits()
check_optional_passes()
for case in [(8, 62, 34, 7, 0, 0, (0, 0)), (32, 2, 2, 7, 1, 0, (0, 0)),
             (10, 18, 10, 8, 1, 0, (0, 0)), (16, 66, 50, 7, 2, 6, (1, 0)),
             (16, 192, 96, 7, 1, 6, (1, 0)), (32, 96, 74, 8, 2, 6, (-3, 2)),
             (16, 192, 90, 8, 1, 6, (6, -6)), (16, 158, 90, 7, 1, 13, (-7, 12)),
             (8, 80, 46, 7, 1, 6, (0, -1)), (16, 150, 34, 8, 5, 64, (64, 0)),
             (32, 98, 82, 7, 8, 8, (1, 0))]:
    check_temporal(*case)
check_edges(render, compare, "_LGCR_temporal_vulkan")
print(f"Vulkan reconstruction passed, resident={resident}, maximum errors={worst}")
