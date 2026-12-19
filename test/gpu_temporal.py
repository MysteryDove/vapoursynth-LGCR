"""Common motion, decision-boundary and scene-cut fixtures for GPU TRecon."""
import numpy as np
import vapoursynth as vs

core = vs.core


def source(bits, w, h, count, pan, cut=None, hue_cut=False, correlated=False, periodic=False):
    sample_type = vs.SampleType.FLOAT if bits == 32 else vs.SampleType.INTEGER
    fmt = core.query_video_format(vs.ColorFamily.YUV, sample_type, bits, 1, 1)
    blank = core.std.BlankClip(format=fmt, width=w, height=h, length=count)

    def fill(n, f):
        out = f.copy()
        out.props["SequenceIndex"] = n
        # Stale diagnostics from a previous filter must not turn a spatial
        # bypass or a cut into a reported temporal pass.
        out.props["_LGCR_temporal_cuda"] = 1
        out.props["_LGCR_temporal_vulkan"] = 1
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


def check_ties(render, compare):
    # A periodic stripe matches at both -1 and +1. The earliest equal-length
    # displacement wins. One-sided fusion exposes the selected chroma sample.
    clip = source(32, 82, 50, 2, (1, 0), periodic=True)
    opts = dict(algo=7, trad=1, tsearch=1)
    ref = core.lgcr.TRecon(clip, **opts)
    gpu = render(clip, True, **opts)
    for n in (0, 1):
        compare(ref.get_frame(n), gpu.get_frame(n), ("tie", n))


def check_confidence_boundary(render, compare):
    # For 64 identical chroma residuals a tree reduction and row-order
    # accumulation fall on opposite sides of the 0.05 confidence cutoff.
    fmt = core.query_video_format(vs.ColorFamily.YUV, vs.SampleType.FLOAT, 32, 1, 1)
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


def check_cuts(render, compare, prop):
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
        assert not out.props.get(prop, 0)


def check_edges(render, compare, temporal_prop):
    check_ties(render, compare)
    check_confidence_boundary(render, compare)
    check_cuts(render, compare, temporal_prop)
