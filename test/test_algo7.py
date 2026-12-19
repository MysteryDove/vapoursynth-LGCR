"""Six sampling phases, normalized adjoint, and Algo7 safety invariants."""
import os

import numpy as np
import vapoursynth as vs

from evaluation.common import SITING, degrade_scene, downsample_matrix, downsample_plane, make_scene
from evaluation.fringe_temporal import stabilize
from evaluation.run import CORE, ROOT, frame_uv, make_420_clip

os.environ["LGCR_PROFILE"] = "1"
CORE.std.LoadPlugin(os.environ.get("LGCR_PLUGIN", str(ROOT / "liblgcr.so")))


def recon(src, algo=7, **kw):
    # The reference adjoint and v1/v2 tests use Lanczos4 with Area BP.
    options = dict(kernel="lanczos", taps=4, algo=algo, bp=0., bpkernel="area")
    return np.stack(frame_uv(CORE.lgcr.Recon(src, **(options | kw))))


def bp_reference(base, uv, sx, sy, bp, adaptive, margin, activity=0, weights=(1,0,0),
                 local=False, bleed=False):
    """Dense NumPy oracle including the gain and anti-ringing envelope."""
    _, h, w = base.shape
    ops = [(weight, downsample_matrix(w, k, sx), downsample_matrix(h, k, sy))
           for k, weight in zip(('area', 'lanczos', 'triangle'), weights) if weight]
    r = uv - sum(weight * (dy @ base @ dx.T) for weight, dx, dy in ops)
    padded = np.pad(uv.astype(float), ((0, 0), (1, 1), (1, 1)), mode='edge')
    if adaptive:
        diff_x = padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]
        diff_y = padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]
        edge = (diff_x**2 + diff_y**2).sum(0)
        error = (r**2).sum(0)
        gain = edge / (edge + 32*error + .008**2) * .04**2 / (.04**2 + error + 16*activity)
        if local or bleed:
            bend = (4*padded[:,1:-1,1:-1] - padded[:,1:-1,:-2] - padded[:,1:-1,2:]
                    - padded[:,:-2,1:-1] - padded[:,2:,1:-1])
            energy = (bend*bend).sum(0)
            if local:
                signal = edge + .008**2
                gain = edge / (signal + 8*error) * .07**2 / (.07**2 + error + 12*activity)
                gain *= np.minimum(1,3*signal/(signal+.5*energy))
            if bleed:
                opposite = np.minimum((r*bend).sum(0),0) * max(0,1-2*weights[1])
                hue = r[0]*bend[1]-r[1]*bend[0]
                gain *= 1-np.minimum(1,(.35*opposite**2+.18*hue**2)/(error*energy+1e-10))
        r *= gain
    out = base + bp * sum(weight * (dy.T @ r @ dx) / np.outer(dy.sum(0), dx.sum(0))
                          for weight, dx, dy in ops)
    if margin < 0:
        return out

    def interpolate(n, shift):
        x = (np.arange(n) - .5 - shift) * .5
        x = x.clip(0, n//2-1)
        return np.maximum(0, 1 - abs(x[:, None] - np.arange(n//2)))

    windows = np.lib.stride_tricks.sliding_window_view(padded, (3,3), axis=(1,2))
    ix, iy = interpolate(w, sx), interpolate(h, sy)
    lo = iy @ windows.min((-2,-1)) @ ix.T
    hi = iy @ windows.max((-2,-1)) @ ix.T
    return np.clip(out, np.minimum(lo-margin, base), np.maximum(hi+margin, base))


def test_adjoint():
    rng = np.random.default_rng(14)
    for loc, (sx, sy, _) in SITING.items():
        # At widths 110/112/114 the 12-tap forward pass has 7/8/9
        # interior samples. Check both transpose phases across the SIMD tail.
        for h, w in [(2, 2), (2, 16), (20, 2), (4, 4), (18, 34), (32, 48),
                     (14, 110), (16, 112), (18, 114), (34, 230)]:
            y = rng.random((h, w), dtype='f')
            uv = rng.uniform(-.35, .35, (2, h//2, w//2)).astype('f')
            clip = make_420_clip(y, *uv, loc)
            before = recon(clip, ar=-1, strength=0)
            dx = downsample_matrix(w, 'area', sx)
            dy = downsample_matrix(h, 'area', sy)
            for matrix, n, shift in [(dx, w, sx), (dy, h, sy)]:
                assert np.allclose(matrix.sum(1), 1)
                centers = 2*np.arange(n//2) + .5 + shift
                assert np.allclose((matrix @ np.arange(n))[1:-1], centers[1:-1])
            r = uv - dy @ before @ dx.T
            update = (dy.T @ r @ dx) / np.outer(dy.sum(0), dx.sum(0))
            for bp in (.25, 1.):
                after = recon(clip, ar=-1, strength=0, bp=bp, abp=0)
                np.testing.assert_allclose(after, before + bp*update, atol=2e-7)
                assert np.linalg.norm(uv - dy @ after @ dx.T) <= np.linalg.norm(r) + 1e-6
            for margin in (-1, 0, .005):
                base = recon(clip, ar=margin, strength=0)
                for adaptive in (0, 1):
                    frame = recon(clip, ar=margin, strength=0, bp=.75, abp=adaptive)
                    expected = bp_reference(base, uv, sx, sy, .75, adaptive, margin)
                    np.testing.assert_allclose(frame, expected, atol=3e-7)
            for mode, weights in [('lanczos', (0,1,0)), ('triangle', (0,0,1)),
                                  ('mix', (.5,.5,0))]:
                for adaptive, margin in [(0, -1), (1, 0)]:
                    base = recon(clip, ar=margin, strength=0)
                    after = recon(clip, ar=margin, strength=0, bp=.5, abp=adaptive, bpkernel=mode)
                    expected = bp_reference(base, uv, sx, sy, .5, adaptive, margin, weights=weights)
                    np.testing.assert_allclose(after, expected, atol=5e-7)
            assert np.isfinite(recon(clip, bp=.5, bpkernel='auto')).all()


def test_refinement():
    for loc in SITING:
        for seed in range(5000, 5008):
            scene = make_scene(seed, 'unit')
            clip = make_420_clip(*degrade_scene(scene, 'area', loc), loc)
            base = recon(clip, algo=6, area=1, sparse=0)
            out = recon(clip, sparse=0)
            np.testing.assert_array_equal(out, recon(clip, sparse=0, area=1, soft=1, texture=1))
            assert np.isfinite(out).all()
            assert np.max(np.hypot(*(out - base))) <= .080001
            if scene.condition == 'coedge':
                _, low_u, low_v = degrade_scene(scene, 'area', loc)
                activity = np.sum((out - base)**2, axis=0).reshape(48,2,48,2).max((1,3))
                expected = bp_reference(out, np.stack([low_u, low_v]), *SITING[loc][:2],
                                        .5, True, 0, activity)
                np.testing.assert_allclose(recon(clip, sparse=0, bp=.5), expected, atol=4e-7)
                assert np.mean(abs(out - [scene.u, scene.v])) < np.mean(abs(base - [scene.u, scene.v]))
            if scene.condition in ('luma_only', 'isoluminant', 'soft_chroma'):
                np.testing.assert_allclose(out, base, atol=2e-6)
            zero = recon(clip, strength=0)
            np.testing.assert_array_equal(zero, recon(clip, algo=2, strength=0))
            np.testing.assert_allclose(zero, recon(clip, strength=1e-6), atol=2e-6)

    # A fixed integer path also covers borrowed-vs-owned output and BM ordering.
    scene = make_scene(5000, 'unit')
    clip = make_420_clip(*degrade_scene(scene, 'area', 'left'), 'left')
    for bits in (8, 10, 16):
        fmt = CORE.query_video_format(vs.YUV, vs.INTEGER, bits, 1, 1)
        src = clip.resize.Point(format=fmt)
        frame = CORE.lgcr.Recon(src, algo=7, bm=1, bp=.25, bpkernel='auto').get_frame(0)
        np.testing.assert_array_equal(frame[0], src.get_frame(0)[0])
        assert frame.format.subsampling_w == frame.format.subsampling_h == 0
        assert frame.format.bits_per_sample == bits


def test_estimate():
    for loc in SITING:
        for kernel in ('area', 'lanczos'):
            scene = make_scene(5016, 'unit')
            y, u, v = degrade_scene(scene, kernel, loc)
            clip = make_420_clip(y, u, v, loc)
            frame = CORE.lgcr.Recon(clip, algo=7, taps=4, bp=.5, bpkernel='auto').get_frame(0)
            l = frame.props['_LGCR_bp_lanczos']
            t = frame.props['_LGCR_bp_triangle']
            confidence = frame.props['_LGCR_bp_confidence']
            assert min(l,t,1-l-t) >= -1e-7 and 0 < confidence <= 1
            assert (l > .5) == (kernel == 'lanczos'), (loc,kernel,l,t)
            base = recon(clip)
            change = base - recon(clip, algo=6, area=1)
            activity = (change**2).sum(0).reshape(48,2,48,2).max((1,3))
            expected = bp_reference(base, np.stack([u,v]), *SITING[loc][:2],
                                    .5*confidence, True, 0, activity, (1-l-t,l,t))
            np.testing.assert_allclose(np.stack([frame[1],frame[2]]), expected, atol=5e-7)
    # On this soft edge a luma patch fit alone misses the negative lobes.
    for kernel in ('area', 'lanczos'):
        scene = make_scene(9011, 'unit')
        src = make_420_clip(*degrade_scene(scene, kernel, 'left'), 'left')
        weights = {}
        for mode in ('auto', 'fit'):
            f = CORE.lgcr.Recon(src, algo=7, taps=4, bp=.5, bpkernel=mode).get_frame(0)
            weights[mode] = f.props['_LGCR_bp_lanczos']
        if kernel == 'lanczos':
            assert weights['auto'] > weights['fit'] + .5
        else:
            assert weights['auto'] == weights['fit']
    # No useful luma support. Blind projection must abstain.
    flat_y = make_420_clip(np.full_like(y, .5), u, v, loc)
    np.testing.assert_array_equal(recon(flat_y), recon(flat_y, bp=1, bpkernel='auto'))
    for args in [dict(algo=7, bpkernel='invalid'), dict(algo=6, bpkernel='auto')]:
        try:
            recon(flat_y, **args)
        except vs.Error:
            continue
        raise AssertionError(args)


def test_adaptive():
    from evaluation.algo7_study import mixed
    from evaluation.common import downsample_plane
    y,u,v = mixed(10003)
    for loc,(sx,sy,_) in SITING.items():
        uv = np.stack([downsample_plane(p,'lanczos',loc) for p in (u,v)])
        src = make_420_clip(y,*uv,loc)
        base = recon(src,strength=0)
        for local,bleed in [(0,0),(1,0),(0,1),(1,1)]:
            frame = CORE.lgcr.Recon(src,algo=7,taps=4,strength=0,bp=1,bpkernel='adaptive',
                                    bplocal=local,bpbleed=bleed).get_frame(0)
            g,l,t = [frame.props['_LGCR_bp_'+k] for k in ('confidence','lanczos','triangle')]
            assert 0 < g <= 1 and min(l,t,1-l-t) >= -1e-7
            expected = bp_reference(base,uv,sx,sy,g,True,0,weights=(1-l-t,l,t),
                                    local=local,bleed=bleed)
            np.testing.assert_allclose(np.stack([frame[1],frame[2]]),expected,atol=6e-7)
        # All new branches disabled must reproduce v3.
        np.testing.assert_array_equal(recon(src,bp=1,bpkernel='auto'),
            recon(src,bp=1,bpkernel='adaptive',bpframe=0,bpsoft=0,bplocal=0,bpbleed=0))
    # Repeated chroma blocks with no AC on the native grid.
    blocked = uv[:,::4,::4].repeat(4,axis=1).repeat(4,axis=2)
    src = make_420_clip(y,*blocked,'left')
    frame = CORE.lgcr.Recon(src,algo=7,taps=4,bp=1,bpkernel='adaptive').get_frame(0)
    assert frame.props['_LGCR_bp_confidence'] == 0
    np.testing.assert_array_equal(recon(src),np.stack([frame[1],frame[2]]))
    # A vetoed BP pass still needs to write both P16 chroma planes.
    src16 = src.resize.Point(format=vs.YUV420P16, dither_type="none")
    samples = 2 * src16.width * src16.height
    # The BP guard has no work after a veto. Algo 8 still suppresses fringes.
    for opts in ({}, {'fringebp': 1}, {'algo': 8}):
        skipped = CORE.lgcr.Recon(src16, **opts).get_frame(0)
        assert skipped.props['_LGCR_bp_confidence'] == 0
        assert skipped.props['_LGCR_bp_packed_output'] == 0
        assert skipped.props['_LGCR_output_conversion_pixels'] == samples
        disabled = CORE.lgcr.Recon(src16, bp=0, **opts).get_frame(0)
        for p in (1, 2):
            np.testing.assert_array_equal(skipped[p], disabled[p])
    # Force an active pass on the same input. Only the timer moves into BP.
    for algo in (7, 8):
        packed = CORE.lgcr.Recon(src16, algo=algo, bpkernel='area', bp=1).get_frame(0)
        assert packed.props['_LGCR_bp_packed_output'] == 1
        assert packed.props['_LGCR_output_conversion_pixels'] == samples
        assert packed.props['_LGCR_output_conversion_us'] == 0
        assert (packed.props['_LGCR_cpu_fringe_detect_us'] > 0) == (algo == 8)


def test_fringe():
    # A narrow neutral ridge with opposite magenta and green shoulders.
    x = np.indices((34, 66))[1] - 31
    y = .25 + .65 * np.exp(-.5 * (x / 1.7)**2)
    t = x[::2, ::2]
    q = .05 * (np.exp(-.5 * ((t + 2) / 1.1)**2) - np.exp(-.5 * ((t - 2) / 1.1)**2))
    # Vary the background along U-V so this tests the tangent detector.
    base = .052 * np.tanh(t / 2.) - .11 * np.exp(-.5 * (t / 1.7)**2) + .08
    src = make_420_clip(y, q + base, q - base, "left")

    def run(clip=src, **kwargs):
        frame = CORE.lgcr.Recon(clip, **kwargs).get_frame(0)
        np.testing.assert_array_equal(frame[0], clip.get_frame(0)[0])
        return np.stack([np.asarray(frame[p]) for p in (1, 2)])

    # A continuous two-tone stroke is intentional, even with BP enabled.
    np.testing.assert_array_equal(run(), run(fringe=True))
    np.testing.assert_array_equal(run(), run(fringebp=True))

    # A short highlight alone is not enough evidence of a color shift.
    short = y.copy()
    short[:10] = short[24:] = .25
    neutral = make_420_clip(short, q, q, "left")
    np.testing.assert_array_equal(run(neutral), run(neutral, fringe=True))
    split = .052 * np.tanh(t / 2.)
    painted = make_420_clip(short, q + split, q - split, "left")
    np.testing.assert_array_equal(run(painted), run(painted, algo=8))
    # The color pair extends past both ends of the luma feature. A local
    # cross section passes the old detector even with the U-V ridge.
    extended = make_420_clip(short, q + base, q - base, "left")
    np.testing.assert_array_equal(run(extended), run(extended, algo=8))

    # A true displacement follows the full highlight, including its ends.
    def ridge(shift):
        return .65 * np.exp(-.5 * ((x + shift) / 1.7)**2) * (short > .25)

    # Hold Y, the background, and the endpoints fixed. Only the shoulder
    # shape distinguishes paint from the spatial derivative of the ridge.
    pair = .045 * (np.exp(-.5 * ((x + 2) / 1.05)**2) - np.exp(-.5 * ((x - 2) / 1.05)**2))
    offset = .052 * np.tanh(x / 2.) - .11 * np.exp(-.5 * (x / 1.7)**2) + .08
    displacement = .33 * (ridge(.35) - ridge(-.35))
    for loc in SITING:
        for kernel in ("area", "lanczos"):
            bg = downsample_plane(offset, kernel, loc)
            for tint, correct in ((pair * (short > .25), False), (displacement, True)):
                color = downsample_plane(tint, kernel, loc)
                clip = make_420_clip(short, color + bg, color - bg, loc)
                old, new = run(clip), run(clip, algo=8)
                if correct:
                    assert np.abs(new.sum(0)).mean() < np.abs(old.sum(0)).mean()
                else:
                    np.testing.assert_array_equal(old, new)

    shifted = downsample_plane(displacement, "area", "left")
    tip = make_420_clip(short, shifted + base, shifted - base, "left")
    def render(**kwargs):
        return run(tip, **kwargs)

    v7 = render()
    v8 = render(algo=8)
    # Reference cross-sections from 12040c3. Pin both the adaptive BP result
    # and the tint correction independently of the CPU/GPU agreement tests.
    np.testing.assert_allclose(v7[:, 16, 29:34], [
        [.02523212, -.00330382, -.02279391, -.02279391, .01851603],
        [.06131710, .07085409, .03016175, -.04189835, -.10579462],
    ], atol=2e-5, rtol=0)
    np.testing.assert_allclose(v8[:, 16, 29:34], [
        [-.00198650, -.03463470, -.02503769, .00900870, .04602893],
        [.03409848, .03952320, .02791797, -.01009574, -.07828172],
    ], atol=2e-5, rtol=0)
    np.testing.assert_array_equal(render(algo=7), v7)
    np.testing.assert_array_equal(render(fringe=True), v8)
    np.testing.assert_array_equal(render(algo=8, fringe=False), v7)
    np.testing.assert_array_equal(render(algo=8, fringe=False, fringebp=True), render(fringebp=True))
    np.testing.assert_array_equal(render(fringe=False, fringebp=False), v7)
    np.testing.assert_array_equal(render(fringe=True, fringebp=True), v8)
    np.testing.assert_array_equal(render(bp=0, fringebp=True), render(bp=0))
    assert np.max(np.abs(v8 - v7)) > .02
    np.testing.assert_allclose(v8[0] - v8[1], v7[0] - v7[1], atol=2e-7)
    guarded = render(fringebp=True)
    assert np.max(np.abs(guarded - v7)) > .0001
    assert np.all(np.abs(guarded.sum(0)) <= np.abs(v7.sum(0)) + 1e-7)

    # Keep BP active on this small crop. Compare both direct P16 writes and
    # deferred fringe edits against the float pipeline on the same input codes.
    tip16 = tip.resize.Point(format=vs.YUV420P16, dither_type="none")
    y16, u16, v16 = [np.asarray(p, dtype=np.float64) / 65535. for p in tip16.get_frame(0)]
    tipf = make_420_clip(y16, u16 - .5, v16 - .5, "left")
    for options in ({}, {"algo": 8}, {"fringebp": True}, {"bm": True}):
        got = run(tip16, bpframe=False, **options)
        ref = run(tipf, bpframe=False, **options)
        expected = np.clip(ref * 65535. + 32767.5 + .5, 0, 65535).astype(np.uint16)
        np.testing.assert_allclose(got, expected, atol=1, rtol=0)

    for level in (np.abs(q), np.zeros_like(q)):
        painted = make_420_clip(y, level + .003, level - .003, "left")
        np.testing.assert_array_equal(run(painted), run(painted, fringe=True))
    for bad in (dict(algo=6), dict(width=80), dict(strength=0)):
        try:
            CORE.lgcr.Recon(src, fringe=True, **bad)
        except vs.Error:
            continue
        raise AssertionError(bad)


def test_temporal_reference():
    # One moving detail on a textured patch. Outside the active pixel the
    # two spatial results match exactly, even when the neighbors differ.
    blank = CORE.std.BlankClip(width=48, height=40, length=3, format=vs.YUV444P16)
    luma = np.random.default_rng(23).integers(3000, 62000, (40, 48), dtype=np.uint16)

    def sample(protected, neighbors=6):
        def fill(n, f):
            out = f.copy()
            np.asarray(out[0])[:] = np.roll(luma, n - 1, axis=1)
            q = (4 if n == 1 else neighbors) if protected else 12
            for p, base in ((1, 33000), (2, 32536)):
                np.asarray(out[p])[:] = base
                np.asarray(out[p])[19, 20 + n - 1] = base + q * 257
            return out

        return blank.std.ModifyFrame(blank, fill)

    plain, protected = sample(False), sample(True)
    temporal = stabilize(plain, protected)
    for n in (2, 1, 0):
        a, b = protected.get_frame(n), temporal.get_frame(n)
        np.testing.assert_array_equal(a[0], b[0])
        expected = np.zeros_like(np.asarray(a[0]), dtype=int)
        if n == 1:
            expected[19, 20] = 257
        for p in (1, 2):
            np.testing.assert_array_equal(np.asarray(b[p], dtype=int) - np.asarray(a[p]), expected)
    cut = stabilize(plain, protected.std.SetFrameProps(_SceneChangePrev=1))
    np.testing.assert_array_equal(cut.get_frame(1)[1], protected.get_frame(1)[1])

    # An isolated detection with no matching edit in either adjacent
    # neighborhood should return to the current frame's original tint.
    pulse = sample(True, neighbors=12)
    stable = stabilize(plain, pulse).get_frame(1)
    for p in (0, 1, 2):
        np.testing.assert_array_equal(stable[p], plain.get_frame(1)[p])
    mixed = pulse[:2] + protected[-1:]
    untouched = stabilize(plain, mixed).get_frame(1)
    for p in (1, 2):
        np.testing.assert_array_equal(untouched[p], pulse.get_frame(1)[p])


test_fringe()
test_temporal_reference()

test_adaptive()
test_estimate()
test_adjoint()
test_refinement()
print("Algo7, area weights and normalized back-projection: OK")
