"""Measure same-backend changes after finding a non-identical frame hash.

Run once with LGCR_PLUGIN pointing at the reference library and --save FILE.
Use --compare FILE with the candidate library, same --suite and LGCR_HASH_BACKEND.
The archive contains only UV samples, their case labels and the three BP fields.
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def ordered_floats(x):
    # Signed distance from zero, coalescing +0 and -0.
    bits = x.view(np.int32).astype(np.int64)
    return np.where(bits < 0, -0x80000000 - bits, bits)


def varied_inputs(consume):
    """Exercise the affine regularizer, noise floor, siting and BP controls together."""
    import vapoursynth as vs

    core = vs.core
    core.num_threads = 1
    core.std.LoadPlugin(os.environ['LGCR_PLUGIN'])
    backend = os.environ.get("LGCR_HASH_BACKEND", "cpu")
    for w, h in ((224, 128), (514, 258)):
        fmt = core.query_video_format(vs.YUV, vs.FLOAT, 32, 1, 1)
        blank = core.std.BlankClip(width=w, height=h, format=fmt, length=12)
        yy, xx = np.indices((h // 2, w // 2))

        def fill(n, f):
            rng = np.random.default_rng(w * 100 + n)
            out = f.copy()
            family = n // 3
            if family == 0:
                base = rng.uniform(-.5, .5, xx.shape)
            elif family == 1:
                base = ((xx + yy // (1 + n % 3)) % 29 > 16).astype(float) - .5
            elif family == 2:
                base = np.sin(.07 * xx) * np.cos(.15 * yy) / 2
            else:
                base = rng.uniform(-1., 1., xx.shape) * (2. ** (-23 + n % 3))
            noise = (0., 3e-5, .05)[n % 3]
            y = .5 + np.repeat(np.repeat(base, 2, axis=0), 2, axis=1)
            np.asarray(out[0])[:] = y + noise * rng.standard_normal(y.shape)
            for plane, weight in ((1, .43), (2, -.39)):
                a = base * weight + noise * rng.standard_normal(base.shape)
                np.asarray(out[plane])[:] = a
            out.props['_ChromaLocation'] = n % 6
            return out

        src = blank.std.ModifyFrame(blank, fill)
        # Include tiny and large denominators outside the fast reciprocal interval.
        for reg in (1e-18, 1e-5, .005, .2, 1e16):
            for sparse in (0, 1):
                for model in ('adaptive', 'mix', 'area'):
                    opts = dict(backend=backend, algo=7, kernel='spline36', bp=1., bpkernel=model,
                                sparse=sparse, reg=reg, strength=.8, sigma=.01 if sparse else 1e-8,
                                ms=.6, ar=.01 if model == 'mix' else 0.)
                    node = core.lgcr.Recon(src, **opts)
                    for n in range(len(src)):
                        frame = node.get_frame(n)
                        assert frame.props.get('_LGCR_cuda_pipeline', 0) == int(backend == "cuda")
                        assert np.array_equal(src.get_frame(n)[0], frame[0])
                        consume(frame, w, h, reg, sparse, model, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['sparse', 'precision', 'varied', 'image'], required=True)
    parser.add_argument('--check', action='store_true',
                        help='require exact properties and integer output, and at most 4 ULP for float')
    parser.add_argument('--image', type=Path)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument('--save', type=Path)
    files.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.suite == 'image' and not args.image:
        parser.error('--image is required by the image suite')
    fields = ('_LGCR_bp_lanczos', '_LGCR_bp_triangle', '_LGCR_bp_confidence')
    totals = defaultdict(lambda: dict(frames=0, samples=0, changed_frames=0, changed=0, max_abs=0.,
                                     max_ulp=0, over_4_ulp=0, max_16bit_codes=0., property_changes=0))

    def consume(frame, *label):
        meta = json.dumps([label, [frame.props.get(key, None) for key in fields]]).encode() + b'\n'
        uv = np.stack([np.asarray(frame[p]) for p in (1, 2)])
        if args.save:
            archive.write(meta)
            np.save(archive, uv, allow_pickle=False)
            return
        case, properties = json.loads(archive.readline())
        assert case == list(label), (case, label)
        ref = np.load(archive, allow_pickle=False)
        assert uv.dtype == ref.dtype and uv.shape == ref.shape
        bits = frame.format.bits_per_sample
        info = totals[bits]
        info['property_changes'] += int(properties != json.loads(meta)[1])
        info['frames'] += 1
        info['samples'] += uv.size
        if np.array_equal(uv, ref):
            return
        mask = uv != ref
        x, y = uv[mask], ref[mask]
        assert np.isfinite(x).all() and np.isfinite(y).all(), label
        info['changed'] += int(x.size)
        info['changed_frames'] += 1
        delta = np.abs(x.astype(np.float64) - y)
        error = float(delta.max())
        normalized = error
        if x.dtype == np.float32:
            ulps = np.abs(ordered_floats(x) - ordered_floats(y))
            info['max_ulp'] = max(info['max_ulp'], int(ulps.max()))
            info['over_4_ulp'] += int(np.count_nonzero(ulps > 4))
        else:
            normalized /= (1 << bits) - 1
        if error > info['max_abs']:
            info['worst_frame'] = label
            info['max_abs'] = error
            info['max_16bit_codes'] = normalized * 65535

    with (args.save or args.compare).open('xb' if args.save else 'rb') as archive:
        if args.suite == 'sparse':
            from hash_v4_sparse import run
            run(consume)
        elif args.suite == 'precision':
            from hash_v4_precision import run
            run(consume)
        elif args.suite == 'varied':
            varied_inputs(consume)
        else:
            import benchmark
            core = benchmark.vs.core
            core.num_threads = 1
            core.std.LoadPlugin(os.environ['LGCR_PLUGIN'])
            backend = os.environ.get("LGCR_HASH_BACKEND", "cpu")
            case = benchmark.Case(3840, 2160, 1, 1, '420', 'spline36', '7', True)
            for bits in (32, 8, 10, 12, 16):
                src = benchmark.make_source(core, case, 1, image=args.image, bits=bits)
                f = core.lgcr.Recon(src, algo=7, kernel='spline36', bp=1., bpkernel='adaptive',
                                    backend=backend, strength=.8, sparse=1).get_frame(0)
                assert f.props.get('_LGCR_cuda_pipeline', 0) == int(backend == "cuda")
                consume(f, 'image', bits)
        if args.compare:
            assert not archive.read(1), 'extra frames in reference archive'
            for depth, info in sorted(totals.items()):
                print(json.dumps(dict(suite=args.suite, bits=depth, **info)))
            if args.check and any(v['property_changes'] or v['over_4_ulp'] or
                                  (depth != 32 and v['changed']) for depth, v in totals.items()):
                raise SystemExit('Rounding budget exceeded')


if __name__ == '__main__':
    main()
