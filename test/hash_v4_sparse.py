"""Diff conservative work masks by comparing outputs across same-backend builds.

Use LGCR_PLUGIN and LGCR_HASH_BACKEND=cpu or cuda. These mostly flat inputs put
isolated activity on both sides of common column, row, tile and warp edges.
"""
import hashlib
import os
import struct

import numpy as np
import vapoursynth as vs

core = vs.core
core.num_threads = 1
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
backend = os.environ.get("LGCR_HASH_BACKEND", "cpu")


def generate(w, h):
    rng = np.random.default_rng(w * 5 + 57 * h)
    fmt = core.query_video_format(vs.YUV, vs.FLOAT, 32, 1, 1)
    frames = core.std.BlankClip(width=w, height=h, format=fmt, length=9)
    planes = [rng.standard_normal((h//2, w//2), dtype=np.float32) * .12 for _ in range(2)]
    noise = rng.standard_normal((h, w), dtype=np.float32)
    # Weak gradients probe the activity threshold. Sparse dots and short
    # line segments also leave entire inactive 64x64 blocks in the frame.
    points = (0, 1, 14, 15, 16, 27, 28, 31, 32, 48, 49, 62, 63, 64, 65, 95, 111,
              127, 128, 129, 223, 224, 255, 256, 257, 447, 448, 513, w - 1)

    def fill(n, f):
        frame = f.copy()
        y = np.asarray(frame[0])
        y[:] = .5
        if n < 5:
            for i in range(n, len(points), 5):
                xx = min(w-1, points[i])
                yy = min(h-1, points[(3*i+n) % len(points)])
                y[yy:yy+1+n, xx:xx+1+n] = .9375
            y[-1, -1] = .125
        elif n < 8:
            y[:] += noise * (.012, .024, .048)[n-5]
        for p, data in enumerate(planes, 1):
            np.copyto(np.asarray(frame[p]), data)
        return frame

    return frames.std.ModifyFrame(frames, fill)


def emit(frame, *label):
    digest = hashlib.sha256()
    for p in (1, 2):
        digest.update(np.asarray(frame[p]).tobytes())
    for name in ("_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence"):
        digest.update(struct.pack("!d", frame.props[name]))
    print(*label, digest.hexdigest()[:32])


def run(consume=emit):
    for w, h in ((2, 2), (2, 156), (226, 2), (16, 14), (30, 32), (64, 66), (94, 62),
                 (128, 128), (222, 258), (224, 318), (226, 320), (448, 192), (578, 386)):
        clip = generate(w, h)
        for loc in range(6):
            src = clip.std.SetFrameProps(_ChromaLocation=loc)
            for stretch in (0., 1., 2., 3.5):
                node = core.lgcr.Recon(src, backend=backend, algo=7, bp=1., bpkernel="adaptive",
                                       kernel="spline36", strength=.8, sparse=1,
                                       stretch=stretch, ms=.8 if loc % 2 else 1., sigma=.015)
                for n in range(len(src)):
                    f = node.get_frame(n)
                    assert np.array_equal(src.get_frame(n)[0], f[0])
                    if backend == "cuda":
                        assert f.props["_LGCR_cuda_pipeline"] == 1
                    consume(f, w, h, loc, stretch, n)


if __name__ == "__main__":
    run()
