"""Run twice with different LGCR_PLUGIN values and diff the emitted hashes."""
import hashlib
import os

import numpy as np
import vapoursynth as vs

core = vs.core
core.num_threads = 1
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
backend = os.environ.get("LGCR_HASH_BACKEND", "cpu")
rng = np.random.default_rng(41)
fmt = core.query_video_format(vs.YUV, vs.FLOAT, 32, 1, 1)
sizes = [(2, 2), (6, 8), (18, 14), (34, 68), (62, 100), (126, 194),
         (192, 128), (320, 160), (514, 200), (1032, 198), (1920, 128), (3840, 100)]


def source(w, h, sparse):
    planes = [rng.random((h // s, w // s), dtype=np.float32) - (.5 if s == 2 else 0)
              for s in (1, 2, 2)]
    if sparse:
        for plane in planes:
            edge = plane.shape[1] * 3 // 4
            plane[:, :edge] = .1
            plane[:, edge + 8:] = .6

    def fill(n, f):
        out = f.copy()
        for p, plane in enumerate(planes):
            np.copyto(np.asarray(out[p]), plane)
        return out

    blank = core.std.BlankClip(width=w, height=h, format=fmt, length=1)
    return blank.std.ModifyFrame(blank, fill)


for width, height in sizes:
    for pattern in ("sparse", "noise"):
        clip = source(width, height, pattern == "sparse")
        for loc in range(6):
            src = clip.std.SetFrameProps(_ChromaLocation=loc)
            for model in ("adaptive", "mix", "area", "triangle"):
                node = core.lgcr.Recon(src, backend=backend, algo=7, bp=1, bpkernel=model, kernel="spline36",
                                       ar=[0, -1, .03][loc % 3], sparse=int(loc != 3))
                frame = node.get_frame(0)
                if backend == "cuda":
                    assert frame.props["_LGCR_cuda_pipeline"] == 1
                uv = np.stack([np.asarray(frame[1]), np.asarray(frame[2])])
                print(width, height, pattern, loc, model, hashlib.sha256(uv.tobytes()).hexdigest()[:16])
