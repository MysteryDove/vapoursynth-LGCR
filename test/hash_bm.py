"""Compare same-backend hashes across builds, or measure CUDA errors against CPU."""
import hashlib
import os

import numpy as np
import vapoursynth as vs

core = vs.core
core.num_threads = 4
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
recon = getattr(core, os.getenv("LGCR_NAMESPACE", "lgcr")).Recon
cuda = os.getenv("LGCR_HASH_BACKEND") == "cuda"
resident = os.getenv("LGCR_TEST_GPU_IO") == "1"
sizes = [(2, 2), (8, 8), (10, 14), (16, 8), (24, 16), (48, 32), (50, 52), (66, 70),
         (128, 132), (174, 98), (258, 130), (322, 388), (320, 432), (258, 780), (448, 256), (192, 108)]
cases = [(1, 1, .01), (0, 0, .01), (1, 0, .03), (0, 1, .004)]


def source(width, height, seed):
    blank = core.std.BlankClip(width=width, height=height, format=vs.YUV420PS, length=6)

    def fill(n, f):
        out = f.copy()
        rng = np.random.default_rng(seed + 47 * n)
        # Exact repetition stresses equal-cost matches. Frame 2 has no edges.
        noise = (0., .002, .006, .012, .04, .2)[n]
        for p in range(3):
            a = np.asarray(out[p])
            yy, xx = np.indices(a.shape)
            stripes = ((xx * 2 + yy) % 47 > 22) * (.22 if n != 2 else 0.)
            a[:] = (.4 if not p else -.07) + noise * rng.normal(size=a.shape) + stripes
        out.props["_ChromaLocation"] = n
        return out

    return blank.std.ModifyFrame(blank, fill)


def chroma(frame):
    return np.stack([np.asarray(frame[p]) for p in (1, 2)])


def digest(uv):
    return hashlib.sha256(uv.tobytes()).hexdigest()


for case, (w, h) in enumerate(sizes):
    src = source(w, h, 1371 + case)
    for bits in (32, 16, 10, 8):
        clip = src
        if bits != 32:
            fmt = core.query_video_format(vs.YUV, vs.INTEGER, bits, 1, 1)
            clip = src.resize.Bilinear(format=fmt, dither_type="none")
        for j, (bp, sparse, sigma) in enumerate(cases):
            args = dict(bm=True, bp=bp, sparse=sparse, sigma=sigma)
            cpu = recon(clip, **args)
            if cuda:
                node = recon(clip.std.GPUUpload() if resident else clip, backend="cuda", **args)
                if resident:
                    node = node.std.GPUDownload()
                pending = [node.get_frame_async(i) for i in range(len(clip))]
            for i in range(len(clip)):
                ref = cpu.get_frame(i)
                u = chroma(ref)
                if not cuda:
                    print(case, bits, j, i, digest(u))
                    continue
                out = pending[i].result()
                assert out.props["_LGCR_cuda_pipeline"] and np.array_equal(ref[0], out[0])
                assert bool(out.props["_LGCR_gpu_io"]) == resident
                v = chroma(out)
                error = np.abs(v.astype(float) - u)
                assert np.isfinite(error).all()
                above = np.count_nonzero(error > (2e-5 if bits == 32 else 1))
                print(case, bits, j, i, digest(u), digest(v), error.max(), error.mean(), above, error.size)
