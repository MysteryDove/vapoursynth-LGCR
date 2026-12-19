"""Compare automatic Classic DMA and legacy fallback in separate invocations."""
import argparse
import hashlib
import os

import numpy as np
import vapoursynth as vs

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--backend", choices=("cuda", "vulkan"), default="cuda")
parser.add_argument("--width", type=int, default=642, help="use 640 to exercise direct Vulkan copies")
parser.add_argument("--temporal", action="store_true", help="exercise the GPU temporal frame cache")
args = parser.parse_args()
core = vs.core
core.num_threads = 4
core.max_cache_size = 96
core.std.LoadPlugin(os.environ['LGCR_PLUGIN'])
fmt = core.query_video_format(vs.ColorFamily.YUV, vs.SampleType.INTEGER, 16, 1, 1)
clip = core.std.BlankClip(format=fmt, width=args.width, height=360, length=64)


def fill(n, f):
    f = f.copy()
    rng = np.random.default_rng(n)
    for k in range(3):
        target = np.asarray(f[k])
        target[:] = rng.integers(0, 65536, size=target.shape, dtype=np.uint16)
    return f


src = clip.std.ModifyFrame(clip, fill)
options = dict(algo=7, kernel="spline36", bp=1, bpkernel="adaptive", backend=args.backend)
op = core.lgcr.TRecon if args.temporal else core.lgcr.Recon
nodes = [op(src, **options) for _ in range(2)]
digest = hashlib.sha256()
for start in range(0, 64, 8):
    futures = [nodes[n % 2].get_frame_async(n) for n in range(start, start + 8)]
    for future in futures:
        out = future.result()
        assert out.props[f'_LGCR_{args.backend}_pipeline'] == 1
        assert out.props['_LGCR_gpu_io'] == 0
        if args.temporal:
            assert out.props[f'_LGCR_temporal_{args.backend}'] == 1
        # Direct, partially pinned and staged transfers must publish the same model.
        if args.backend == "cuda":
            keys = ("_LGCR_bp_cuda", "_LGCR_bp_confidence", "_LGCR_bp_lanczos", "_LGCR_bp_triangle")
            digest.update(np.asarray([out.props[k] for k in keys], dtype="<f8").tobytes())
        for p in range(3):
            digest.update(np.asarray(out[p]).tobytes())
    del futures, future, out
    if start == 24:
        core.max_cache_size = 2
print(digest.hexdigest())
del nodes, src, clip
