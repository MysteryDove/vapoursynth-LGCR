"""R81 GPU ownership under concurrent CUDA readers and a Vulkan download."""
import gc
import os

import numpy as np
import vapoursynth as vs

core = vs.core
core.std.LoadPlugin(os.environ["LGCR_PLUGIN"])
core.num_threads = 8
configs = [
    dict(bp=1, bpkernel="area"),
    dict(bp=1, bpkernel="mix"),
    dict(bp=1, bpkernel="adaptive"),
    dict(bp=0),
    dict(bp=1, bpkernel="adaptive", trad=1),
    dict(bp=0, trad=2),
]
length = 24
require_async = os.getenv("LGCR_REQUIRE_ASYNC") == "1"
sync = os.getenv("LGCR_GPU_ASYNC") == "0"


def source(bits):
    fmt = core.query_video_format(vs.YUV, vs.FLOAT if bits == 32 else vs.INTEGER, bits, 1, 1)
    blank = core.std.BlankClip(width=514, height=290, format=fmt, length=length)

    def fill(n, f):
        out = f.copy()
        rng = np.random.default_rng(bits * 1024 + n)
        for k in range(3):
            a = np.asarray(out[k])
            if bits == 32:
                a[:] = rng.random(a.shape, dtype=np.float32) - (.5 if k else 0)
            else:
                a[:] = rng.integers(0, 1 << bits, a.shape, dtype=a.dtype)
        out.props["_R81Serial"] = n
        # Stretch runs of equal siting, then force plan changes.
        out.props["_ChromaLocation"] = (n // 4) % 6
        return out

    return blank.std.ModifyFrame(blank, fill)


def check(bits):
    host = source(bits)
    shared = host.std.GPUUpload()
    # These nodes see the same upload. The last reader is an ordinary
    # Vulkan consumer and must continue to see the unmodified input.
    def recon(clip, cfg):
        op = core.lgcr.TRecon if "trad" in cfg else core.lgcr.Recon
        return op(clip, backend="cuda", algo=7, kernel="spline36", **cfg)

    gpu = [recon(shared, cfg) for cfg in configs]
    assert all(g.gpu_resident for g in gpu)
    consumers = [g.std.GPUDownload() for g in gpu] + [shared.std.GPUDownload()]
    reference = [recon(host, cfg) for cfg in configs] + [host]
    # Pin some original frames to force shared copies, then release
    # these extra references while consumers are still running.
    held = [shared.get_frame(i) for i in range(0, length, 4)]
    pending = []
    for i in range(length):
        for j in range(len(consumers)):
            k = (i + j) % len(consumers)
            pending.append((i, k, consumers[k].get_frame_async(i)))
    held.clear()
    del gpu, consumers, shared
    gc.collect()
    for i, k, future in reversed(pending):
        got = future.result(timeout=90)
        with reference[k].get_frame(i) as expected:
            assert got.props["_R81Serial"] == i, (bits, i, k, "serial")
            if k < len(configs):
                assert got.props["_LGCR_gpu_io"] == 1
                if "trad" in configs[k]:
                    assert got.props["_LGCR_temporal_cuda"] == 1
                if sync or require_async:
                    assert got.props["_LGCR_gpu_async"] == int(not sync), (bits, i, k, "async")
                assert expected.props["_LGCR_cuda_pipeline"] == 1
                for key in ("_LGCR_bp_cuda", "_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence"):
                    if key in expected.props:
                        assert got.props[key] == expected.props[key], (bits, i, k, key)
            for plane in range(3):
                assert np.array_equal(expected[plane], got[plane]), (bits, i, k, plane)
    print("OK", bits, "bits", len(pending), "frames")


for depth in (16, 32):
    check(depth)
