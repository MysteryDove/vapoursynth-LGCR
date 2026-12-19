"""The public Recon preset, legacy algorithm IDs and native 16-bit I/O."""
import os
from pathlib import Path

import numpy as np
import vapoursynth as vs

core = vs.core
core.num_threads = 4
root = Path(__file__).resolve().parents[1]
core.std.LoadPlugin(os.environ.get('LGCR_PLUGIN', str(root / 'liblgcr.so')))
recon = core.lgcr.Recon

preset = dict(algo=7, kernel="spline36", strength=.8, area=1, sparse=1, soft=1,
              texture=1, fallback=1, bp=1., bpkernel="adaptive", abp=1,
              bpframe=1, bpsoft=1, bplocal=1, bpbleed=1, backend="cpu")
model_props = ("_LGCR_bp_lanczos", "_LGCR_bp_triangle", "_LGCR_bp_confidence")


def fill(n, f):
    out = f.copy()
    rng = np.random.default_rng(7060 + n)
    for plane in range(3):
        a = np.asarray(out[plane])
        # Exercise low bits which would be lost by an FP16 round trip.
        a[:] = rng.integers(0, 65536, a.shape, dtype=np.uint16)
        a[0, :6] = [0, 1, 32767, 32768, 65534, 65535]
    out.props["_ChromaLocation"] = n
    out.props["_Range"] = n % 2
    return out


def equal(a, b, n=0):
    left, right = a.get_frame(n), b.get_frame(n)
    for p in range(3):
        np.testing.assert_array_equal(left[p], right[p], err_msg=f"frame {n}, plane {p}")
    for key in model_props:
        assert left.props.get(key) == right.props.get(key), key
    return left


blank = core.std.BlankClip(width=194, height=98, format=vs.YUV420P16, length=6)
source = blank.std.ModifyFrame(blank, fill)
default = recon(source)
explicit = recon(source, **preset)
assert default.format.id == vs.YUV444P16
for n in range(6):
    frame = equal(default, explicit, n)
    np.testing.assert_array_equal(frame[0], source.get_frame(n)[0])
    assert "_ChromaLocation" not in frame.props
    assert frame.props["_Range"] == n % 2
    assert all(key in frame.props for key in model_props)
    equal(recon(source, algo=7), explicit, n)
    equal(recon(source, algo=8), recon(source, algo=7, fringe=True, fringebp=True), n)

# The string backend replaces the numeric selector, including its BP-only mode.
for options, message in [
    (dict(backend="vulkan", algo=2), "Vulkan requires algo=7 or 8"),
    (dict(backend="auto"), "backend must be"),
    (dict(backend=""), "backend must be"),
    (dict(backend=b"cpu\x00cuda"), "backend must be"),
    (dict(kernel=b"spline36\x00other"), "kernel must be"),
    (dict(bpkernel=b"area\x00other"), "bpkernel must be"),
    (dict(loc=b"left\x00other"), "loc must be"),
    *((dict(cuda=mode), "cuda") for mode in (0, 1, 2)),
]:
    try:
        recon(source, **options)
    except (vs.Error, TypeError) as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"unexpectedly accepted {options}")

messages = []
handler = core.add_log_handler(lambda level, text: messages.append(str(text)))
try:
    for algo in (2, 4, 6):
        old = dict(algo=algo, kernel="lanczos", taps=3, strength=.8, area=0,
                   sparse=1, bp=0., abp=0, bpkernel="area")
        equal(recon(source, algo=algo), recon(source, **old))
finally:
    core.remove_log_handler(handler)
assert sum("algo=4 is deprecated" in text for text in messages) == 1, messages
equal(recon(source, taps=4), recon(source, **dict(preset, kernel="lanczos", taps=4)))
equal(recon(source, strength=0), recon(source, **dict(preset, strength=0, bp=0)))
equal(recon(source, strength=1), recon(source, **dict(preset, strength=1)))
equal(recon(source, strength=.4), recon(source, **dict(preset, strength=.4, bp=.5)))
equal(recon(source, strength=0, bp=.75), recon(source, **dict(preset, strength=0, bp=.75)))
equal(recon(source, bp=0), recon(source, **dict(preset, bp=0)))
equal(recon(source, bpkernel="area"), recon(source, **dict(preset, bpkernel="area")))
# No same-size 420 adjoint exists for these geometries.
for clip, kw in ((source, dict(width=232, height=128)),
                 (source.resize.Bilinear(format=vs.YUV422P16), {}),
                 (source.resize.Bilinear(format=vs.YUV444P16), {})):
    result = equal(recon(clip, **kw), recon(clip, **dict(preset, bp=0), **kw))
    assert all(key not in result.props for key in model_props)
print("Recon defaults, compatibility, YUV420P16 -> YUV444P16 and sitings passed")
