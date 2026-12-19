"""Cross stroke length and U−V background, then omit one Algo 8 check at a time.

Run on Linux with python -m evaluation.fringe_ablation --out build/ablation.
Builds are CPU only. The edited sources and plugins live in a temporary
directory so no experimental controls are present in the shipped plugin.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import vapoursynth as vs

from evaluation.common import downsample_plane
from evaluation.fringe_lines import KERNELS, compact_pair, p16, rgb


ROOT = Path(__file__).resolve().parents[1]
# Substitute the neutral factor in a private copy of the detector. Keep
# the original RHS after the conditional so it is still type checked.
OMISSIONS = {
    "no_support": ("support", "1.f"),
    "no_coherence": ("coherence", "0.f"),
    "no_field": ("field", "1.f"),
    "no_residual": ("scale", "1.f"),
}


def build_plugins(directory):
    for name in ("meson.build", "meson.options"):
        shutil.copy(ROOT / name, directory)
    for name in ("src", "subprojects"):
        shutil.copytree(ROOT / name, directory / name)
    build = directory / "build"
    subprocess.run(["meson", "setup", build, directory, "-Dtests=false"], check=True)
    header = directory / "src/fringe_common.h"
    original = header.read_text()
    plugins = {}
    for name in ("full", *OMISSIONS):
        if name in OMISSIONS:
            variable, neutral = OMISSIONS[name]
            marker = f"const float {variable} = "
            if original.count(marker) != 1:
                raise RuntimeError(f"Cannot uniquely identify {variable} in {header}")
            header.write_text(original.replace(marker, marker + f"true ? {neutral} : "))
        subprocess.run(["meson", "compile", "-C", build, "lgcr"], check=True)
        # Keep each image at a unique path while the loader retains it.
        lib = directory / f"{name}.so"
        shutil.copy(build / "liblgcr.so", lib)
        namespace = "lgcr_" + name
        vs.core.std.LoadPlugin(str(lib), forcens=namespace, forceid="dev.bsflab." + namespace)
        plugins[name] = getattr(vs.core, namespace)
    return plugins


def measure(plugins, y, offset, mask, tint, kind, kernel):
    u, v = tint + offset, tint - offset
    image = rgb(y, u, v)
    assert image.min() >= 0 and image.max() <= 1
    src = p16((y, downsample_plane(u, kernel, "left"),
               downsample_plane(v, kernel, "left")), "left")
    luma = np.array(src.get_frame(0)[0])
    truth = np.stack((offset, -offset)) + (tint if kind == "painted" else 0)
    target = truth[:, mask]

    def run(plugin, **options):
        frame = plugin.Recon(src, **options).get_frame(0)
        assert frame.format.id == vs.YUV444P16
        assert np.array_equal(frame[0], luma)
        return np.stack([np.asarray(frame[p])[mask] for p in (1, 2)]) / 65535 - .5

    full = plugins["full"]
    base = run(full, algo=7)
    variants = {"algo7": base, "guard_only": run(full, algo=7, fringebp=True),
                "no_guard": run(full, algo=8, fringebp=False)}
    variants.update({name: run(plugin, algo=8) for name, plugin in plugins.items()})
    for name, output in variants.items():
        yield dict(method=name, mae=np.abs(output - target).mean() * 255,
                   delta7=np.abs(output - base).max() * 255,
                   delta8=np.abs(output - variants["full"]).max() * 255)


def cases(plugins):
    for length, background, angle, phase, kernel in product(
            ("short", "long"), ("ridge", "equal"), range(0, 180, 5), (0., .5), KERNELS):
        y, offset, mask, paint, shift = compact_pair(
            angle, phase, continuous=length == "long", colored=background == "ridge")
        for kind, tint in (("painted", paint), ("shift", shift)):
            for result in measure(plugins, y, offset, mask, tint, kind, kernel):
                yield dict(length=length, background=background, angle=angle,
                           phase=phase, kernel=kernel, kind=kind, **result)


def summarize(rows):
    keys = ("length", "background", "kind")
    for scene in dict.fromkeys(tuple(row[k] for k in keys) for row in rows):
        group = [row for row in rows if tuple(row[k] for k in keys) == scene]
        base = np.array([r["mae"] for r in group if r["method"] == "algo7"])
        for method in dict.fromkeys(row["method"] for row in group):
            results = [r for r in group if r["method"] == method]
            errors = np.array([r["mae"] for r in results])
            yield dict(zip(keys, scene), method=method, n=len(results), mae=errors.mean(),
                       better7=sum(errors < base), worse7=sum(errors > base),
                       peak7=max(r["delta7"] for r in results),
                       changed8=sum(r["delta8"] > 0 for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    vs.core.num_threads = 1
    with tempfile.TemporaryDirectory() as temp:
        rows = list(cases(build_plugins(Path(temp))))
    for name, data in (("cases", rows), ("summary", list(summarize(rows)))):
        with (args.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
