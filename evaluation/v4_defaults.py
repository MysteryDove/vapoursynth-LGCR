"""Compare 16-bit Recon defaults on fresh scenes without changing archived evaluations."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter
import vapoursynth as vs

from evaluation.algo7_study import codec, mixed
from evaluation.common import SITING, downsample_plane, make_scene, profile_metrics

V4 = dict(algo=7, kernel="spline36", bp=1., bpkernel="adaptive", strength=.8, sparse=1)
METHODS = {
    **{f"a{a}_{k}": dict(algo=a, kernel=k, taps=3, bp=0., strength=.8, sparse=1)
       for k in ("lanczos", "spline36") for a in (2, 4, 6)},
    "off": dict(V4, bp=0.),
    "half": dict(V4, bp=.5),
    "spline16": dict(V4, kernel="spline16"),
    "weak": dict(V4, strength=.6),
    "strong": dict(V4, strength=1.),
    "v4": V4,
}
METRICS = ("edge_mae", "p99", "bleed_mass", "ringing_mass", "alias_px")


def prepare(plugin):
    vs.core.num_threads = 1
    vs.core.std.LoadPlugin(plugin)


def p16(frame, loc):
    blank = vs.core.std.BlankClip(width=96, height=96, format=vs.YUV420P16, length=1)
    # Match LGCR's normalization and the full-range integer convention used
    # in evaluation.common.degrade_scene. No zimg range conversion here.
    planes = [np.rint(np.clip(np.asarray(a, dtype=float) + (.5 if i else 0), 0, 1)
                      * 65535).astype(np.uint16) for i, a in enumerate(frame)]

    def fill(n, f):
        out = f.copy()
        for k, values in enumerate(planes):
            np.copyto(np.asarray(out[k]), values)
        out.props["_ChromaLocation"] = SITING[loc][2]
        return out

    return blank.std.ModifyFrame(blank, fill)


def evaluate(task, methods=METHODS):
    family, seed = task
    yy, xx = np.indices((96, 96))
    interior = (xx >= 6) & (xx < 90) & (yy >= 6) & (yy < 90)
    single = family == "single"
    if single:
        scene = make_scene(seed, "p16")
        y, u, v = scene.y, scene.u, scene.v
        condition = scene.condition
        mask = interior & (abs(xx - scene.edge_x[:, None]) <= 4)
    else:
        y, u, v = mixed(seed)
        condition = "soft" if seed % 2 else "sharp"
        mag = np.sqrt(sum(a*a for c in (u, v) for a in np.gradient(c)))
        mask = interior & maximum_filter(mag > .03, 7)
    rows = []
    cases = [(k, loc) for k in ("area", "lanczos", "triangle", "bicubic")
             for loc in ("left", "center")]
    inputs = [(y, downsample_plane(u, k, loc), downsample_plane(v, k, loc)) for k, loc in cases]
    for qp in ([0] if single else [0, 22, 34, 40]):
        degraded = codec(inputs[:4], qp) if qp else inputs
        for (kernel, loc), frame in zip(cases, degraded):
            src = p16(frame, loc)
            for method, options in methods.items():
                f = vs.core.lgcr.Recon(src, **options).get_frame(0)
                assert f.format.id == vs.YUV444P16
                a, b = (np.asarray(f[k], dtype=float)/65535 - .5 for k in (1, 2))
                errors = .5*(abs(a-u) + abs(b-v))[mask]
                prof = profile_metrics(scene, a, b) if single else {}
                rows.append(dict(family=family, seed=seed, condition=condition,
                                 source=kernel, loc=loc, qp=qp, method=method,
                                 edge_mae=errors.mean(), p99=np.quantile(errors, .99),
                                 **{k: prof.get(k, np.nan) for k in METRICS[2:]}))
    return rows


def summarize(rows):
    paired = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        for cond in ("all", r["condition"]):
            group = (r["family"], r["qp"], cond)
            paired[group][r["method"]][r["seed"]].append([float(r[k]) for k in METRICS])
    for (family, qp, cond), data in paired.items():
        seeds = sorted(data["v4"])
        score = {k: np.mean([v[i] for i in seeds], axis=1) for k, v in data.items()}
        indices = np.random.default_rng(731).integers(len(seeds), size=(4000, len(seeds)))
        for method, value in score.items():
            delta = value[:, 0] - score["a2_lanczos"][:, 0]
            lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            means = {k: np.nanmean(v) if np.isfinite(v).any() else ""
                     for k, v in zip(METRICS, value.T)}
            yield dict(family=family, qp=qp, condition=cond, method=method, n=len(seeds),
                       **means, delta_a2=delta.mean(), lo=lo, hi=hi,
                       wins=(delta < -1e-7).sum(), losses=(delta > 1e-7).sum())


def write(file, rows):
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / "p16.csv.gz"
    if args.summarize:
        with gzip.open(raw, "rt") as f:
            rows = list(csv.DictReader(f))
    else:
        tasks = [("single", n) for n in range(24000, 24064)]
        tasks += [("mixed", n) for n in range(25000, 25128)]
        with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn"), initializer=prepare,
                                 initargs=(os.environ["LGCR_PLUGIN"],)) as pool:
            rows = [r for batch in pool.map(evaluate, tasks) for r in batch]
        with gzip.open(raw, "wt") as f:
            write(f, rows)
    with (args.out / "p16-summary.csv").open("w") as f:
        write(f, list(summarize(rows)))
    print(len(rows), "matched YUV420P16 observations")
