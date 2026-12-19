"""Paired synthetic tests for purple/green suppression. Run as evaluation.fringe_study.

Errors are normalized chroma units in a six-pixel band around each edge.
The injected color is present before subsampling and absent from the target.
Clean and painted cases instead retain all original color in the target.
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import vapoursynth as vs

from evaluation.common import downsample_plane
from evaluation.v4_defaults import evaluate as evaluate_controls, p16, prepare, write


METHODS = {
    "v4": {},
    "post": dict(algo=8, fringebp=0),
    "guarded": dict(algo=8, fringe=0, fringebp=1),
    "both": dict(algo=8),
}
# BT.709 chroma of equal red and blue shifts relative to green. Scaling
# cancels in the projection. Both polarities are penalized equally.
AXIS = np.array([.7152 / 1.8556, .7152 / 1.5748])
AXIS /= np.linalg.norm(AXIS)
METRICS = ("uv_mae", "axis_mae", "uv_p99")


def scenes(seed, soft):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((96, 96))
    angle = rng.uniform(0, np.pi)
    distance = (xx - 47.5) * np.cos(angle) + (yy - 47.5) * np.sin(angle) + rng.uniform(-.5, .5)
    width = rng.uniform(3., 8.)
    blur = 1.3 if soft else .4
    shift = rng.uniform(.45, 1.5) * rng.choice([-1, 1])
    fg = rng.uniform(-.025, .025, (2, 1, 1))
    bg = rng.uniform(-.06, .06, (2, 1, 1))
    level = rng.uniform(.72, .91)
    interior = (xx >= 8) & (yy >= 8) & (xx < 88) & (yy < 88)

    for shape in ("edge", "line"):
        def coverage(x):
            if shape == "edge":
                return ndtr(x / blur)
            return ndtr((x + width / 2) / blur) - ndtr((x - width / 2) / blur)

        edge = distance if shape == "edge" else abs(distance) - width / 2
        mask = interior & (abs(edge) <= 6)
        alpha = coverage(distance)
        y = .24 + (level - .24) * alpha
        clean = bg + (fg - bg) * alpha

        # Approximate lateral channel misregistration with opposite R+B
        # and G offsets. Retain only its chroma component to hold Y fixed.
        diff = coverage(distance + shift / 2) - coverage(distance - shift / 2)
        contamination = .09 * AXIS[:, None, None] * diff
        yield shape, "injected", y, clean + contamination, clean, mask
        yield shape, "clean", y, clean, clean, mask

        # Intentional purple and green accents straddling the contour.
        # Reverse polarity with the shift so hue order cannot identify a defect.
        tint = .058 * np.sign(shift) * AXIS[:, None, None]
        paint = tint * (2 * alpha - 1) * np.exp(-.5 * (edge / 2.8) ** 2)
        painted = clean + paint
        yield shape, "painted", y, painted, painted, mask


def measure(src, target, mask, options):
    frame = vs.core.lgcr.Recon(src, **options).get_frame(0)
    assert frame.format.id == vs.YUV444P16
    assert np.array_equal(frame[0], src.get_frame(0)[0])
    uv = np.stack([np.asarray(frame[p], dtype=float) for p in (1, 2)]) / 65535 - .5
    delta = (uv - target)[:, mask]
    error = np.abs(delta).mean(axis=0)
    return dict(uv_mae=error.mean(), axis_mae=np.abs(AXIS @ delta).mean(),
                uv_p99=np.quantile(error, .99))


def evaluate(seed):
    for softness in ("sharp", "soft"):
        for shape, case, y, uv, target, mask in scenes(seed, softness == "soft"):
            for kernel in ("area", "lanczos"):
                for loc in ("left", "center"):
                    src = p16((y, *(downsample_plane(c, kernel, loc) for c in uv)), loc)
                    for method, options in METHODS.items():
                        yield dict(seed=seed, shape=shape, case=case, softness=softness,
                                   kernel=kernel, loc=loc, method=method,
                                   **measure(src, target, mask, options))


def summarize(rows):
    # Keep all degradations of a given seed in the same bootstrap unit.
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        for shape in ("all", r["shape"]):
            group = groups[r["case"], r["softness"], shape]
            group[r["method"]][r["seed"]].append([r[m] for m in METRICS])
    for (case, softness, shape), methods in groups.items():
        seeds = sorted(methods["v4"])
        indices = np.random.default_rng(913).integers(len(seeds), size=(4000, len(seeds)))
        averages = {m: np.mean([a[s] for s in seeds], axis=1) for m, a in methods.items()}
        for name, scores in averages.items():
            row = dict(case=case, softness=softness, shape=shape, method=name, n=len(seeds))
            for i, metric in enumerate(METRICS):
                delta = scores[:, i] - averages["v4"][:, i]
                lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
                row.update({metric: scores[:, i].mean(), metric + "_delta": delta.mean(),
                            metric + "_lo": lo, metric + "_hi": hi})
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=36000)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--controls", action="store_true",
                        help="also repeat the original single-edge and mixed P16 inputs with all four modes")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    prepare(os.environ["LGCR_PLUGIN"])
    rows = [r for seed in range(args.start, args.start + args.seeds) for r in evaluate(seed)]
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("fringe.csv", rows), ("fringe-summary.csv", list(summarize(rows)))):
        with (args.out / name).open("w", newline="") as f:
            write(f, data)
    print(len(rows), "paired observations")
    if args.controls:
        tasks = [("single", n) for n in range(24000, 24064)]
        tasks += [("mixed", n) for n in range(25000, 25128)]
        controls = [r for task in tasks for r in evaluate_controls(task, METHODS)]
        with (args.out / "normal.csv").open("w", newline="") as f:
            write(f, controls)
        print(len(controls), "control observations")
