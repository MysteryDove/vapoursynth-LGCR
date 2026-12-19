"""Check whether intentional colored strokes survive a 4:2:0 round trip.

Run once per build, with a shared output directory and distinct labels:
    python -m evaluation.fringe_lines --plugin old.so --label old --out /tmp/lines
    python -m evaluation.fringe_lines --plugin new.so --label new --out /tmp/lines --compare old new

The reference includes intentional tint and excludes injected displacement.
UV errors and peak differences use 8-bit code units, measured before RGB
conversion on a 16-bit pipeline. Compare errors against the reference as
well as changes from Algo 7. The guard-only comparison isolates
the extra effect of active fringe suppression within a build. With --compare,
the BP guard column is from the last build. Pass --extended for curves,
noisy lines, finite strokes and colored backgrounds.
"""
import argparse
import csv
from itertools import product
from pathlib import Path
import re

import numpy as np
import vapoursynth as vs

from evaluation.common import downsample_plane
from evaluation.v4_defaults import p16, prepare


PATTERNS = ("purple", "green", "purple-pair", "green-pair", "purple-green", "green-purple")
KERNELS = ("area", "lanczos")
Y, X = np.indices((96, 96))
INTERIOR = (X > 8) & (Y > 8) & (X < 87) & (Y < 87)


def luma(t):
    return .25 + .63 * np.exp(-.5 * (t / 1.7) ** 2)


def paint(t, pattern, amplitude):
    def stroke(x):
        return np.exp(-.5 * (x / 1.05) ** 2)

    # Hold the luma ridge fixed. Vary only the chroma carried by the
    # center or by the two intentionally painted shoulders.
    if pattern < 2:
        tint = stroke(t)
    elif pattern < 4:
        tint = stroke(t + 2) + stroke(t - 2)
    else:
        tint = stroke(t + 2) - stroke(t - 2)
    return (-amplitude if pattern % 2 else amplitude) * tint


def rgb(y, u, v):
    return np.stack((y + 1.5748*v, y - .187324*u - .468124*v, y + 1.8556*u), axis=-1)


def reconstruct(y, tint, kernel, location, base=0.):
    u, v = tint + base, tint - base
    reference = rgb(y, u, v)
    assert reference.min() >= 0 and reference.max() <= 1
    src = p16((y, downsample_plane(u, kernel, location),
               downsample_plane(v, kernel, location)), location)

    def run(fringe, guard):
        frame = vs.core.lgcr.Recon(src, fringe=fringe, fringebp=guard).get_frame(0)
        assert frame.format.id == vs.YUV444P16
        assert np.array_equal(frame[0], src.get_frame(0)[0])
        return np.stack([np.asarray(frame[p]) for p in (1, 2)]) / 65535 - .5

    return run(False, False), run(False, True), run(True, True)


def cases():
    normals = {"vertical": X-48, "horizontal": Y-48, "diagonal": (X+Y-96)/np.sqrt(2)}
    for pattern, kernel, loc, orientation, phase, amplitude in product(
            range(len(PATTERNS)), KERNELS, ("left", "center"), normals,
            (0., .5, 1., 1.5), (.025, .05, .06)):
        t = normals[orientation] - phase
        tint = paint(t, pattern, amplitude)
        mask = INTERIOR & (np.abs(t) <= 4)
        outputs = reconstruct(luma(t), tint, kernel, loc)
        base, guard, full = [uv[:, mask] * 255 for uv in outputs]
        target = tint[mask] * 255
        yield dict(pattern=PATTERNS[pattern], kernel=kernel, location=loc,
                   orientation=orientation, phase=phase, amplitude=amplitude,
                   delta=np.abs(full-base).max(), guard_delta=np.abs(guard-base).max(),
                   post_delta=np.abs(full-guard).max(), mae4=np.abs(base-target).mean(),
                   mae_guard=np.abs(guard-target).mean(), mae5=np.abs(full-target).mean())


def extended_cases():
    # Sweep off-axis lines separately from the original 864-case benchmark.
    # A finite stroke tests the ambiguous case where the colors end near
    # the peak, exactly as they do on a short contaminated highlight.
    shapes = ("straight", "curve", "noisy", "short", "colored", "colored-short", "split", "split-short")
    for shape, angle, phase, kernel in product(shapes, range(0, 180, 5), (0., .5), KERNELS):
        a = np.deg2rad(angle)
        along = (Y - 48) * np.cos(a) - (X - 48) * np.sin(a)
        t = (X - 48) * np.cos(a) + (Y - 48) * np.sin(a) - phase
        if shape == "curve":
            t += along**2 / 100
        y, tint = luma(t), paint(t, 4, .05)
        mask = INTERIOR & (np.abs(t) <= 4)
        if shape.endswith("short"):
            opacity = np.clip(6.5 - np.abs(along), 0, 1)
            y = .25 + (y - .25) * opacity
            tint *= opacity
            mask &= opacity > 0
        if shape == "noisy":
            rng = np.random.default_rng(angle)
            y += rng.normal(0, .008, y.shape)
            tint += rng.normal(0, .003, tint.shape)
        # Vary U-V independently of the purple/green stroke. Only the
        # split backdrop puts different colors on the two flanks.
        offset = np.zeros_like(tint)
        if shape.startswith("colored"):
            offset = .06 * (1 - np.exp(-.5 * (t / 2.)**2))
        if shape.startswith("split"):
            offset = .052 * np.tanh(t / 2.)
        outputs = reconstruct(y, tint, kernel, "left", offset)
        base, guard, full = [uv[:, mask] * 255 for uv in outputs]
        target = np.stack((tint + offset, tint - offset))[:, mask] * 255
        yield dict(shape=shape, angle=angle, phase=phase, kernel=kernel,
                   delta=np.abs(full-base).max(), mae4=np.abs(base-target).mean(),
                   mae_guard=np.abs(guard-target).mean(), mae5=np.abs(full-target).mean())


def compact_pair(angle, phase, *, continuous=False, colored=True):
    """Keep the background, luma ridge and endpoints identical for both labels."""
    a = np.deg2rad(angle)
    along = (Y - 48) * np.cos(a) - (X - 48) * np.sin(a)
    t = (X - 48) * np.cos(a) + (Y - 48) * np.sin(a) - phase
    alpha = 1. if continuous else np.clip(6.5 - np.abs(along), 0, 1)
    y = .25 + (luma(t) - .25) * alpha
    mask = (INTERIOR if continuous else alpha > 0) & (np.abs(t) <= 4)
    offset = .042 * np.tanh(t / 2.) + .07 - .09 * np.exp(-.5 * (t / 1.7)**2)
    if not colored:
        offset = np.zeros_like(t)
    pigments = paint(t, 4, .045) * alpha
    shift = .33 * (luma(t + .3) - luma(t - .3)) * alpha
    return y, offset, mask, pigments, shift


def compact_cases():
    # Only the painted reference includes the two shoulder colors.
    for angle, phase, kernel in product(range(0, 180, 5), (0., .5), KERNELS):
        y, offset, mask, pigments, shift = compact_pair(angle, phase)
        for kind, q in (("painted", pigments), ("shift", shift)):
            outputs = reconstruct(y, q, kernel, "left", offset)
            truth = np.stack((offset, -offset)) + (q if kind == "painted" else 0)
            errors = [np.abs(uv - truth)[:, mask].mean() * 255 for uv in outputs]
            delta = np.abs(outputs[0] - outputs[-1])[:, mask].max() * 255
            yield dict(kind=kind, angle=angle, phase=phase, kernel=kernel, delta=delta,
                       mae7=errors[0], mae_guard=errors[1], mae8=errors[2])


def summarize(rows):
    for label, patterns in [(p, (p,)) for p in PATTERNS] + [
            ("same-hue", PATTERNS[:4]), ("two-tone", PATTERNS[4:])]:
        group = [row for row in rows if row["pattern"] in patterns]

        def values(key):
            return np.array([row[key] for row in group])

        base, guard, full = map(values, ("mae4", "mae_guard", "mae5"))
        delta = values("delta")
        print(f"{label:14} n={len(group)} changed={sum(delta > 0)} >=1={sum(delta >= 1)} "
              f"worse={sum(full > base + 1e-7)} changed_vs_guard={sum(values('post_delta') > 0)} "
              f"peak={delta.max():.4f} MAE(7/guard/8)={base.mean():.6f}/"
              f"{guard.mean():.6f}/{full.mean():.6f}")


def charts(out, label, labels):
    from PIL import Image, ImageDraw

    t = X % 24 - 12
    y = luma(t)
    tint = np.choose(X // 24, [paint(t, m, .06) for m in (0, 1, 4, 5)])
    controls = ["Original", "Algo 7", "BP guard"]
    for kernel in KERNELS:
        directory = out / (kernel + "_frames")
        directory.mkdir(exist_ok=True)
        outputs = reconstruct(y, tint, kernel, "left")
        for name, uv in zip(controls + [label], [(tint, tint), *outputs]):
            pixels = np.rint(rgb(y, *uv).clip(0, 1) * 255).astype(np.uint8)
            Image.fromarray(pixels).save(directory / (name + ".png"))
        # Keep the crop identical across builds, including labels from prior runs.
        names = controls + labels
        chart = Image.new("RGB", (358 * len(names), 200), "#161a22")
        draw = ImageDraw.Draw(chart)
        for i, name in enumerate(names):
            with Image.open(directory / (name + ".png")) as frame:
                crop = frame.crop((4, 24, 92, 62))
                chart.paste(crop.resize((352, 152), Image.Resampling.NEAREST), (i * 358 + 3, 45))
            draw.text((i * 358 + 14, 15), name, fill="white")
        chart.save(out / (kernel + ".png"))


def build_label(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in ("Original", "v4", *KERNELS):
        raise argparse.ArgumentTypeError("Use a distinct build name with letters, digits, _ or -")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--label", type=build_label, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=build_label, nargs="+")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--extended", action="store_true", help="also sweep angle, curvature, noise and stroke length")
    parser.add_argument("--compact", action="store_true", help="compare painted and displaced short highlights")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(str(args.plugin.resolve()))
    rows = list(cases())
    with (args.out / (args.label + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    if args.extended:
        extended = list(extended_cases())
        with (args.out / (args.label + "-extended.csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=extended[0].keys())
            writer.writeheader()
            writer.writerows(extended)
    if args.compact:
        compact = list(compact_cases())
        with (args.out / (args.label + "-compact.csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=compact[0].keys())
            writer.writeheader()
            writer.writerows(compact)
        for kind in ("painted", "shift"):
            group = [row for row in compact if row["kind"] == kind]
            errors = np.mean([[r[k] for k in ("mae7", "mae_guard", "mae8")] for r in group], axis=0)
            print(f"{kind:14} n={len(group)} changed={sum(r['delta'] > 0 for r in group)} "
                  f"MAE(7/guard/8)={errors[0]:.6f}/{errors[1]:.6f}/{errors[2]:.6f}")
    if not args.no_charts:
        charts(args.out, args.label, args.compare or [args.label])


if __name__ == "__main__":
    main()
