"""Independent exploratory study. Does not overwrite paper-v0.1 outputs."""
import argparse
import csv
import gzip
import subprocess
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from evaluation.common import downsample_plane, make_scene, measure_scene
from evaluation.run import CORE, ROOT, frame_uv, make_420_clip, wada_ejbf

RESULT = Path(__file__).parent / "results" / "algo7"
METHODS = {
    "default": {},
    "plain": dict(strength=0),
    "a4": dict(algo=4),
    "a6": dict(algo=6),
    "a6_area": dict(algo=6, area=1),
    "a6_bp025": dict(algo=6, area=1, bp=0.25),
    "a6_bm": dict(algo=6, area=1, bm=1),
    "a7": dict(algo=7, fallback=0, abp=0),
    "a6_sparse": dict(algo=6, sparse=1),
    "a7_sparse": dict(algo=7, fallback=0, abp=0, sparse=1),
    "a7_bm": dict(algo=7, fallback=0, abp=0, bm=1),
    "no_soft": dict(algo=7, fallback=0, abp=0, soft=0),
    "no_texture": dict(algo=7, fallback=0, abp=0, texture=0),
    "legacy_guide": dict(algo=7, fallback=0, abp=0, area=0),
    "bp025": dict(algo=7, fallback=0, abp=0, bp=0.25),
    "bp1": dict(algo=7, fallback=0, abp=0, bp=1),
}


def mixed(seed):
    """Independent overlapping shapes with thin outlines and variable chroma softness."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((96, 96))
    rgb = np.broadcast_to(rng.uniform(.08, .92, 3), (96, 96, 3)).copy()
    for i in range(12):
        x, y = rng.uniform(0, 96, 2)
        theta = rng.uniform(0, np.pi)
        a = (xx-x)*np.cos(theta) + (yy-y)*np.sin(theta)
        b = (yy-y)*np.cos(theta) - (xx-x)*np.sin(theta)
        ratio = rng.uniform(1, 3)
        d = (np.hypot(a, b*ratio) if i % 2 else np.maximum(abs(a), abs(b)*ratio))
        d -= rng.uniform(5, 27)

        def fill(color, t):
            m = np.clip(.5 - (d-t)/ratio, 0, 1)[..., None]
            rgb[:] = rgb*(1-m) + color*m

        if i % 3 == 0:
            fill(.045, rng.uniform(1.2, 3)*ratio)
        fill(rng.uniform(.03, .97, 3), 0)
    r, g, b = rgb.transpose(2, 0, 1)
    y = .2126*r + .7152*g + .0722*b
    u, v = (b-y)/1.8556, (r-y)/1.5748
    y = np.clip(y + .04*np.sin((xx+yy)/7), 0, 1)
    if seed % 2:
        sigma = rng.uniform(.65, 2.2)
        u, v = (gaussian_filter(c, sigma) for c in (u, v))
    return tuple(a.astype('f') for a in (y, u, v))


def codec(frames, qp):
    def run(args, buf):
        return subprocess.run(['ffmpeg', '-v', 'error', *args, 'pipe:1'], input=buf,
                              stdout=subprocess.PIPE, check=True).stdout

    buf = b''.join(np.rint(np.clip(255*a + (128 if i else 0), 0, 255)).astype('u1').tobytes()
                   for f in frames for i, a in enumerate(f))
    enc = run(['-f', 'rawvideo', '-s', '96x96', '-pix_fmt', 'yuv420p', '-r', '24',
               '-i', 'pipe:0', '-c:v', 'libx264', '-threads', '1', '-qp', str(qp),
               '-g', '1', '-f', 'h264'], buf)
    dec = run(['-f', 'h264', '-threads', '1', '-i', 'pipe:0', '-pix_fmt', 'yuv420p',
               '-f', 'rawvideo'], enc)
    assert len(dec) == len(buf)
    return [(a[:4].reshape(96, 96)/255, (a[4]-128)/255, (a[5]-128)/255)
            for a in np.frombuffer(dec, 'u1').astype('f').reshape(-1, 6, 48, 48)]


def initialize():
    CORE.num_threads = 1
    CORE.std.LoadPlugin(str(ROOT / "liblgcr.so"))


def run_scene(seed, methods=METHODS, include_wada=True):
    single = seed < 10000
    if single:
        scene = make_scene(seed, 'algo7')
        y, u, v = scene.y, scene.u, scene.v
        condition = scene.condition
    else:
        y, u, v = mixed(seed)
        condition = 'soft' if seed % 2 else 'sharp'
    yy, xx = np.indices(y.shape)
    interior = (xx >= 6) & (xx < 90) & (yy >= 6) & (yy < 90)
    if single:
        mask = interior & (abs(xx-scene.edge_x[:, None]) <= 4)
    else:
        mag = np.sqrt(sum(a*a for c in (u, v) for a in np.gradient(c)))
        mask = interior & maximum_filter(mag > .03, 7)
    rows = []
    for obs in ('clean', 'qp22', 'qp34', 'texture'):
        kernels = ('area', 'lanczos')
        if obs == 'clean' and single:
            kernels += ('triangle', 'bicubic')
        guide = y
        if obs == 'texture':
            guide = np.clip(y + .045*np.cos(2*np.pi*(xx/3 + yy/7)), 0, 1).astype('f')
        cases = [(k, loc) for k in kernels for loc in ('left', 'center')]
        frames = [(guide, downsample_plane(u, k, loc), downsample_plane(v, k, loc))
                  for k, loc in cases]
        if obs.startswith('qp'):
            frames = codec(frames, int(obs[2:]))
        for (k, loc), (guide, cu, cv) in zip(cases, frames):
            clip = make_420_clip(guide, cu, cv, loc)
            for method in list(methods) + (['wada'] if include_wada else []):
                if method == 'wada':
                    ou, ov = wada_ejbf(guide, cu, cv, loc)
                else:
                    # Freeze the original v1/v2 controls after the v4 default change.
                    opts = dict(algo=2, kernel='lanczos', bp=0., bpkernel='area')
                    if method != 'default':
                        opts.update(taps=4, sparse=0)
                    opts.update(methods[method])
                    ou, ov = frame_uv(CORE.lgcr.Recon(clip, **opts))
                err = .5*(abs(ou-u) + abs(ov-v))
                row = dict(dataset='single' if single else 'mixed', seed=seed,
                           condition=condition, obs=obs, kernel=k, loc=loc, method=method,
                           edge_mae=err[mask].mean(), p99=np.quantile(err[mask], .99),
                           mae=err[interior].mean(), phase_abs_px=np.nan,
                           alias_px=np.nan, ringing_mass=np.nan, bleed_mass=np.nan)
                if single:
                    metrics = measure_scene(scene, ou, ov)
                    for metric in ('phase_abs_px', 'alias_px', 'ringing_mass', 'bleed_mass'):
                        row[metric] = metrics[metric]
                rows.append(row)
    return rows


def summarize(rows, methods=METHODS, include_wada=True):
    summary = []
    for dataset in ('single', 'mixed'):
        for obs in ('clean', 'qp22', 'qp34', 'texture'):
            group = [r for r in rows if r['obs'] == obs and r['dataset'] == dataset]
            for cond in ['all'] + sorted({r['condition'] for r in group}):
                subset = [r for r in group if cond == 'all' or cond == r['condition']]
                seeds = sorted({r['seed'] for r in subset})
                means = {}
                for method in list(methods) + (['wada'] if include_wada else []):
                    data = [r for r in subset if r['method'] == method]
                    means[method] = {key: np.array([
                        np.mean([float(r[key]) for r in data if r['seed'] == seed])
                        for seed in seeds]) for key in
                        ('edge_mae', 'p99', 'mae', 'phase_abs_px', 'alias_px', 'ringing_mass', 'bleed_mass')}
                for method, values in means.items():
                    delta = values['edge_mae'] - means['a6_area']['edge_mae']
                    samples = np.random.default_rng(20260808).choice(delta, (4000, len(seeds)))
                    lo, hi = np.quantile(samples.mean(1), [.025, .975])
                    metrics = {k: np.nanmean(v) if np.isfinite(v).any() else ''
                               for k, v in values.items()}
                    summary.append(dict(dataset=dataset, obs=obs, condition=cond, method=method,
                                        n=len(seeds), **metrics, delta=delta.mean(), lo=lo, hi=hi,
                                        wins=sum(delta < -1e-7), losses=sum(delta > 1e-7),
                                        worst=delta.max()))
    return summary


def write(f, rows):
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    raw = RESULT / 'quality.csv.gz'
    if args.summarize:
        with gzip.open(raw, 'rt') as f:
            rows = list(csv.DictReader(f))
    else:
        seeds = [*range(9000, 9032), *range(10000, 10032)]
        with ProcessPoolExecutor(args.jobs, mp_context=get_context('spawn'),
                                 initializer=initialize) as pool:
            rows = [r for batch in pool.map(run_scene, seeds) for r in batch]
        with gzip.open(raw, 'wt') as f:
            write(f, rows)
    with (RESULT / 'summary.csv').open('w') as f:
        write(f, summarize(rows))
