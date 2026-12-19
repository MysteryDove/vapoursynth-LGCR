"""Blind kernel and back-projection ablation on held-out scenes and the previous soft set."""
import argparse
import csv
import gzip
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from evaluation.algo7_study import codec, initialize, mixed, write
from evaluation.common import downsample_plane, make_scene, profile_metrics
from evaluation.run import CORE, make_420_clip

RESULT = Path(__file__).parent / 'results' / 'algo7_blind'
SEEDS = {
    'dev': [*range(9000, 9032), *range(10000, 10064)],
    'prior': [*range(10401, 10528, 2)],
    'test': [*range(9800, 9864), *range(11400, 11528)],
}
METHODS = {
    'off': dict(bp=0),
    'v2_area': dict(bpkernel='area'),
    'lanczos': dict(bpkernel='lanczos'),
    'triangle': dict(bpkernel='triangle'),
    'mix': dict(bpkernel='mix'),
    'hard': dict(bpkernel='hard'),
    'blind': dict(bpkernel='auto'),
    'blind_fixed': dict(bpkernel='auto', abp=0),
    'blind25': dict(bpkernel='auto', bp=.25),
    'blind100': dict(bpkernel='auto', bp=1.),
    'blind_sparse': dict(bpkernel='auto', sparse=1),
    'fit': dict(bpkernel='fit'),
}
METRICS = ('edge_mae', 'p99', 'mae', 'alias_px', 'ringing_mass', 'bleed_mass', 'phase_abs_px',
           'area_w', 'lanczos_w', 'triangle_w', 'confidence')


def evaluate(task, methods=METHODS, observations=None):
    split, seed = task
    single = seed < 10000
    yy, xx = np.indices((96,96))
    interior = (xx >= 6) & (xx < 90) & (yy >= 6) & (yy < 90)
    if single:
        scene = make_scene(seed, 'blind')
        y, u, v = scene.y, scene.u, scene.v
        cond = scene.condition
        mask = interior & (abs(xx-scene.edge_x[:, None]) <= 4)
    else:
        y, u, v = mixed(seed)
        cond = 'soft' if seed%2 else 'sharp'
        mag = np.sqrt(sum(a*a for c in (u,v) for a in np.gradient(c)))
        mask = interior & maximum_filter(mag > .03, 7)
    rows = []
    for obs in observations or (('clean',) if split == 'prior' else ('clean', 'qp22', 'qp34', 'texture')):
        kernels = ['area','lanczos']
        if obs == 'clean' and split != 'prior':
            kernels += ['triangle','bicubic']
        guide = y
        if obs == 'texture':
            guide = np.clip(y + .045*np.cos(2*np.pi*(xx/3 + yy/7)), 0, 1).astype('f')
        cases = [(k, loc) for k in kernels for loc in ('left', 'center')]
        frames = [(guide, downsample_plane(u,k,loc), downsample_plane(v,k,loc))
                  for k,loc in cases]
        if obs.startswith('qp'):
            frames = codec(frames, int(obs[2:]))
        for (k,loc), frame in zip(cases, frames):
            src = make_420_clip(*frame, loc)
            for method, kw in methods.items():
                opts = dict(algo=7, kernel='lanczos', taps=4, sparse=0, bp=.5, bpkernel='area')
                opts.update(kw)
                f = CORE.lgcr.Recon(src, **opts).get_frame(0)
                ou, ov = np.asarray(f[1]), np.asarray(f[2])
                err = .5*(abs(ou-u)+abs(ov-v))
                profile = profile_metrics(scene, ou, ov) if single else {}
                l = f.props.get('_LGCR_bp_lanczos', 0.)
                t = f.props.get('_LGCR_bp_triangle', 0.)
                gain = f.props.get('_LGCR_bp_confidence', float(opts['bp'] > 0))
                rows.append(dict(seed=seed, family='single' if single else 'mixed',
                                 condition=cond, obs=obs, kernel=k, loc=loc, method=method,
                                 edge_mae=err[mask].mean(), p99=np.quantile(err[mask],.99),
                                 mae=err[interior].mean(),
                                 **{key: profile.get(key,np.nan) for key in METRICS[3:7]},
                                 area_w=1-l-t, lanczos_w=l, triangle_w=t, confidence=gain))
    return rows


def summarize(rows, controls=('off','v2_area')):
    # First average paired sitings within a seed. Never count pixels or
    # variants of a single source as independent trials.
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        vals = [float(r[key]) for key in METRICS]
        for cond in [r['condition'], 'all']:
            key = (r['family'],cond,r['obs'],r['kernel'])
            groups[key][r['method']][int(r['seed'])].append(vals)
    for (family,cond,obs,k), group in groups.items():
        seeds = sorted(group['off'])
        n = len(seeds)
        idx = np.random.default_rng(731).integers(n, size=(4000,n))
        means = {m: np.mean([d[s] for s in seeds], axis=1) for m,d in group.items()}
        for m, values in means.items():
            stats = {}
            for control in controls:
                delta = values[:,0] - means[control][:,0]
                lo, hi = np.quantile(delta[idx].mean(axis=1), [.025,.975])
                for name, v in dict(delta=delta.mean(), lo=lo, hi=hi, worst=delta.max(),
                                    wins=(delta < -1e-7).sum(), losses=(delta > 1e-7).sum()).items():
                    stats[name+'_'+control] = v
            avg = {name: (np.nanmean(v) if np.isfinite(v).any() else '')
                   for name,v in zip(METRICS,values.T)}
            yield dict(family=family, condition=cond, obs=obs, kernel=k, method=m,
                       n=n, **avg, **stats)


def profiles(rows, methods=METHODS, baseline='v2_area'):
    """Resample scenes after averaging all four filters and both sitings."""
    clean = [r for r in rows if r['family'] == 'single' and r['obs'] == 'clean']
    for metric in ('edge_mae', 'alias_px', 'ringing_mass', 'bleed_mass'):
        grouped = defaultdict(lambda: defaultdict(list))
        for row in clean:
            value = float(row[metric])
            if np.isfinite(value):
                grouped[row['seed']][row['method']].append(value)
        means = {m: np.array([np.mean(d[m]) for d in grouped.values()]) for m in methods}
        n = len(grouped)
        indices = np.random.default_rng(731).integers(n, size=(4000,n))
        for method, values in means.items():
            delta = values - means[baseline]
            lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            yield dict(metric=metric, method=method, n=n, mean=values.mean(),
                       **{'delta_'+('v2' if baseline == 'v2_area' else baseline):delta.mean()}, lo=lo, hi=hi)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=SEEDS)
    p.add_argument('--jobs', type=int, default=8)
    p.add_argument('--summarize', action='store_true')
    args = p.parse_args()
    RESULT.mkdir(exist_ok=True)
    for split in [args.split] if args.split else SEEDS:
        raw = RESULT / (split+'.csv.gz')
        if args.summarize:
            with gzip.open(raw, 'rt') as f:
                rows = list(csv.DictReader(f))
        else:
            with ProcessPoolExecutor(args.jobs, mp_context=get_context('spawn'),
                                     initializer=initialize) as pool:
                tasks = [(split, seed) for seed in SEEDS[split]]
                rows = [r for batch in pool.map(evaluate,tasks) for r in batch]
            with gzip.open(raw, 'wt') as f:
                write(f, rows)
        with (RESULT / (split+'-summary.csv')).open('w') as f:
            write(f, list(summarize(rows)))
        if split == 'test':
            with (RESULT / 'test-profiles.csv').open('w') as f:
                write(f, list(profiles(rows)))
        print(split, len(rows), flush=True)
