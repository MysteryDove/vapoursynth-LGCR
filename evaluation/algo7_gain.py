"""Gain ablations and chroma upsampling benchmark on shared v3 scene definitions."""
import argparse
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from evaluation.algo7_blind import evaluate, profiles, summarize
from evaluation.algo7_study import initialize, write

RESULT = Path(__file__).parent / 'results' / 'algo7_gain'
SEEDS = {
    'dev': [*range(9000,9032), *range(10000,10064)],
    'prior': [*range(11400,11528)],
    'test': [*range(9900,9964), *range(12000,12128)],
}
V4 = dict(bpkernel='adaptive', bp=1.)
KERNELS = {
    'bilinear': dict(kernel='bilinear'), 'bicubic': dict(kernel='bicubic'),
    'spline16': dict(kernel='spline16'), 'spline36': dict(kernel='spline36'),
    'lanczos2': dict(taps=2), 'lanczos3': dict(taps=3),
    'jinc3': dict(kernel='jinc', taps=3), 'jinc4': dict(kernel='jinc', taps=4),
}
ABLATIONS = {
    'off': dict(bp=0), 'v2_area': dict(bpkernel='area'),
    'v3_half': dict(bpkernel='auto'), 'v3': dict(bpkernel='auto', bp=1.),
    'frame': dict(**V4,bpsoft=0,bplocal=0,bpbleed=0),
    'frame_soft': dict(**V4,bplocal=0,bpbleed=0),
    'no_frame': dict(**V4,bpframe=0), 'no_soft': dict(**V4,bpsoft=0),
    'no_local': dict(**V4,bplocal=0), 'no_bleed': dict(**V4,bpbleed=0),
    'v4': V4, 'v4_sparse': dict(**V4,sparse=1),
}
METHODS = {**ABLATIONS, 'plain': dict(algo=2,strength=0,bp=0),
           **{f'algo{i}':dict(algo=i,bp=0) for i in (2,4,6)},
           **{k:dict(**V4,**v) for k,v in KERNELS.items()}}


def measure(task):
    split, _ = task
    methods = METHODS if split == 'test' else ABLATIONS
    obs = ('clean','qp22','qp34') if split == 'prior' else ('clean','qp22','qp28','qp34','qp40','texture')
    return evaluate(task, methods, obs)


def rankings(rows):
    """Average input variants per mixed scene before pairing the reconstruction kernels."""
    from collections import defaultdict
    import numpy as np

    groups = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in rows:
        if r['family']=='mixed':
            for cond in (r['condition'],'all'):
                groups[r['obs'],cond][r['method']][r['seed']].append(float(r['edge_mae']))
    for (obs,cond),variants in groups.items():
        seeds = list(variants['v3'])
        idx = np.random.default_rng(731).integers(len(seeds),size=(4000,len(seeds)))
        score = {k:np.array([np.mean(v[i]) for i in seeds]) for k,v in variants.items()}
        for method,values in score.items():
            delta = values-score['v3']
            lo,hi = np.quantile(delta[idx].mean(axis=1),[.025,.975])
            yield dict(obs=obs,condition=cond,method=method,n=len(seeds),edge_mae=values.mean(),
                       delta_v3=delta.mean(),lo=lo,hi=hi)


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
                rows = [r for batch in pool.map(measure,tasks) for r in batch]
            with gzip.open(raw, 'wt') as f:
                write(f, rows)
        with (RESULT / (split+'-summary.csv')).open('w') as f:
            write(f, list(summarize(rows, ('off','v3'))))
        if split != 'prior':
            with (RESULT / (split+'-profiles.csv')).open('w') as f:
                write(f, list(profiles(rows,METHODS if split == 'test' else ABLATIONS,'v3')))
        if split == 'test':
            with (RESULT / 'test-ranking.csv').open('w') as f:
                write(f,list(rankings(rows)))
        print(split, len(rows), flush=True)
