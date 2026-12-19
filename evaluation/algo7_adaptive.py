"""Paired V1/V2 ablation. Split by seed, keeping all variants of a scene together."""
import argparse
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from evaluation.algo7_study import RESULT as V1, initialize, run_scene, summarize, write

RESULT = V1.parent / 'algo7_adaptive'
METHODS = {
    'a6': dict(algo=6),
    'a6_area': dict(algo=6, area=1),
    'v1': dict(algo=7, fallback=0),
    'v2': dict(algo=7),
    'a6_fixed': dict(algo=6, bp=.25),
    'a6_area_fixed': dict(algo=6, area=1, bp=.25),
    'a6_area_adaptive': dict(algo=6, area=1, bp=.25, abp=1),
    'v1_fixed': dict(algo=7, fallback=0, bp=.25, abp=0),
    'v1_adaptive': dict(algo=7, fallback=0, bp=.25),
    'v2_fixed': dict(algo=7, bp=.25, abp=0),
    'v2_fixed125': dict(algo=7, bp=.125, abp=0),
    'v2_fixed50': dict(algo=7, bp=.50, abp=0),
    'v2_fixed100': dict(algo=7, bp=1, abp=0),
    'v2_adaptive': dict(algo=7, bp=.25),
    'v2_adaptive50': dict(algo=7, bp=.50),
    'v2_adaptive100': dict(algo=7, bp=1),
    'v2_sparse': dict(algo=7, sparse=1),
    'v2_sparse_adaptive': dict(algo=7, sparse=1, bp=.25),
}
SEEDS = {
    'dev': [*range(9000, 9032), *range(10000, 10032)],
    'holdout': [*range(9400, 9464), *range(10400, 10528)],
}


def evaluate(seed):
    return run_scene(seed, methods=METHODS, include_wada=False)


def paired(rows):
    groups = {}
    for row in rows:
        if row['obs'] != 'clean':
            continue
        for condition in ('all', row['condition']):
            group = groups.setdefault((row['dataset'], condition), {})
            group.setdefault(row['method'], {}).setdefault(row['seed'], []).append(float(row['edge_mae']))
    pairs = [('v1', 'a6_area'), ('v2', 'a6_area'), ('v2', 'v1'),
             ('v2_adaptive', 'v2_fixed'), ('v2_adaptive', 'v1_adaptive'),
             ('v2_adaptive', 'a6_area_adaptive'), ('v2_adaptive', 'a6_area'),
             ('v2_adaptive50', 'a6_area'), ('v2_adaptive50', 'a6_fixed')]
    pairs += [('v2_adaptive50', 'v2_fixed50'), ('v2_adaptive', 'v2_fixed125')]
    for (dataset, cond), group in groups.items():
        for method, control in pairs:
            delta = np.array([np.mean(values)-np.mean(group[control][seed])
                              for seed, values in group[method].items()])
            samples = np.random.default_rng(391).choice(delta, (4000, len(delta)))
            lo, hi = np.quantile(samples.mean(1), [.025, .975])
            yield dict(dataset=dataset, condition=cond, method=method, control=control,
                       n=len(delta), delta=delta.mean(), lo=lo, hi=hi,
                       wins=sum(delta < -1e-7), losses=sum(delta > 1e-7), worst=delta.max())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--split', choices=SEEDS)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    RESULT.mkdir(exist_ok=True)
    for split in [args.split] if args.split else SEEDS:
        raw = RESULT / (split+'.csv.gz')
        if args.summarize:
            with gzip.open(raw, 'rt') as f:
                rows = list(csv.DictReader(f))
        else:
            with ProcessPoolExecutor(args.jobs, mp_context=get_context('spawn'),
                                     initializer=initialize) as pool:
                rows = [r for batch in pool.map(evaluate, SEEDS[split]) for r in batch]
            with gzip.open(raw, 'wt') as f:
                write(f, rows)
        print(split, len(rows), flush=True)
        with (RESULT / (split+'-summary.csv')).open('w') as f:
            write(f, summarize(rows, METHODS, False))
        with (RESULT / (split+'-paired.csv')).open('w') as f:
            write(f, list(paired(rows)))
