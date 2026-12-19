"""Six-location sensitivity study. Legacy BP reproduced as a 2x2 block correction."""
import csv

import numpy as np

from evaluation.common import SITING, degrade_scene, make_scene, measure_scene
from evaluation.run import CORE, ROOT, RESULTS, frame_uv, make_420_clip


def run():
    CORE.num_threads = 1
    CORE.std.LoadPlugin(str(ROOT / 'liblgcr.so'))
    for seed in range(9000, 9032):
        scene = make_scene(seed, 'algo7')
        for loc in SITING:
            y, u, v = degrade_scene(scene, 'area', loc)
            src = make_420_clip(y, u, v, loc)

            def recon(bp):
                return np.stack(frame_uv(CORE.lgcr.Recon(src, algo=6, taps=4, sparse=0, bp=bp)))

            base = recon(0.)
            h, w = u.shape
            residual = np.stack([u, v]) - base.reshape(2, h, 2, w, 2).mean((2, 4))
            correction = residual.repeat(2, 1).repeat(2, 2)
            for name, uv in [('off', base), ('legacy025', base + .25*correction),
                             ('sited025', recon(.25)), ('legacy1', base + correction),
                             ('sited1', recon(1.))]:
                metrics = measure_scene(scene, *uv)
                yield dict(seed=seed, loc=loc, method=name, **metrics)


if __name__ == '__main__':
    rows = list(run())
    target = RESULTS / 'algo7'
    target.mkdir(exist_ok=True)
    with (target / 'bp.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for loc in SITING:
        for method in ('off', 'legacy025', 'sited025', 'legacy1', 'sited1'):
            data = [r for r in rows if r['loc'] == loc and r['method'] == method]
            print(loc, method, *(round(float(np.nanmean([r[k] for r in data])), 6)
                                 for k in ('edge_mae', 'phase_abs_px', 'alias_px', 'ringing_mass')))
