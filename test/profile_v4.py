"""Summarize Nsight Systems SQLite exports for full CUDA v4 runs.

Use nsys profile --trace=cuda followed by nsys export -t sqlite.
Count fused outputs for TRecon and spatial transfers for Recon. The trace
includes warmup and drain, unlike the benchmark's steady-state window.
"""
import csv
import math
from pathlib import Path
import re
import sqlite3
import statistics
import sys


def summarize(path, writer):
    events = {}
    intervals = []

    def add(kind, name, start, end, size=0, registers='', local=''):
        key = (kind, name, registers, local)
        times = events.setdefault(key, [])
        times.append((end - start, size))
        if kind != 'api':
            intervals.append((start, end))

    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        frames = fused = 0
        for start, end, name, registers, local in db.execute("""
                SELECT start, end, value, registersPerThread, localMemoryPerThread
                FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON demangledName=id ORDER BY start"""):
            name = name.split('lgcr::<unnamed>::', 1)[-1]
            name = name.removeprefix('void ').removeprefix('lgcr::')
            name = name.replace('(bool)0', 'false').replace('(bool)1', 'true').replace('(int)', '').split('(')[0]
            if name in ('transfer', 'transferBeforeBM'):
                frames += 1
            if name.startswith('temporal_fusion::fuse<'):
                fused += 1
            add('kernel', name, start, end, 0, registers, local)
        frames = fused or frames
        for start, end, kind, size in db.execute("""
                SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY"""):
            direction = {1: 'H2D', 2: 'D2H', 8: 'D2D'}.get(kind, str(kind))
            add('copy', direction + ('-model' if kind == 2 and size == 12 else ''), start, end, size)
        for start, end, size in db.execute('SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMSET'):
            add('fill', 'memset', start, end, size)
        for start, end, name in db.execute("""
                SELECT start, end, value FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id"""):
            add('api', re.sub(r'_v\d+$', '', name), start, end)
    if not frames:
        raise ValueError(f'{path} has no v4 transfer kernels')
    busy = last = 0
    for start, end in sorted(intervals):
        busy += max(0, end - max(last, start))
        last = max(last, end)
    for (kind, name, registers, local), samples in events.items():
        ts = sorted(t / 1000 for t, _ in samples)
        writer.writerow([path.stem, frames, kind, name, len(ts), round(sum(ts) / frames, 3),
                         round(statistics.median(ts), 3), round(ts[math.ceil(.95*len(ts))-1], 3),
                         sum(size for _, size in samples), registers, local])
    # Overlapping streams, copies and kernels count once in this row.
    writer.writerow([path.stem, frames, 'union', 'CUDA activities', '', round(busy / frames / 1000, 3),
                     '', '', '', '', ''])


if __name__ == '__main__':
    output = csv.writer(sys.stdout, lineterminator='\n')
    output.writerow(['run', 'frames', 'kind', 'name', 'calls', 'us_per_frame', 'median_us_per_call',
                     'p95_us_per_call', 'total_bytes', 'registers_per_thread', 'local_bytes_per_thread'])
    for arg in sys.argv[1:]:
        summarize(Path(arg), output)
