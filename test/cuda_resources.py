"""Compile LGCR CUDA kernels offline and report registers, spills and occupancy.

Example (requires nvcc, cuobjdump, c++filt):
    python3 test/cuda_resources.py --work /tmp/lgcr-resources --csv resources.csv

Pass --ncu-python /path/to/nsight-compute/extras/python to include theoretical
occupancy. No GPU is needed. The block sizes must match the source launch sites.
Targets missing from the Nsight Compute occupancy model keep their measured
compiler and SASS statistics, with the occupancy fields left blank.
"""
import argparse
import csv
import gzip
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path


THREADS = {
    'selectCells': 128, 'candidates': 224, 'scores': 32, 'quality': 128,
    'lobes': 256, 'band': 128, 'decide': 128, 'pack': 256, 'unpack': 256,
    'markTiles': 32, 'reduceGuideTile': 256, 'guidePair': 256, 'splineTile': 256,
    'smoothDetail': 256, 'tensor': 256, 'dilateMask': 256, 'dilate': 256,
    'markFringe': 256, 'finishFringe': 128,
    'transferBeforeBM': 256, 'refineAfterBM': 256, 'bm::gather': 128,
    'mutual': 256, 'regress': 128, 'transfer': 256, 'boundsGrid': 256,
    'residual': 128, 'update': 128,
    'temporal_fusion::fuse': 256, 'temporal_motion::search': 192,
}


def compile_arch(source, work, sm, nvcc, dump):
    cubin = work / f'{sm}.cubin'
    # Match the production optimizer. Generate actual SASS for the target.
    cmd = [nvcc, f'-arch=sm_{sm}', '-O3', '-std=c++17', '--expt-relaxed-constexpr',
           '-Xcompiler=-fPIC', '-Xptxas=-v,-warn-spills', '-cubin',
           str(source / 'cuda_bp.cu'), '-o', str(cubin)]
    with (work / f'{sm}.out').open('wb') as log:
        subprocess.run(cmd, stderr=subprocess.STDOUT, stdout=log, check=True)
    with (work / f'{sm}.sass.gz').open('wb') as f:
        data = subprocess.check_output([dump, '--dump-sass', str(cubin)])
        f.write(gzip.compress(data, compresslevel=1, mtime=0))
    return dict(sm=sm, command=cmd, cubin_sha256=hashlib.sha256(cubin.read_bytes()).hexdigest())


def parse_cubin(work, sm):
    text = (work / f'{sm}.out').read_text()
    with gzip.open(work / f'{sm}.sass.gz', 'rt') as f:
        sections = re.split(r'Function\s*:\s*(\S+)', f.read())[1:]
    code = dict(zip(sections[::2], sections[1::2]))
    parts = re.split(r"Compiling entry function '([^']+)'", text)[1:]
    if not parts:
        raise ValueError(f'No ptxas entry points in {work}/{sm}.out')
    symbols = parts[::2]
    demangled = subprocess.check_output(['c++filt', *symbols], text=True).splitlines()
    if len(demangled) != len(symbols):
        raise ValueError(f'Incomplete symbol list for sm_{sm}')
    for name, symbol, body in zip(demangled, symbols, parts[1::2]):
        # Fail on unknown formats rather than interpreting missing stats as zero.
        name = name.replace('lgcr::(anonymous namespace)::', '').removeprefix('void ')
        name = name.removeprefix('lgcr::').removeprefix('blind::').split('(')[0]
        stack, stores, loads = map(int, re.search(
            r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads', body).groups())
        regs = int(re.search(r'Used (\d+) registers', body).group(1))
        smem = re.search(r'(\d+) bytes smem', body)
        barriers = re.search(r'used (\d+) barriers', body)
        sass = code[symbol]
        # Model the default radius 6 for tiled search and the untiled
        # launch size for radii above 32. Include dynamic tile storage.
        threads = THREADS[name.split('<')[0]]
        shared = 0
        if name.startswith('temporal_motion::search<'):
            if name.endswith(', true, true>'):
                threads = 96
                shared = (32 + 7) * (16 + 2 * 6) * 4
            elif ', true,' in name or name.endswith(', true>'):
                shared = (33 + 2 * 6) * (16 + 2 * 6) * 4
            else:
                threads = 256
        yield dict(sm=sm, kernel=name, threads=threads, dynamic_shared_bytes=shared,
                   registers=regs, stack_bytes=stack, spill_stores_bytes=stores,
                   spill_loads_bytes=loads, static_shared_bytes=int(smem.group(1)) if smem else 0,
                   barriers=int(barriers.group(1)) if barriers else None,
                   sass_ldl=len(re.findall(r'\bLDL\b', sass)), sass_stl=len(re.findall(r'\bSTL\b', sass)))


def add_occupancy(row, occ):
    cc = divmod(row['sm'], 10)
    dev = occ.get_gpu_data(*cc)
    calc = occ.OccupancyCalculator(*cc)
    # The NVIDIA calculator adds driver-reserved shared memory itself.
    p = occ.OccupancyParameters(shared_mem_size=dev['smem_per_sm'],
                                threads_per_block=row['threads'],
                                registers_per_thread=row['registers'],
                                shared_mem_per_block=row['static_shared_bytes'] + row['dynamic_shared_bytes'],
                                num_block_barriers=row['barriers'] if row['barriers'] is not None else 1)
    report = calc.get_resource_utilization(p)
    blocks = report['allocated_blocks']
    warps = blocks * ((row['threads'] + 31) // 32)
    assert abs(100 * warps / dev['max_warps_per_sm'] - report['sm_occupancy']) < .01
    row.update(max_warps=dev['max_warps_per_sm'], resident_blocks=blocks, resident_warps=warps,
               theoretical_pct=round(report['sm_occupancy'], 2),
               limit='|'.join(l.name.lower() for l in calc.get_occupancy_limiters(p)))
    for count in range(row['registers'] - 1, 0, -1):
        p.registers_per_thread = count
        if calc.get_sm_occupancy(p) > report['sm_occupancy'] + .01:
            row['next_register_target'] = count
            break
    else:
        row['next_register_target'] = ''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1] / 'src')
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--sm', type=int, nargs='+', default=[75, 80, 86, 89, 100, 120])
    ap.add_argument('--nvcc', default='nvcc')
    ap.add_argument('--cuobjdump', default='cuobjdump')
    ap.add_argument('--ncu-python', type=Path)
    ap.add_argument('--parse-only', action='store_true', help='read saved .out and .sass.gz pairs')
    ap.add_argument('--threads', action='append', default=[], metavar='KERNEL=N',
                    help='override a launch size for a comparison build')
    ap.add_argument('--check', action='store_true', help='fail on stack, spill, LDL or STL')
    args = ap.parse_args()
    for item in args.threads:
        name, n = item.split('=')
        THREADS[name] = int(n)
    if args.ncu_python:
        sys.path.insert(0, str(args.ncu_python))
        occ = importlib.import_module('ncu_occupancy')
    args.work.mkdir(parents=True, exist_ok=True)
    if not args.parse_only:
        sources = ('cuda_bp.cu', 'cuda_bp.h', 'gpu_tables.h', 'cuda_v4.cuh', 'cuda_v4.h',
                   'cuda_temporal.h', 'cuda_motion.cuh', 'cuda_fusion.cuh',
                   'cuda_bm.cuh', 'fringe_common.h', 'fringe_direction.h', 'fringe_field.h',
                   'fringe_residual.h', 'cuda_moments.cuh',
                   'cuda_estimate.cuh', 'degradation.h', 'fit.h', 'bp_gain.h')
        manifest = {
            'nvcc': subprocess.check_output([args.nvcc, '--version'], text=True).strip(),
            'cuobjdump': subprocess.check_output([args.cuobjdump, '--version'], text=True).strip(),
            'sources_sha256': {
                f: hashlib.sha256((args.source / f).read_bytes()).hexdigest()
                for f in sources if (args.source / f).is_file()
            },
            'targets': [],
        }
    rows = []
    for sm in args.sm:
        if not args.parse_only:
            manifest['targets'].append(compile_arch(args.source, args.work, sm, args.nvcc, args.cuobjdump))
        supported = bool(args.ncu_python)
        if supported:
            try:
                occ.get_gpu_data(*divmod(sm, 10))
            except ValueError as error:
                if 'Unknown compute capability' not in str(error):
                    raise
                print(f'No Nsight Compute occupancy model for sm_{sm}', file=sys.stderr)
                supported = False
        for row in parse_cubin(args.work, sm):
            if supported:
                add_occupancy(row, occ)
            elif args.ncu_python:
                row.update(max_warps=None, resident_blocks=None, resident_warps=None,
                           theoretical_pct=None, limit=None, next_register_target=None)
            rows.append(row)
    if not args.parse_only:
        (args.work / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with args.csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if any(r[k] for k in ('stack_bytes', 'spill_stores_bytes',
                                                 'spill_loads_bytes', 'sass_ldl', 'sass_stl'))]
    print(f'{len(rows)} entries, {len(bad)} with a stack, spills or local memory instructions')
    if args.check and bad:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
