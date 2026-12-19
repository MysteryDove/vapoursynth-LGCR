r"""Compile LGCR SPIR-V offline with Mesa RADV and the amdgpu drm-shim on Linux.

    python3 test/vulkan_resources.py build-vk/*.spv --shim /path/to/libamdgpu_noop_drm_shim.so \
        --csv amd.csv --check

Build the shim from the matching Mesa release with -Dtools=drm-shim.
Requires Vulkan 1.3 headers, the Vulkan loader and a C++17 compiler. Only the
AMD null device is targeted. The probe creates pipelines without dispatching.
Use --wave 0 32 to compare the driver default with explicit wave32. The
occupancy column bounds resident waves. ACO estimates busy cycles for 64
invocations. Use actual hardware timings to validate performance changes.
With --isa DIR, also count private scratch loads and stores in the final ISA.
This requires a Mesa build with AMD disassembly support.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile


TARGETS = ('navi21', 'navi31', 'navi33', 'gfx1201')
EXTRA_TARGETS = ('navi10', 'vangogh', 'rembrandt', 'phoenix', 'strix1')
# Match the two specialization IDs in the plugin. The native storage path
# distinguishes byte, word and float samples. Zero uses the runtime branch.
NATIVE = {'unpack', 'pack', 'bp_update', 'motion', 'fusion'}
MODES = {'motion': (-1, 6), 'fusion': (0, 1)}
COUNTERS = {
    'wave': 'wave', 'vgprs': 'VGPRs', 'sgprs': 'SGPRs',
    'spilled_vgprs': 'Spilled VGPRs', 'spilled_sgprs': 'Spilled SGPRs',
    'scratch_bytes_per_wave': 'Scratch size', 'lds_bytes': 'LDS size',
    'code_bytes': 'Code size', 'instructions': 'Instructions',
    'pre_sched_vgprs': 'Pre-Sched VGPRs', 'pre_sched_sgprs': 'Pre-Sched SGPRs',
    'vmem': 'VMEM', 'smem': 'SMEM', 'valu': 'VALU', 'salu': 'SALU',
    'vopd': 'VOPD', 'vmem_clauses': 'VMEM Clause', 'branches': 'Branches',
    # Mesa 26.x ACO normalizes inverse throughput to wave64 on both widths.
    'aco_latency_cycles': 'Latency', 'aco_busy_cycles_per_64': 'Inverse Throughput',
}


def inspect(exe, args, gpu, shader, wave, bits, mode):
    env = dict(os.environ, VK_DRIVER_FILES=str(args.icd.resolve()),
               VK_LOADER_LAYERS_DISABLE='~implicit~', LD_PRELOAD=str(args.shim.resolve()),
               AMDGPU_GPU_ID=gpu, MESA_SHADER_CACHE_DISABLE='true')
    for key in ('RADV_DEBUG', 'RADV_PERFTEST', 'RADV_FORCE_FAMILY', 'VK_INSTANCE_LAYERS'):
        env.pop(key, None)
    if args.isa:
        env['RADV_DEBUG'] = 'shaders'
    run = subprocess.run([exe, shader, str(wave), str(bits), str(mode)],
                         text=True, capture_output=True, env=env)
    if run.returncode:
        raise RuntimeError(f'{gpu} {shader} wave={wave} bits={bits} mode={mode}: {run.stderr}')
    stats = dict(line.split('=', 1) for line in run.stdout.splitlines())
    if f'RADV {gpu.upper()}' not in stats['device']:
        raise RuntimeError(f"Expected {gpu}, got {stats['device']}")
    # Missing counters invalidate the audit.
    row = dict(gpu=gpu, driver=stats['driver'], shader=shader.name,
               sha256=hashlib.sha256(shader.read_bytes()).hexdigest(),
               bits=bits, mode=mode, requested_wave=wave)
    row.update({key: int(stats[name]) for key, name in COUNTERS.items()})
    if wave and wave != row['wave']:
        raise RuntimeError(f"Requested wave{wave}, got wave{row['wave']}")
    # Mesa 26.x radv_get_max_waves returns wave32 equivalents on RDNA.
    # Normalize to actual subgroups before dividing by hardware slots.
    row['waves_per_simd'] = int(stats['Subgroups per SIMD']) * 32 // row['wave']
    row['slots'] = int(stats['slots'])
    row['occupancy_pct'] = round(100 * row['waves_per_simd'] / row['slots'], 2)
    if args.isa:
        name = f'{gpu}-{shader.name}-w{wave}-b{bits}-m{mode}.txt'
        (args.isa / name).write_text(run.stderr)
        # RADV also prints pre-assembly IR with similar instruction names.
        assembly = run.stderr.partition('\ndisasm:\n')[2]
        if 's_endpgm' not in assembly:
            raise RuntimeError(f'No AMD disassembly in {name}. Check Mesa disassembler support.')
        for op in ('load', 'store'):
            row[f'isa_scratch_{op}s'] = len(re.findall(rf'^\s*scratch_{op}_', assembly, re.M))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shaders', nargs='+', type=Path)
    ap.add_argument('--shim', required=True, type=Path)
    ap.add_argument('--icd', default=Path('/usr/share/vulkan/icd.d/radeon_icd.json'), type=Path)
    ap.add_argument('--include', type=Path, help='Vulkan headers, defaults to VULKAN_SDK/include or system')
    ap.add_argument('--csv', required=True, type=Path)
    ap.add_argument('--isa', type=Path, help='directory for per-pipeline RADV IR and assembly dumps')
    ap.add_argument('--gpu', nargs='+', default=TARGETS, metavar='GPU', choices=TARGETS + EXTRA_TARGETS,
                    help='defaults to ' + ', '.join(TARGETS) + '. Also accepts ' + ', '.join(EXTRA_TARGETS))
    ap.add_argument('--wave', type=int, nargs='+', choices=(0, 32, 64), default=[0])
    ap.add_argument('--bits', type=int, nargs='+', choices=(0, 8, 16, 32), default=[8, 16, 32])
    ap.add_argument('--check', action='store_true', help='fail on any spill or private scratch allocation')
    args = ap.parse_args()
    if not args.shim.is_file() or not args.icd.is_file():
        ap.error('Both the amdgpu drm-shim and RADV ICD manifest are required')
    if args.isa:
        args.isa.mkdir(parents=True, exist_ok=True)
    if not args.include and 'VULKAN_SDK' in os.environ:
        args.include = Path(os.environ['VULKAN_SDK']) / 'include'
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        exe = Path(directory) / 'inspect'
        include = ['-I', args.include] if args.include else []
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', *include,
                        Path(__file__).with_suffix('.cpp'), '-l:libvulkan.so.1', '-o', exe], check=True)
        for shader in sorted(args.shaders):
            name = shader.stem.removesuffix('.comp')
            for bits in args.bits if name in NATIVE else (0,):
                for mode in MODES.get(name, (-1,)):
                    for gpu in args.gpu:
                        for wave in args.wave:
                            rows.append(inspect(exe, args, gpu, shader, wave, bits, mode))
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    bad = [r for r in rows if r['spilled_vgprs'] or r['spilled_sgprs'] or r['scratch_bytes_per_wave']
           or r.get('isa_scratch_loads') or r.get('isa_scratch_stores')]
    print(f'{len(rows)} pipelines, {len(bad)} with spills or scratch')
    if bad:
        print('Affected shaders:', ', '.join(sorted({r['shader'] for r in bad})))
    if bad and args.check:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
