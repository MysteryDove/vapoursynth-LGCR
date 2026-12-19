project(
    'lgcr',
    'cpp',
    version: '2.1',
    meson_version: '>=1.2.0',
    default_options: [
        'cpp_std=c++17',
        'buildtype=release',
        'b_ndebug=if-release',
        'warning_level=2',
    ],
)

cpp = meson.get_compiler('cpp')
cpu = host_machine.cpu_family()
simd = get_option('simd')
if simd == 'auto'
    simd = cpu == 'x86_64' ? 'avx2' : 'scalar'
    if cpu == 'aarch64'
        simd = 'neon'
    endif
endif
if (simd == 'avx2' and cpu != 'x86_64') or (simd == 'neon' and cpu != 'aarch64')
    error('Incompatible SIMD target for ' + cpu)
endif
simd_args = ['-DLGCR_SIMD=' + (simd == 'scalar' ? '0' : '1')]
deps = []
if simd != 'scalar'
    hwy = dependency(
        'libhwy',
        version: '>=1.3.0',
        required: false,
        allow_fallback: false,
    )
    if hwy.found()
        deps += hwy.partial_dependency(compile_args: true, includes: true)
    else
        deps += subproject('highway').get_variable('hwy_headers')
    endif
    if simd == 'avx2'
        if cpp.get_argument_syntax() == 'msvc'
            simd_args += ['/arch:AVX2']
        else
            simd_args += [
                '-mavx2',
                '-mfma',
                '-mbmi',
                '-mbmi2',
                '-mf16c',
                '-DHWY_DISABLE_PCLMUL_AES',
            ]
        endif
    endif
endif
vsdir = get_option('vsinclude')
if vsdir == ''
    vs = dependency('vapoursynth', required: false)
    if vs.found()
        vsheaders = vs.partial_dependency(includes: true, compile_args: true)
    else
        pyvs = find_program('python3', native: true)
        vsdir = run_command(
            pyvs,
            '-c',
            'import pathlib,vapoursynth; print(pathlib.Path(vapoursynth.__file__).parent / "include")',
            check: true,
        ).stdout().strip()
    endif
endif
if vsdir != ''
    vsheaders = declare_dependency(
        include_directories: include_directories(vsdir),
    )
endif
includes = include_directories('src')
src = files(
    'src/pipeline.cpp',
    'src/cuda_backend.cpp',
    'src/cuda_v4.cpp',
    'src/workspace.cpp',
    'src/maps.cpp',
    'src/kernels.cpp',
    'src/recon.cpp',
    'src/algos.cpp',
    'src/algo7.cpp',
    'src/degradation.cpp',
    'src/bm.cpp',
    'src/downsample.cpp',
    'src/temporal.cpp',
    'src/plugin.cpp',
)
plugin_version = get_option('plugin_version')
version_parts = (plugin_version == '' ? meson.project_version() : plugin_version).split('.')
if version_parts.length() < 2 or version_parts.length() > 3
    error('Expected plugin_version in MAJOR.MINOR or MAJOR.MINOR.PATCH format')
endif
version_major = version_parts[0].to_int()
version_minor = version_parts[1].to_int()
if version_major < 0 or version_major > 32767 or version_minor < 0 or version_minor > 65535
    error('VapourSynth plugin versions require major 0..32767 and minor 0..65535')
endif
common = [
    '-DLGCR_VERSION_MAJOR=' + version_major.to_string(),
    '-DLGCR_VERSION_MINOR=' + version_minor.to_string(),
]
cuda = get_option('cuda')
vulkan = get_option('vulkan')
gpu_args = []
if vulkan or get_option('gpu_io')
    # Header-only dependency. Resolve entry points against the active VS
    # instance for native GPU input, or the system loader for host clips.
    sdk = run_command(find_program('python3', native: true), '-c',
                      'import os; print(os.getenv("VULKAN_SDK", ""))', check: true).stdout().strip()
    if sdk != ''
        common += [(cpp.get_argument_syntax() == 'msvc' ? '/I' : '-I') + (sdk / 'include')]
    endif
    if not cpp.has_header('vulkan/vulkan_core.h', args: common)
        error('Install Vulkan headers or set VULKAN_SDK')
    endif
endif
if get_option('gpu_io')
    if not cuda and not vulkan
        error('gpu_io requires -Dcuda=true or -Dvulkan=true')
    endif
    common += ['-DVS_USE_API_43', '-DLGCR_GPU_IO']
    if not cpp.compiles('#include <VSVulkan4.h>', args: common, dependencies: vsheaders,
                        name: 'VapourSynth GPU frame headers')
        error('gpu_io requires VapourSynth R81 and Vulkan 1.4 headers')
    endif
endif
gpu_src = []
gpu_deps = []
if cuda
    windows = host_machine.system() == 'windows'
    if meson.is_cross_build() or host_machine.system() not in ['linux', 'windows']
        error('CUDA requires a native Linux or Windows build')
    endif
    if windows and (cpu != 'x86_64' or cpp.get_argument_syntax() != 'msvc')
        error('CUDA on Windows requires the x64 MSVC toolchain')
    endif
    root = get_option('toolkit_root')
    if root == ''
        root = run_command(find_program('python3', native: true), '-c',
                           'import os; print(os.getenv("CUDA_PATH", ""))', check: true).stdout().strip()
        if root == ''
            if windows
                error('Set CUDA_PATH or pass -Dtoolkit_root=PATH')
            endif
            root = '/usr/local/cuda'
        endif
    endif
    nvcc = find_program(root / (windows ? 'bin/nvcc.exe' : 'bin/nvcc'), native: true)
    cuda_libdirs = windows ? [root / 'lib/x64'] : [root / 'lib64', root / 'lib']
    # The static runtime loads the driver on demand. CPU and Vulkan users
    # can load the same plugin without a CUDA toolkit or NVIDIA driver.
    gpu_deps += [
        cpp.find_library('cudart_static', static: true, dirs: cuda_libdirs),
        declare_dependency(
            include_directories: include_directories(root / 'include'),
        ),
    ]
    if windows
        # A custom nvcc target must use the plugin's MSVC runtime too.
        crt = get_option('b_vscrt')
        if crt in ['from_buildtype', 'static_from_buildtype']
            crt = (crt == 'from_buildtype' ? 'md' : 'mt') + (get_option('buildtype') == 'debug' ? 'd' : '')
        endif
        runtime = {'md': '/MD', 'mdd': '/MDd', 'mt': '/MT', 'mtd': '/MTd'}
        host_flags = ['-DNOMINMAX', '-Xcompiler=/EHsc']
        if crt in runtime
            host_flags += ['-Xcompiler=' + runtime[crt]]
        endif
        cuda_obj = '.obj'
    else
        gpu_deps += [cpp.find_library('dl'), cpp.find_library('rt'), dependency('threads')]
        host_flags = ['-Xcompiler=-fPIC']
        cuda_obj = '.o'
    endif
    archs = get_option('gpu_arch').split(',')
    if archs.length() == 1
        arch_flags = ['-arch=' + archs[0]]
    else
        # Ship native cubins for the selected GPUs and one PTX fallback
        # for future architectures. Release builders need no local GPU.
        arch_flags = []
        foreach arch : archs
            arch = arch.strip()
            if not arch.startswith('sm_')
                error('Expected comma-separated CUDA targets such as sm_75,sm_86,sm_120')
            endif
            compute = 'compute_' + arch.substring(3)
            arch_flags += ['-gencode=arch=' + compute + ',code=' + arch]
        endforeach
        arch_flags += ['-gencode=arch=' + compute + ',code=' + compute]
    endif
    cuda_compile = [
        nvcc,
        '-O3',
        '-std=c++17',
        '--expt-relaxed-constexpr',
        host_flags,
        arch_flags,
        '-c',
        '@INPUT@',
        '-o',
        '@OUTPUT@',
    ]
    gpu_src += files('src/cuda_temporal.cpp')
    gpu_src += custom_target(
        'cuda-bp',
        input: 'src/cuda_bp.cu',
        output: 'cuda_bp' + cuda_obj,
        depend_files: files('src/cuda_bp.h', 'src/gpu_tables.h', 'src/bp_gain.h', 'src/fit.h', 'src/cuda_v4.h', 'src/cuda_v4.cuh',
                            'src/cuda_bm.cuh', 'src/fringe_common.h', 'src/fringe_direction.h',
                            'src/fringe_field.h', 'src/fringe_residual.h', 'src/cuda_moments.cuh',
                            'src/degradation.h', 'src/cuda_estimate.cuh', 'src/cuda_temporal.h',
                            'src/cuda_motion.cuh', 'src/cuda_fusion.cuh'),
        command: cuda_compile,
    )
endif
if vulkan
    glsl = find_program('glslangValidator', 'glslang', native: true)
    py = find_program('python3', native: true)
    modules = []
    foreach kernel : [
        'unpack', 'model_cells', 'model_candidates', 'model_quality', 'model_band',
        'model_lobes', 'model_scores', 'model_decide', 'spatial_seed', 'spatial_dilate',
        'spatial_guide', 'spatial_spline', 'spatial_smooth', 'spatial_mutual',
        'spatial_fit', 'spatial_transfer', 'spatial_bm', 'fringe', 'bp_residual',
        'bp_update', 'pack', 'motion', 'fusion',
    ]
        modules += custom_target(
            kernel + '-spv',
            input: 'src/vulkan/' + kernel + '.comp',
            output: kernel + '.spv',
            depfile: kernel + '.d',
            command: [glsl, '-V', '--target-env', 'vulkan1.2', '--depfile', '@DEPFILE@',
                      '-o', '@OUTPUT@', '@INPUT@'],
        )
    endforeach
    gpu_src += custom_target(
        'vulkan-shaders',
        input: modules,
        output: 'shaders.h',
        command: [py, files('src/vulkan/embed.py'), '@OUTPUT@', '@INPUT@'],
    )
    gpu_src += files('src/vulkan/device.cpp', 'src/vulkan/submit.cpp',
                     'src/vulkan/compute.cpp', 'src/vulkan/backend.cpp')
    gpu_args += ['-DLGCR_ENABLE_VULKAN=1']
    if host_machine.system() != 'windows' and not cuda
        gpu_deps += cpp.find_library('dl')
    endif
endif
plugin = shared_module(
    'lgcr',
    src,
    gpu_src,
    dependencies: [vsheaders] + deps + gpu_deps,
    cpp_args: common + gpu_args + simd_args + ['-DLGCR_ENABLE_CUDA=' + (
        cuda ? '1' : '0'
    )],
    install: true,
    install_dir: get_option('libdir') / 'vapoursynth',
)
summary({'SIMD': simd, 'CUDA': cuda, 'Vulkan': vulkan})
if get_option('tests')
    scalar = shared_module(
        'lgcr_scalar',
        src,
        dependencies: vsheaders,
        cpp_args: common + [
            '-DLGCR_SIMD=0',
            '-DLGCR_ENABLE_CUDA=0',
            '-DLGCR_SUFFIX="_scalar"',
        ],
    )
    foreach item : ['pipeline', 'plane', 'sparse_workset']
        sources = ['test/test_' + item + '.cpp']
        if item == 'pipeline'
            sources += ['src/pipeline.cpp', 'src/cuda_backend.cpp']
        elif item == 'sparse_workset'
            sources += ['src/maps.cpp', 'src/kernels.cpp', 'src/workspace.cpp']
        endif
        exe = executable(
            'test_' + item,
            sources,
            include_directories: includes,
            dependencies: [vsheaders] + deps,
            cpp_args: simd_args + ['-DLGCR_ENABLE_CUDA=0', '-UNDEBUG'],
        )
        test(item, exe)
    endforeach
    if vulkan
        exe = executable(
            'test_vulkan_buffer',
            'test/test_vulkan_buffer.cpp',
            objects: plugin.extract_objects('src/vulkan/device.cpp'),
            include_directories: includes,
            dependencies: [vsheaders] + gpu_deps,
            cpp_args: common + ['-UNDEBUG'],
        )
        test('vulkan_buffer', exe)
    endif
    # Reuse the exact plugin objects for a host-independent reconstruction.
    fixtures = []
    foreach target : [plugin, scalar]
        is_ref = target == scalar
        name = is_ref ? 'v4_scalar' : 'v4'
        objects = target.extract_objects(
            'src/pipeline.cpp',
            'src/workspace.cpp',
            'src/maps.cpp',
            'src/kernels.cpp',
            'src/recon.cpp',
            'src/algos.cpp',
            'src/algo7.cpp',
            'src/degradation.cpp',
        )
        exe = executable(
            'test_' + name,
            'test/test_v4.cpp',
            objects: objects,
            include_directories: includes,
            dependencies: [vsheaders] + deps,
            cpp_args: is_ref ? ['-DLGCR_SIMD=0'] : simd_args,
        )
        fixtures += exe
        test(name, exe)
    endforeach
    if not meson.is_cross_build()
        py = find_program('python3')
        env = environment()
        fallback_env = environment()
        resident_env = environment()
        foreach test_env : [env, fallback_env, resident_env]
            test_env.set('LGCR_PLUGIN', plugin.full_path())
            test_env.set('LGCR_PLUGIN_SCALAR', scalar.full_path())
            test_env.prepend('PYTHONPATH', meson.project_source_root())
            test_env.set('OPENBLAS_NUM_THREADS', '1')
            # Python loads C++ code lazily. ASan must see libstdc++ at
            # startup to resolve __cxa_throw when a GPU driver is absent.
            if host_machine.system() == 'linux' and cpp.get_id() == 'gcc' and get_option(
                'b_sanitize',
            ).contains(
                'address',
            )
                runtimes = []
                foreach lib : ['libasan.so', 'libstdc++.so.6']
                    runtimes += run_command(cpp, '-print-file-name=' + lib, check: true).stdout().strip()
                endforeach
                test_env.prepend('LD_PRELOAD', runtimes)
                test_env.set('ASAN_OPTIONS', 'detect_leaks=0')
                test_env.set('UBSAN_OPTIONS', 'halt_on_error=1')
            endif
        endforeach
        if host_machine.system() != 'windows'
            test('compare_v4', py, args: files('test/compare_v4.py') + fixtures)
        endif
        if get_option('gpu_io')
            resident_env.set('LGCR_TEST_GPU_IO', '1')
            if vulkan and cuda
                resident_env.set('LGCR_TEST_MIXED', '1')
            endif
        endif
        if vulkan or cuda
            backends = (vulkan ? ['vulkan'] : []) + (cuda ? ['cuda'] : [])
            test('no_gpu', py, args: files('test/test_no_gpu.py') + backends, env: env, depends: plugin)
        endif
        if vulkan
            test('vulkan', py, args: files('test/test_vulkan.py'), env: env, depends: plugin, timeout: 180)
            if get_option('gpu_io')
                test('vulkan_resident', py, args: files('test/test_vulkan.py'), env: resident_env,
                     depends: plugin, timeout: 180)
            endif
        endif
        if cuda
            moments_obj = custom_target(
                'cuda-moments-test-object',
                input: 'test/test_cuda_moments.cu',
                output: 'test_cuda_moments' + cuda_obj,
                depend_files: files('src/cuda_moments.cuh'),
                command: cuda_compile,
            )
            moments = executable(
                'test_cuda_moments',
                moments_obj,
                dependencies: gpu_deps,
                link_language: 'cpp',
            )
            test('cuda_moments', moments)
            test(
                'cuda_bp',
                py,
                args: files('test/test_cuda_bp.py'),
                env: env,
                depends: plugin,
                timeout: 180,
            )
            test('cuda_v4', py, args: files('test/test_cuda_v4.py'), env: env, depends: plugin, timeout: 180)
            test('cuda_temporal', py, args: files('test/test_cuda_temporal.py'), env: env, depends: plugin, timeout: 180)
            if get_option('gpu_io')
                test('cuda_resident', py, args: files('test/test_cuda_v4.py'), env: resident_env, depends: plugin, timeout: 180)
                test('cuda_temporal_resident', py, args: files('test/test_cuda_temporal.py'), env: resident_env, depends: plugin, timeout: 180)
                test(
                    'cuda_readers',
                    py,
                    args: files('test/test_cuda_readers.py'),
                    env: resident_env,
                    depends: plugin,
                    timeout: 180,
                )
            endif
            fallback_env.set('CUDA_VISIBLE_DEVICES', '')
            test('cuda_temporal_fallback', py, args: files('test/test_cuda_temporal.py'), env: fallback_env, depends: plugin, timeout: 180)
            test('cuda_v4_fallback', py, args: files('test/test_cuda_v4.py'), env: fallback_env, depends: plugin, timeout: 180)
            test(
                'cuda_bp_fallback',
                py,
                args: files('test/test_cuda_bp.py'),
                env: fallback_env,
                depends: plugin,
                timeout: 180,
            )
        endif
        foreach suite : [
            'lgcr',
            'algo6',
            'algo7',
            'defaults',
            'bm',
            'backend_matrix',
            'concurrency',
            'downsample',
            'sharpen',
            'temporal',
            'regressions',
            'plane_sharing',
        ]
            test(
                suite,
                py,
                args: files('test/test_' + suite + '.py'),
                env: env,
                depends: [plugin, scalar],
                timeout: 180,
            )
        endforeach
    endif
endif
