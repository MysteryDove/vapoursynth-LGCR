"""Build and test the exact Meson plugin shipped in each CI archive."""

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


ARCHS = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120")
WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
ARM = platform.machine().lower() in ("aarch64", "arm64")


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def build(tools, tag):
    options = [f"-Dvsinclude={tools / 'vs81/vapoursynth/include'}",
               "-Dsimd=neon" if ARM else "-Dsimd=avx2"]
    if tag:
        options.append("-Dplugin_version=" + tag.removeprefix("v"))
    if not MACOS:
        os.environ["VULKAN_SDK"] = str(tools / "vulkan")
        options += ["-Dvulkan=true", "-Dgpu_io=true"]
    if not ARM:
        options += ["-Dcuda=true", "-Dtests=false", f"-Dtoolkit_root={tools / 'cuda'}",
                    "-Dgpu_arch=" + ",".join(ARCHS)]
    if WINDOWS:
        os.environ.update(CC="cl", CXX="cl")
        os.environ["PATH"] = str(tools / "vulkan/bin") + os.pathsep + os.environ["PATH"]
        options.append("-Db_vscrt=mt")

    run("meson", "subprojects", "download", "highway")
    run("meson", "setup", "build", "--buildtype=release", *options)
    run("meson", "compile", "-C", "build", "lgcr")
    if ARM:
        run("meson", "test", "-C", "build", "--print-errorlogs",
            "pipeline", "plane", "sparse_workset", "v4", "v4_scalar")
        run(sys.executable, "test/compare_v4.py", "build/test_v4_scalar", "build/test_v4", "--benchmark")
    targets = json.loads(subprocess.check_output(["meson", "introspect", "build", "--targets"]))
    return Path(next(t["filename"][0] for t in targets if t["name"] == "lgcr"))


def check_binary(plugin, tools):
    if WINDOWS:
        output = subprocess.check_output(["dumpbin", "/dependents", plugin], text=True)
        deps = re.findall(r"(?im)^\s*(\S+\.dll)\s*$", output)
    elif MACOS:
        output = subprocess.check_output(["otool", "-L", plugin], text=True)
        deps = [Path(line.split()[0]).name for line in output.splitlines()[1:]]
    else:
        output = subprocess.check_output(["readelf", "-d", plugin], text=True)
        deps = re.findall(r"\(NEEDED\).*?\[(.*?)\]", output)
    print("Runtime dependencies", deps, flush=True)
    forbidden = re.compile(r"^(lib)?(cuda|nvcuda|nvrtc|nvjitlink|nvidia|vulkan|moltenvk|vapoursynth|hwy)", re.I)
    if not deps or any(forbidden.match(name) for name in deps):
        raise RuntimeError(f"Unexpected plugin dependencies\n{output}")

    if not ARM:
        tool = tools / ("cuda/bin/cuobjdump.exe" if WINDOWS else "cuda/bin/cuobjdump")
        images = subprocess.check_output([tool, "--list-elf", "--list-ptx", plugin], text=True)
        print(images, flush=True)
        expected = [f".{arch}.cubin" for arch in ARCHS] + [f".{ARCHS[-1]}.ptx"]
        if not all(image in images for image in expected):
            raise RuntimeError("Incomplete CUDA fat binary")
        # Host headers can change device code generation. Check the shipped
        # kernels on both platforms, including stack slots for references
        # that ptxas does not count as register spills.
        resources = subprocess.check_output([tool, "--dump-resource-usage", plugin], text=True)
        entries = re.findall(r"Function (\S+):\s+REG:\d+ STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", resources)
        if not entries:
            raise RuntimeError("Missing CUDA kernel resource statistics")
        for kernel, stack, local in entries:
            if int(stack) or int(local):
                raise RuntimeError(f"{kernel} uses {stack} stack and {local} local bytes")
        print(f"Checked {len(entries)} CUDA kernels for stack and local memory", flush=True)


def main():
    tools = Path(os.environ["RUNNER_TEMP"])
    tag = os.environ.get("RELEASE_TAG", "")
    label = tag or os.environ["GITHUB_SHA"][:8]
    target = sys.argv[1]
    if ARM != target.endswith(("arm64", "aarch64")):
        raise RuntimeError(f"Wrong runner architecture for {target}")

    plugin = build(tools, tag)
    check_binary(plugin, tools)
    stage = tools / "package"
    stage.mkdir()
    binary = stage / ("liblgcr.dylib" if MACOS else plugin.name)
    shutil.copy2(plugin, binary)
    version_string = tag.removeprefix("v") if tag else json.loads(
        subprocess.check_output(["meson", "introspect", "build", "--projectinfo"]))["version"]
    expected = [int(part) for part in version_string.split(".")[:2]]
    # R79 is the installed host. R81 lives in an isolated wheel directory and
    # supplies the build headers. Exercise the staged binary on both APIs.
    for version, site in [(79, ""), (81, str(tools / "vs81"))]:
        print(f"Testing CPU reconstruction on R{version}", flush=True)
        env = dict(os.environ, LGCR_PLUGIN=str(binary), PYTHONPATH=site, OPENBLAS_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="", VK_DRIVER_FILES=str(tools / "no-driver.json"))
        probe = ("import json, os, vapoursynth as vs\n"
                 "vs.core.std.LoadPlugin(os.environ['LGCR_PLUGIN'])\n"
                 "print(json.dumps([vs.__version__.release_major, *vs.core.lgcr.version]))")
        loaded = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env))
        if loaded != [version, *expected]:
            raise RuntimeError(f"Expected R{version} and LGCR {version_string}, got {loaded}")
        for suite in ("defaults", "temporal"):
            run(sys.executable, f"test/test_{suite}.py", env=env)
        if not MACOS:
            backends = ["vulkan"] if ARM else ["vulkan", "cuda"]
            run(sys.executable, "test/test_no_gpu.py", *backends, env=env)

    # Keep the examples available offline. Link the research material to
    # the matching source revision instead of bundling experiment reports.
    for name in ("LICENSE", "compare_coat.png", "compare_default.png"):
        shutil.copy2(name, stage)
    root = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/blob/{os.environ['GITHUB_SHA']}"
    readme = Path("README.md").read_text(encoding="utf-8")
    readme = re.sub(r"\]\(((?:paper|evaluation)/[^)]+)\)", rf"]({root}/\1)", readme)
    (stage / "README.md").write_text(readme, encoding="utf-8")
    shutil.copy2("subprojects/highway-1.3.0/LICENSE-BSD3", stage / "HIGHWAY-LICENSE")
    if not ARM:
        shutil.copy2(tools / "cuda/LICENSE", stage / "CUDA-LICENSE")
    shutil.make_archive(f"dist/lgcr-{label}-{target}", "zip" if WINDOWS else "gztar", stage)


if __name__ == "__main__":
    main()
