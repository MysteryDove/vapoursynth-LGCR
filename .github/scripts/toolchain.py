"""Stage the GPU compilers in the runner's temp directory without installing drivers."""

import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile


CUDA = "https://developer.download.nvidia.com/compute/cuda/redist/"
KHRONOS = "https://github.com/KhronosGroup"


def fetch(cache, url, sha256):
    archive = cache / url.rsplit("/", 1)[1]
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-all-errors", url,
                    "-o", archive], check=True)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch for {url}")
    return archive


def merge(archive, root):
    # Each NVIDIA component and the Vulkan headers have a single top-level directory.
    with tempfile.TemporaryDirectory() as tmp:
        shutil.unpack_archive(archive, tmp)
        source, = Path(tmp).iterdir()
        shutil.copytree(source, root, dirs_exist_ok=True, symlinks=True)


def cuda(cache, root, platform):
    manifest = fetch(cache, CUDA + "redistrib_13.3.0.json",
                     "507eddaab1360336bc0fe17b77552e0b7dfe1e74da888671c3a2f5fad7775db1")
    packages = json.loads(manifest.read_bytes())
    for name in ("cuda_nvcc", "cuda_crt", "cccl", "libnvvm", "cuda_cudart", "cuda_cuobjdump"):
        package = packages[name][platform]
        merge(fetch(cache, CUDA + package["relative_path"], package["sha256"]), root)
    if platform == "linux-x86_64":
        (root / "lib64").symlink_to("lib")


def vulkan(cache, root):
    # VSVulkan4.h references Vulkan 1.4 entry points, including on Linux.
    merge(fetch(cache, KHRONOS + "/Vulkan-Headers/archive/refs/tags/v1.4.330.zip",
                "ae119c38d1e55e434f68cbfbf752c84dfb7d83d9557e8b6941e7ad76f26058c2"), root)
    if sys.platform != "win32":
        return
    compiler = fetch(cache, KHRONOS + "/glslang/releases/download/16.7.0/glslang-16.7.0-windows-x86_64-release.zip",
                     "33ac52645145fe2f31f4d7bd451d9b5b8843a38d43efb8945aab49cc9fe28ae1")
    shutil.unpack_archive(compiler, root)


if __name__ == "__main__":
    dest = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        vulkan(Path(tmp), dest / "vulkan")
        if platform.machine().lower() in ("x86_64", "amd64"):
            target = "windows-x86_64" if sys.platform == "win32" else "linux-x86_64"
            cuda(Path(tmp), dest / "cuda", target)
