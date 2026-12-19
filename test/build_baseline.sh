#!/usr/bin/env bash
set -eu

output=${1:?output path required}
ref=${2:-HEAD}
vsinclude=${VSINCLUDE:?VSINCLUDE must point to VapourSynth headers}
cxx=${CXX:-g++}
cxxflags=${CXXFLAGS:--O3 -std=c++17 -fPIC -Wall -Wextra -mavx2 -mfma}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

git archive "$ref" src | tar -x -C "$tmp"
sources=(pipeline.cpp cuda_backend.cpp workspace.cpp maps.cpp kernels.cpp recon.cpp algos.cpp bm.cpp downsample.cpp plugin.cpp)
# Older baseline revisions predate the spatial and temporal split.
for source in algo7.cpp degradation.cpp temporal.cpp; do
    if [[ -f "$tmp/src/$source" ]]; then sources+=("$source"); fi
done
paths=()
for source in "${sources[@]}"; do
    paths+=("$tmp/src/$source")
done
"$cxx" -DLGCR_VERSION_MAJOR=2 -DLGCR_VERSION_MINOR=1 \
    -DLGCR_ENABLE_CUDA=0 -DLGCR_SUFFIX='"_baseline"' $cxxflags \
    -I"$vsinclude" -shared -o "$output" "${paths[@]}"
