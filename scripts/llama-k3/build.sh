#!/bin/bash
# Native K3 build. Only processes pinned to A100 may use build/a100/bin.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$scripts/../.." && pwd)
if (( $# > 1 )); then
    echo "usage: $0 [MiniCPM-V-projector-directory]" >&2
    exit 2
fi
if (( $# )) && [[ ! -f "$1/mmproj-model-f16.gguf" ]]; then
    echo "Missing MiniCPM-V projector: $1/mmproj-model-f16.gguf" >&2
    exit 1
fi
build=$src/build
flags=(
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
    -DGGML_CPU_RISCV64_SPACEMIT=ON -DGGML_CPU_REPACK=OFF -DGGML_LLAMAFILE=ON
    -DGGML_OPENMP=ON -DGGML_RVV=ON -DGGML_RV_ZFH=ON -DGGML_RV_ZVFH=ON
    -DGGML_RV_ZVFBFWMA=ON -DGGML_RV_ZBA=ON -DGGML_RV_ZICBOP=ON -DGGML_RV_ZIHINTPAUSE=ON
)
jobs=${JOBS:-$(nproc)}
cmake -S "$scripts" -B "$build/a100" -DLLAMA_SOURCE="$src" "${flags[@]}"
cmake --build "$build/a100" --target ggml -j "$jobs"
cmake -S "$src" -B "$build" "${flags[@]}" \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build "$build" --target llama-server llama-bench -j "$jobs"
# GGML probes /proc/self/exe's directory as well as the dynamic linker path.
# Co-locate the launchers with the native backend to avoid loading two CPU DSOs.
install -C -m 755 "$build/bin/llama-server" "$build/bin/llama-bench" "$build/a100/bin/"
g++ -O3 -std=c++17 -fopenmp -I"$src/ggml/include" "$scripts/minicpm-q8.cpp" \
    -L"$build/bin" -lggml-base -Wl,-rpath,'$ORIGIN' -o "$build/bin/minicpm-q8"
if (( $# == 0 )); then exit 0; fi
models=$1
output=$models/mmproj-minicpm-k3-q8.gguf
part=$(mktemp "$output.XXXXXX")
trap 'rm -f "$part"' EXIT
"$build/bin/minicpm-q8" "$models/mmproj-model-f16.gguf" "$part"
mv "$part" "$output"
