#!/bin/bash
# The A100 backend assumes 1024-bit vectors. Check the actual cpuset before loading it.
set -euo pipefail
build=$(cd "$(dirname "$0")/../.." && pwd)/build
case ${K3_BACKEND:-rvv} in
    a100) lib=$build/a100/bin ;;
    rvv)  lib=$build/bin ;;
    *) echo 'K3_BACKEND must be a100 or rvv' >&2; exit 2 ;;
esac
case ${1:-} in
    bench)  args=(-t 8 -ngl 0 -fa 1) ;;
    server) args=(--offline --no-webui --host 127.0.0.1 -np 1 -t 8 -tb 8 -ngl 0) ;;
    *) echo "usage: $0 {bench|server} [llama.cpp arguments...]" >&2; exit 2 ;;
esac
exe=$lib/llama-$1
shift
if [[ ! -x $exe || ! -f $lib/libggml-cpu.so ]]; then
    echo "Missing K3 build in $lib; run scripts/llama-k3/build.sh first" >&2
    exit 1
fi
if ! awk '
    /^processor/ { cpu = $3 }
    /^marchid/ && $3 == "0x8000000041000002" { a100[cpu] = 1 }
    END { for (i = 8; i <= 15; i++) if (!a100[i]) exit 1 }
' /proc/cpuinfo; then
    echo 'Expected SpacemiT A100 on CPUs 8-15. Check /proc/cpuinfo.' >&2
    exit 1
fi
exec sudo systemd-run --quiet --wait --pipe --collect --same-dir --expand-environment=no \
    --uid="$(id -un)" --property=AllowedCPUs=8-15 \
    --setenv=SPACEMIT_PERFER_CORE_ARCH=A064 --setenv=SPACEMIT_DISABLE_TCM=1 \
    --setenv=SPACEMIT_MEM_BACKEND=POSIX --setenv="CORTEX_VISION_CACHE=${CORTEX_VISION_CACHE:-0}" \
    /bin/bash -ec '
        if ! grep -Eq "^Cpus_allowed_list:[[:space:]]+8-15$" /proc/self/status; then
            echo "A100 cpuset not applied; refusing to load GGML" >&2
            exit 1
        fi
        export LD_LIBRARY_PATH=$1
        shift
        exec "$@"
    ' k3 "$lib" "$exe" "${args[@]}" "$@"
