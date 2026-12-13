# Cortex on SpacemiT K3

Branch `llama-k3` starts at ggml-org/llama.cpp `master` (`e985837fb173deda811150be0f003d585c950504`). MiniCPM5 MoE, MiniCPM-OCR and Jev are upstream architectures. No separate model backport is needed. Keep this checkout independent of `llama-inkling`.

## Build on the board

Use Bianbu 4, SpacemiT GCC/G++ 15, CMake, Make and Git. The build requires the vendor `-mcpu=spacemit-a100` profile. Check `/proc/cpuinfo`: the commands below assume X100 CPUs 0–7 and A100 CPUs 8–15. The latter support 1024-bit vectors. Do not run the A100 backend on X100.

```sh
cd ~/dev/llama-k3
models=$HOME/cortex/.cortex/models
# Input for the converter: the original MiniCPM-V 4.7 1B mmproj-model-f16.gguf.
# Never use Jev's identically named projector here.
JOBS=8 scripts/llama-k3/build.sh "$models"
```

The script builds `llama-server` and `llama-bench` with compatible RVV libraries in `build/bin`, then pairs the executables with the dedicated native GGML libraries in `build/a100/bin`. Keep the two directories separate: GGML searches next to its executable as well as on the loader path. Neither directory belongs in the system library path. The script does not change Git state, download models or restart services. Build in an idle checkout; retain the previous binaries or a separate checkout until acceptance.

## Run and check

```sh
lib=$HOME/dev/llama-k3/build/a100/bin
k3run() {
    sudo systemd-run -q --wait --pipe --collect --uid="$USER" -p AllowedCPUs=8-15 \
        --setenv="LD_LIBRARY_PATH=$lib" --setenv=SPACEMIT_PERFER_CORE_ARCH=A064 \
        --setenv=SPACEMIT_DISABLE_TCM=1 --setenv=SPACEMIT_MEM_BACKEND=POSIX "$@"
}
k3run "$lib/llama-bench" -m "$models/Nanbeige4.3-3B-Q4_K_M.gguf" -t 8 -ngl 0 -fa 1 -p 128 -n 32 -r 2
k3run /usr/bin/env CORTEX_VISION_CACHE=1 "$lib/llama-server" --offline --no-webui \
    --host 127.0.0.1 --port 18093 -c 4096 -np 1 -t 8 -tb 8 \
    -m "$models/MiniCPM-V-4_7-1B-Q4_K_M.gguf" --mmproj "$models/mmproj-minicpm-k3-q8.gguf"
```

Expect `use_ime2: 1`. `PERFER` is the vendor spelling. Disable TCM on this kernel because its affinity setup fails on A100; this does not disable IME2. Check `/health`, the process's `Cpus_allowed_list` and that `/proc/PID/maps` contains only one distinct `libggml-cpu` path.

- The converter pads unaligned FFNs with zero channels for Q8_0 blocks. The MTMD loader places eligible matrices on the SpacemiT backend. Keep original projectors for OCR and Jev in separate directories.
- `CORTEX_VISION_CACHE=1` is for the local server's content-hashed image IDs only. It retains two MiniCPM-V 4.7 canvas embeddings, not answers. Send A, A, B with `cache_prompt:false`: the second A should be faster and B must read the new value.
- Check a multi-slice broadcast and single-row GET_ROWS with two and nine columns on eight threads after any RVV changes. Jev exercises narrow rows at warmup. Score with `/v1/systemone`, not chat.

## Optional OCR and Jev acceleration

Keep the original projectors for accuracy comparisons. The projector must match the model, even when two source files have the same basename. From this checkout:

```sh
ocr=$models/MiniCPM-OCR-1.0-gguf
jev=$models/MiniCPM-OCR-Jev-gguf
build/bin/minicpm-q8 "$ocr/mmproj-model-f16-4x.gguf" "$ocr/mmproj-k3-q8.gguf"
build/bin/minicpm-q8 "$jev/mmproj-model-f16.gguf" "$jev/mmproj-k3-q8.gguf"
```

Pass the corresponding `mmproj-k3-q8.gguf` via `--mmproj`. Check the converter counts (164 for OCR, 98 for Jev), then compare exact readings, character errors and Jev candidate rankings before making it the default. Q8 can change the transcription or score. Do not reuse a score threshold without recalibration.

## Update safely

Fetch upstream without resetting the working branch. Review model loader, image IDs, RVV kernels and compiler flags when rebasing. With a shallow checkout deepen history first if needed. Test in a new worktree before updating the deployed checkout:

```sh
git fetch origin master:refs/remotes/origin/master
git worktree add -b k3-trial ../llama-k3-trial llama-k3
cd ../llama-k3-trial
git rebase origin/master
```

Rebuild from that worktree with a separate models directory for the converter. Compare the same GGUF hashes, thread counts and images before changing the service. If validation fails, leave the service on the previous binaries and projector.
