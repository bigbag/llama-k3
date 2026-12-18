# llama-k3: native inference on SpacemiT K3

Branch `llama-k3` is based on [ggml-org/llama.cpp at 28c8a81](https://github.com/ggml-org/llama.cpp/commit/28c8a81a98cf68ddd47af5d12aa1aacdd1ca6d34), after v1.2.0, with GGML 1.3.0 and the [thin-image fix](https://github.com/ggml-org/llama.cpp/pull/34952). MiniCPM5 MoE, MiniCPM-OCR and Jev are upstream architectures. This branch specializes the CPU backend and projector loading. No companion application or external inference API is required.

## Build on the board

Use Bianbu 4, SpacemiT GCC/G++ 15, CMake, Make and Git. The build requires the vendor `-mcpu=spacemit-a100` profile. Check `/proc/cpuinfo`: the commands below assume X100 CPUs 0–7 and A100 CPUs 8–15. The latter support 1024-bit vectors. Do not run the A100 backend on X100.

```sh
cd ~/dev/llama-k3
awk '/^processor/{cpu=$3} /^model name/{print cpu,$0}' /proc/cpuinfo
JOBS=8 scripts/llama-k3/build.sh
```

The script builds `llama-server` and `llama-bench` with compatible RVV libraries in `build/bin`, then pairs the executables with the dedicated native GGML libraries in `build/a100/bin`. Keep the two directories separate: GGML searches next to its executable as well as on the loader path. Neither directory belongs in the system library path. The script does not change Git state, download models or restart services. Build in an idle checkout; retain the previous binaries or a separate checkout until acceptance.

## Run and check

Keep weights outside the repository. For a reproducible text benchmark use [Nanbeige4.3-3B Q4_K_M](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/tree/fe50591c889c2beeb957f0bc39a9bec23783846f). The launcher uses `sudo systemd-run` to place the command in a temporary cpuset as the calling user, not root. Both modes run on the same eight A100 cores. Compare prompt processing and generation separately, with no other model work running. Use the same file, arguments and board power policy.

```sh
models=$HOME/models
model=$models/Nanbeige4.3-3B-Q4_K_M.gguf
echo "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8  $model" | sha256sum -c -
scripts/llama-k3/run.sh bench -m "$model" -p 128 -n 32 -r 2
K3_BACKEND=a100 scripts/llama-k3/run.sh bench -m "$model" -p 128 -n 32 -r 2
scripts/llama-k3/run.sh server -m "$model" -c 4096 --port 18093
```

`K3_BACKEND=rvv` (default) is the compatible SpacemiT build, not an IME-disabled or scalar baseline. Both modes enable OpenMP, RVV, FP16, BF16 and the vendor kernels. `K3_BACKEND=a100` keeps `-mcpu=spacemit-a100` instead of overriding it with a generic `-march`. Avoid global `-ffast-math` and fixed vector length assumptions.

### Why default to RVV on A100?

Historical text-only `llama-bench` runs before the v1.2 update (Bianbu GCC 15.2, fork `6c9eea7` based on `e985837`, 8 A100 cores, IME2, flash attention, Q4_K_M). Values are tokens/s, **not** vision encoder or end-to-end latency. Re-run these cases when changing the base or compiler.

| Model | Bench arguments | RVV prompt / generation | A100 native prompt / generation |
| --- | --- | ---: | ---: |
| MiniCPM-V 4.7 1B | `-p 64 -n 16 -r 3` | 83.73 / 20.04 | 81.30 / 16.00 |
| Nanbeige4.3-3B | `-p 32 -n 8 -r 2` | 27.58 / 4.61 | 27.65 / 4.61 |

The native profile did not improve generation here. Recheck both modes with your actual model, prompt length and projector before selecting a deployment. The vendor runtime may report a heap fallback for its synchronization barrier when `/dev/tcm_sync_mem` is unavailable; check `use_ime2` separately.

## Optional MiniCPM-V vision server

Place the original [MiniCPM-V 4.7 1B model and projector](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf/tree/e81247fa2eac0d99e43aeac55da199221959af15) in one directory. Never substitute Jev's identically named projector. Passing this directory to the build also converts the projector. A text-only build takes no arguments.

```sh
models=$HOME/models
JOBS=8 scripts/llama-k3/build.sh "$models"
CORTEX_VISION_CACHE=1 scripts/llama-k3/run.sh server --port 18093 -c 4096 \
    -m "$models/MiniCPM-V-4_7-1B-Q4_K_M.gguf" --mmproj "$models/mmproj-minicpm-k3-q8.gguf"
```

Expect `use_ime2: 1`. `PERFER` is the vendor spelling. The launcher disables TCM on this kernel because its affinity setup fails on A100; this does not disable IME2. Check `curl -fsS http://127.0.0.1:18093/health`, the process's `Cpus_allowed_list` (`8-15`) and that `/proc/PID/maps` contains only one distinct `libggml-cpu` path. Use a separate service or launcher for each concurrent deployment; do not mix library paths.

- The converter pads unaligned FFNs with zero channels for Q8_0 blocks. The MTMD loader places eligible matrices on the SpacemiT backend. Keep original projectors for OCR and Jev in separate directories.
- `CORTEX_VISION_CACHE=1` is for the local server's content-hashed image IDs only. It retains two MiniCPM-V 4.7 canvas embeddings, not answers. For diagnostics, start a fresh server with `-lv 5` and send A, A, B with `cache_prompt:false`. Look for `MiniCPM canvas cache` miss, hit, miss. B must read the new value. Use synthetic inputs for verbose logs.
- Check a multi-slice broadcast and single-row GET_ROWS with two and nine columns on eight threads after any RVV changes. Jev exercises narrow rows at warmup. Score with `/v1/systemone`, not chat.
- When running `test-backend-ops` on the native backend, copy the executable to `build/a100/bin/` first and run it there on CPUs 8-15 with that directory on `LD_LIBRARY_PATH`. Running `build/bin/test-backend-ops` with the native library path can load both CPU backends and crash at shutdown.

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
# If cloned from your own fork, first register ggml-org/llama.cpp as upstream:
# git remote add upstream https://github.com/ggml-org/llama.cpp.git
git fetch --no-tags upstream master:refs/remotes/upstream/master
git worktree add -b k3-trial ../llama-k3-trial llama-k3
cd ../llama-k3-trial
git rebase upstream/master
```

Rebuild from that worktree with a separate models directory for the converter. Compare the same GGUF hashes, thread counts and images before changing the service. If validation fails, leave the service on the previous binaries and projector.
