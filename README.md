# ai-tlt-magi2

Sand AI **MAGI-2 Preview** (114B-parameter MoE video+audio diffusion transformer) on one box with four AMD Radeon AI PRO R9700
(gfx1201, ROCm 7.2), through our own compiled engine: INT8 weights and activations, hand-written HIP kernels, one forward split
across all four cards, and a job server in front of it.

Status (2026-11-29, magi2d 0.8): text-to-video+audio and image-to-video at 896x512, 10 s, 100 steps in about 16.5 minutes per
clip (9.1-9.9 s per sampler step), up to 15 GB of VRAM per card; the refiner to 1920x1088 at 25 fps adds about 3.2 minutes. A job
runs in one process with no Python: the binary needs the C library and the ROCm runtime, in a 277 MB image.

## What is in here

| path | what |
|---|---|
| `engine/hip/` | GPU kernels (HIP C++, compiled offline for gfx1201): INT8 GEMM with online Hadamard rotation, fused MoE expert kernel, INT8 attention, layer glue; `rt/engine1.hpp` (single GPU), `rt/engine4.hpp` (four GPUs), `rt/sampler.hpp` (flow-UniPC), `refiner/` + `rt/refiner.hpp` + `rt/refine.hpp` (the 1080p refiner on 1, 2 or 4 GPUs), `vdec/` + `rt/vdec.hpp` (the video decoder: direct bf16 convolution, chunks over the cards), tools `sample_gpu`, `refine_gpu`, `forward_test`, `tp4_test`, `refiner_test`, `vdec_test` |
| `engine/server/` | `magi2d`: the job server (HTTP + WebSocket written in plain C++, scheduler with per-user fairness, the whole pipeline in one process), its MP4 writer, the run-time image recipe; `vae_worker.py` holds the earlier PyTorch paths, used only when an option asks for them |
| `engine/rt/` | our thread run-time behind `#pragma omp` (replaces the OpenMP library) and its test |
| `engine/docker/` | build image recipes (`Dockerfile.build`: standalone) |
| `engine/ref/` | header-only C++ reference on the CPU (`mref`): the model itself, its refiner, the video decoder and the audio decoder (validated against the authors' code), the Qwen3.5-27B text encoder, the tokenizer, prompt normalisation; tools and tests |
| `engine/assets/` | tokenizer files (Qwen, Apache-2.0) |
| `oracle/` | scripts that run the model authors' own PyTorch code as the golden reference |
| `scripts/` | build/run helpers (`scripts/gpu`, `scripts/server`), analysis, generators |
| `experiments/` | the research record: `assumptions/`, `suppositions/`, `conclusions/` (C001-C073), each entry marked as established fact, reasoning or experiment |
| `docs/` | API reference (`server-api.md`), the contract with the Mobvision dispatcher, the dependency map (`dependencies.md`), MAGI-2 as a GPU profile (`gpu-profile.md`) |
| `PLAN.md`, `RESEARCH.md`, `SOURCES.md`, `engine/DESIGN-NOTES.md` | plan and status log, research notes, sources, design as built |
| `results/` | raw outputs of the experiments quoted in the conclusions |
| `docs-cache/` | local copies of the online sources we relied on (hashes and URLs in `MANIFEST.tsv`) |

Not in the repository (see `.gitignore`): model weights (Hugging Face cache), generated clips and latents (`runs/`, `server/`),
third-party source trees (`src/`: the ComfyUI fork at b7e50fb and comfy-kitchen at 4d0a996, see `SOURCES.md`), build products,
cached PDFs, and the large raw profiling dumps.

## Requirements

What it was built and measured on; the code assumes this shape.

**Hardware**
- Four AMD Radeon AI PRO R9700 (gfx1201, 32 GB each). The server is written for exactly four cards: one forward is split
  across them. About 7 GB of weights stay on each card; 12-15 GB per card are in use while a job samples or decodes.
- x86-64 CPU with AVX2 and FMA (here: Threadripper PRO 3945WX, 12 cores). The text encoder, the image encoder and the audio
  decoder run on it. Binaries are compiled with `-march=native`: rebuild on another CPU model.
- RAM: the server maps about 137 GB of weights (measured resident size; the box has 256 GB).
- Disk: 149 GB of weights, 4 GB for the two images.

**Software on the host**
- Ubuntu 24.04 with the AMD GPU driver of ROCm 7.2 (`amdgpu-dkms` 6.16.13) on a kernel that driver builds for. Here: kernel
  6.17.0-20-generic. AMD lists 6.8 (GA) and 6.17 (HWE) for ROCm 7.2; the driver does not build for 7.0, nor for 6.8.0-147.
  `/dev/kfd` and `/dev/dri/renderD*` must exist; the `render` group is gid 992 here (`scripts/server/start.sh` passes it).
- Docker. Python 3 only for the test and client scripts; the server itself runs no Python.
- This repository at `/root/magi2` (the scripts use that path) and the weights in the Hugging Face cache layout under
  `/root/huggingface_cache`.
- Network at build time only: `repo.radeon.com` and the Ubuntu archive (build image), `code.videolan.org` and `ffmpeg.org`
  (encoder sources, SHA-256 pinned in `scripts/build_codecs.sh`), Hugging Face (weights).

**Weights** (any tool that fills the standard hub cache works; the scripts look in `hub/models--<org>--<name>/snapshots/*/`)

| repository | revision | size | files used |
|---|---|---|---|
| `appmana/MAGI-2-preview-int8` | 14bd09837669a3921cb4c7d530ab5c20085d4097 | 117 GB | `diffusion_models/` (index + 4 shards, and the refiner), `vae/magi2_wan2.2_vae_fp32.safetensors`, `vae/magi2_turbo_vae.safetensors` |
| `appmana/Qwen3.5-27B-int8` | a266f9737edfef5faf6bcac207b5ae3a27406ec9 | 27 GB | `text_encoders/qwen3.5_27b_int8_convrot.safetensors` |
| `Comfy-Org/stable-audio-open-1.0` | 3eb100708b423cf59fc5bf2a152f5cc1e7718062 | 4.6 GB | `stable-audio-open-1.0.safetensors` |

```
HF_HOME=/root/huggingface_cache huggingface-cli download appmana/MAGI-2-preview-int8 --revision 14bd09837669a3921cb4c7d530ab5c20085d4097
HF_HOME=/root/huggingface_cache huggingface-cli download appmana/Qwen3.5-27B-int8 --revision a266f9737edfef5faf6bcac207b5ae3a27406ec9
HF_HOME=/root/huggingface_cache huggingface-cli download Comfy-Org/stable-audio-open-1.0 stable-audio-open-1.0.safetensors
```
(The download commands are the usual ones for this layout; on this box the files were already in place and the commands
were not re-run.)

Not needed to run a job: Python, PyTorch, the ComfyUI fork. They are needed only for the validation oracle (`oracle/`, image
`magi2-oracle`, the fork checked out at `src/fork-master`).

## Build

About ten minutes, no GPU needed.
```
docker build -t magi2-build -f engine/docker/Dockerfile.build engine/docker   # build image: Ubuntu 24.04 + ROCm 7.2.4 toolchain, 3.6 GB
scripts/build_codecs.sh           # x264 and FFmpeg's AAC encoder as static libraries -> third_party/codecs
engine/server/build.sh            # the server -> engine/server/magi2d (4.7 MB)
scripts/build_runtime_image.sh    # run-time image magi2-run: only the shared libraries the server maps, 277 MB
```
- The scripts use the image `magi2-build` when it exists, else `magi2-dev72` (the image this was developed in, derived from a
  local one: `engine/docker/Dockerfile.dev72`); `BUILD_IMAGE=...` overrides.
- Checked on 2026-11-29 starting from `Dockerfile.build`: the codec libraries and `magi2d` come out byte-identical to the ones
  built in the development image, and a server in the resulting run-time image returns bit-identical latents for the test job.
- What the binary needs afterwards: libc, libm and the ROCm runtime (`docs/dependencies.md`).
- Validation tools on the CPU: `make -C engine/ref build/<tool>` (g++ on the host). GPU tools (`engine/hip/rt/<tool>.hip`):
  `scripts/gpu/run_gpu.sh bash -c "cd /root/magi2/engine/hip/rt && hipcc --offload-arch=gfx1201 -O3 -std=c++17 -pthread -fopenmp -march=native -I/root/magi2/engine/ref/include <tool>.hip -o <tool>"`.

## Run

```
scripts/server/start.sh           # container "magi2d", port 8192; all four GPUs must be free
docker logs -f magi2d             # "ready: accepting jobs on port 8192" about 25 s later
curl -s localhost:8192/api/v1/status
scripts/server/stop.sh            # stops it (a running job is cancelled at its next step); the container is kept
```
- `start.sh` takes `PORT`, `IMAGE` (default `magi2-run`, else the build image) and `RESTART` from the environment and passes
  extra arguments to `magi2d` (usage in the header of `engine/server/magi2d.hip`). The container has no restart policy: by
  itself it does not come back after a reboot.
- The cards serve one thing at a time. On this box they are shared with other services through a profile switcher, in which
  MAGI-2 is the profile `magi2` (installed 2026-11-29): `scripts/server/profile.sh` shows which profile has the cards,
  `profile.sh switch magi2` gives them to this server (ready in about 25 s), and after a reboot the switcher starts the
  recorded profile again. Details and the API: `docs/gpu-profile.md`. Without such a switcher, set `RESTART=unless-stopped`.
- The server listens on the LAN without authentication, like the ComfyUI workers it stands in for.

## Use

```
curl -s -X POST localhost:8192/api/v1/jobs -d '{"user_id":"me","prompt":"A news anchor says: \"Good evening.\" Quiet studio."}'
curl -s localhost:8192/api/v1/jobs/<job_id>          # state, stage, step, position, output
curl -s -o clip.mp4 localhost:8192/api/v1/jobs/<job_id>/video
```
- `"refine":true` in a job gives 1920x1088 at 25 fps instead of 896x512 at 12.5 fps; `POST /api/v1/jobs/<job_id>/refine`
  refines a finished one.
- Reference images: upload with `POST /upload/image` (PNG or JPEG; anything else is answered with 400 and the reason), then
  list them in `"images"`. Image 1 is the first frame / subject; further images must be named in the prompt as `<Figure 2>`, ...
  At most 8; one is the case the model's authors show, two have been sampled here.
- One job with timing per stage from the command line:
  `scripts/server/run_job.py --prompt "..." [--image file] [--refine] --name myclip` (copies the clip to `runs/`).
- Full reference: `docs/server-api.md` (native API and the ComfyUI subset the Mobvision dispatcher speaks).
- Time on this box: about 16.5 min for a 10 s clip (100 steps), 19.7 min with the refiner, about 5 % more per reference image.

Without the server, one job from the command line: `scripts/generate.sh <name> "<prompt>" [--image f]`; refining its latents:
`engine/hip/rt/refine_gpu` (usage in the source), then `scripts/gpu/decode_native.sh <name> 0,1,2,3 --fps25`.

## Tests

- Live server: `scripts/server/test_reference.py` (uploads accepted and refused, a job with a reference image),
  `test_comfy_flow.py`, `test_native_api.py`, `test_refine.py`.
- CPU, against the model authors' code (dumps made by `oracle/`): `make -C engine/ref test`, `engine/ref/build/tok_test`,
  `prompt_test`, `te_encode check`, `refiner_validate check`, `vdec_validate check`, `adec_validate check`,
  `refenc_validate pixels | check | files` (resize, image encoder, PNG / JPEG decoders against Pillow).
- GPU: `engine/hip/rt/forward_test` (per layer against the CPU reference), `tp4_test validate` (four cards bit-identical to
  one), `refiner_test validate | same`, `vdec_test validate`.
- Others: `engine/ref/tools/imgfuzz.cpp` (damaged image files under sanitizers), `scripts/build_threads_test.sh` (our thread
  run-time against libomp), `scripts/mp4_check.py` (a written MP4 against its source frames and PCM).

## What is native and what is not

Native (our C++/HIP): the transformer forward on 1 or 4 GPUs, the refiner on 1, 2 or 4 GPUs, both samplers, the video decoder on
1-4 GPUs, the audio decoder and its resampler (CPU, fp32), the MP4 writer and colour conversion, the text encoder and tokenizer (CPU), prompt
normalisation, the HTTP/WebSocket server and scheduler.
Library code linked statically into the server (by decision): x264 and FFmpeg's AAC encoder (`scripts/build_codecs.sh`).
Reference images are handled natively as well (C072): own PNG and JPEG decoders, Pillow's Lanczos arithmetic and the Wan 2.2
image encoder in fp32 on the CPU. A job runs without any Python process; the PyTorch / Pillow / PyAV paths remain as options and
as the oracle for validation. The server's threads come from our own run-time behind `#pragma omp` (C073), its C++ runtime is
static, and it runs in a 277 MB image that holds only the ROCm runtime libraries (`scripts/build_runtime_image.sh`).
Everything third-party that a job executes is listed in `docs/dependencies.md`.

## Licences of what this builds on
MAGI-2 weights and SandAI's inference code: Apache-2.0. Qwen3.5-27B: Apache-2.0. The ComfyUI fork and comfy-kitchen: GPL-3.0 /
their own licences; they are used unmodified for validation only (the oracle) and are not copied into this repository.
x264 (GPL-2.0-or-later) and FFmpeg's AAC encoder (LGPL-2.1-or-later) are linked into the server binary; their sources are
downloaded by `scripts/build_codecs.sh`, not stored here.
