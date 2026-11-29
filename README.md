# ai-tlt-magi2

Sand AI **MAGI-2 Preview** (114B-parameter MoE video+audio diffusion transformer) on one box with four AMD Radeon AI PRO R9700
(gfx1201, ROCm 7.2), through our own compiled engine: INT8 weights and activations, hand-written HIP kernels, one forward split
across all four cards, and a job server in front of it.

Status (2026-11-29): text-to-video+audio and image-to-video at 896x512, 10 s, 100 steps in about 16 minutes per clip
(9.1-9.6 s per sampler step), 15 GB of VRAM per card; the refiner to 1920x1088 at 25 fps adds about 3.2 minutes (refiner 172 s and
decode 19 s, both on the four cards).

## What is in here

| path | what |
|---|---|
| `engine/hip/` | GPU kernels (HIP C++, compiled offline for gfx1201): INT8 GEMM with online Hadamard rotation, fused MoE expert kernel, INT8 attention, layer glue; `rt/engine1.hpp` (single GPU), `rt/engine4.hpp` (four GPUs), `rt/sampler.hpp` (flow-UniPC), `refiner/` + `rt/refiner.hpp` + `rt/refine.hpp` (the 1080p refiner on 1, 2 or 4 GPUs), `vdec/` + `rt/vdec.hpp` (the video decoder: direct bf16 convolution, chunks over the cards), tools `sample_gpu`, `refine_gpu`, `forward_test`, `tp4_test`, `refiner_test`, `vdec_test` |
| `engine/server/` | `magi2d`: the job server (HTTP + WebSocket written in plain C++, scheduler with per-user fairness, the whole pipeline in one process) and `vae_worker.py` (the three VAE stages that still run PyTorch) |
| `engine/ref/` | header-only C++ reference on the CPU (`mref`): the model itself, its refiner, the video decoder and the audio decoder (validated against the authors' code), the Qwen3.5-27B text encoder, the tokenizer, prompt normalisation; tools and tests |
| `engine/assets/` | tokenizer files (Qwen, Apache-2.0) |
| `oracle/` | scripts that run the model authors' own PyTorch code as the golden reference |
| `scripts/` | build/run helpers (`scripts/gpu`, `scripts/server`), analysis, generators |
| `experiments/` | the research record: `assumptions/`, `suppositions/`, `conclusions/` (C001-C071), each entry marked as established fact, reasoning or experiment |
| `docs/` | API reference (`server-api.md`), the contract with the Mobvision dispatcher, the dependency map (`dependencies.md`) |
| `PLAN.md`, `RESEARCH.md`, `SOURCES.md`, `engine/DESIGN-NOTES.md` | plan and status log, research notes, sources, design as built |
| `results/` | raw outputs of the experiments quoted in the conclusions |
| `docs-cache/` | local copies of the online sources we relied on (hashes and URLs in `MANIFEST.tsv`) |

Not in the repository (see `.gitignore`): model weights (Hugging Face cache), generated clips and latents (`runs/`, `server/`),
third-party source trees (`src/`: the ComfyUI fork at b7e50fb and comfy-kitchen at 4d0a996, see `SOURCES.md`), build products,
cached PDFs, and the large raw profiling dumps.

## Run it

Prerequisites on the box: docker images `magi2-dev72` (ROCm 7.2 + hipcc; `engine/docker`) and `magi2-oracle` (the same plus
PyTorch and the fork's dependencies; `oracle/docker`), the weights in `/root/huggingface_cache` (appmana/MAGI-2-preview-int8,
appmana/Qwen3.5-27B-int8, Comfy-Org/stable-audio-open-1.0; the refiner is `diffusion_models/magi2_refiner_int8_convrot.safetensors`
of the first), the fork checked out at `src/fork-master`.

```
scripts/build_codecs.sh           # once: x264 and the AAC encoder as static libraries (third_party/codecs)
engine/server/build.sh            # compile magi2d
scripts/server/start.sh           # start it (container "magi2d", port 8192); all four GPUs must be free
curl -s localhost:8192/api/v1/status
curl -s -X POST localhost:8192/api/v1/jobs -d '{"user_id":"me","prompt":"A news anchor says: \"Good evening.\" Quiet studio."}'
curl -s localhost:8192/api/v1/jobs/<job_id>          # state, step, position, output
curl -s -o clip.mp4 localhost:8192/api/v1/jobs/<job_id>/video
scripts/server/stop.sh
```
Add `"refine":true` to a job for 1920x1088, or `curl -X POST localhost:8192/api/v1/jobs/<job_id>/refine` to refine a finished one.
API: `docs/server-api.md`. Without the server, one job from the command line: `scripts/generate.sh <name> "<prompt>" [--image f]`;
refining its latents: `engine/hip/rt/refine_gpu` (usage in the source), then `scripts/gpu/decode_native.sh <name> 0,1,2,3 --fps25`.

Tests: `make -C engine/ref test`, `engine/ref/build/tok_test`, `prompt_test`, `te_encode check` (CPU, against the fork);
`engine/hip/rt/forward_test` (GPU vs CPU reference per layer), `tp4_test validate` (four GPUs bit-identical to one);
`engine/ref/build/refiner_validate check` (CPU refiner against the fork's dump), `engine/hip/rt/refiner_test validate | same`
(GPU refiner against the CPU reference; 1, 2 and 4 cards bit-identical); `engine/ref/build/vdec_validate check` and
`engine/hip/rt/vdec_test validate` (video decoder, CPU and GPU, against the fork's dump); `engine/ref/build/adec_validate check`
(audio decoder and resampler against the fork's dump); `scripts/mp4_check.py` (a written MP4 against its source frames and PCM);
`scripts/server/test_comfy_flow.py`, `test_native_api.py`, `test_refine.py` (live server).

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
their own licences; they are used unmodified at run time (oracle, VAE stages) and are not copied into this repository.
