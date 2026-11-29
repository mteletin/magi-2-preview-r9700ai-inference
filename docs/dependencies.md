# Dependency map (first pass, 2026-11-29; item 1 of the proposal done the same day)

What the pipeline loads that we did not write, where, and what replacing it would take. Facts were read off the running system
(`ldd`, package metadata inside the images, the code paths of `engine/server/vae_worker.py`); the "native plan" column is a
proposal with estimates, not something built. Policy and the head-to-head rule: `engine/DEPENDENCIES.md`.

## 1. A job at run time

| stage | whose code | third-party code it executes |
|---|---|---|
| HTTP + WebSocket server, scheduler, JSON, SHA-1 / base64, safetensors reader and writer | ours (C++) | C and C++ standard libraries |
| prompt normalisation, tokenizer, Qwen3.5-27B text encoder (CPU, AVX2) | ours (C++) | OpenMP runtime (`libomp` from ROCm's LLVM in `magi2d`, `libgomp` in the command-line tools) |
| MAGI-2 preview transformer, sampler (4 GPUs) | ours (HIP C++ kernels + host code) | HIP runtime and what it loads (section 3) |
| refiner (4 GPUs) | ours | the same |
| reference image -> latent | fork (Python) | Pillow (file decoding, Lanczos resize), PyTorch (Wan 2.2 encoder), NumPy, safetensors |
| video latent -> frames | ours since magi2d 0.4 (HIP kernels, C069); the fork's decoder is only a fallback | the HIP stack |
| audio latent -> waveform | fork (Python): Stable Audio Open decoder | PyTorch, SciPy (`signal.resample`, 51.2 kHz layout -> 44.1 kHz) |
| frames + waveform -> MP4 | `vae_worker.py` | PyAV 18.1 -> FFmpeg libraries (libavcodec 62 with libx264 and its AAC encoder, libavformat) |

The reference-image, audio and MP4 rows run in one Python side-process. Its environment is the `magi2-oracle` image: Python 3.12,
142 installed distributions, 5.9 GB of site-packages (torch 2.9.1+rocm7.2.4, numpy 2.4.6, scipy 1.17.1, pillow 12.2.0, av 18.1.0,
safetensors 0.8.0, comfy-kitchen 0.2.42, the ComfyUI fork at b7e50fb mounted read-only).

Cost of those rows per job, measured: reference image about 2 s; audio decode 2.4 s; H.264 + AAC + MP4 3.3 s at 1080p. Before the
native video decoder the decode stage was 20-24 s at 540p and 136-176 s at 1080p (C068); now 3.3 s and 18.6 s (C069).

## 2. What `magi2d` links (ldd, inside the image)

`libamdhip64.so.7`, `libomp.so`, `libstdc++.so.6`, `libm`, `libgcc_s`, `libc`; through libamdhip64: `libhsa-runtime64.so.1`,
`librocprofiler-register.so.0`, `libdrm`, `libdrm_amdgpu`, `libelf`, `libnuma`, `libz`, `libzstd`.
No BLAS, no MIOpen, no rocWMMA, no HTTP / JSON / tokenizer / safetensors library.
Command-line CPU tools (`te_encode`, `refiner_validate`, ...): `libstdc++`, `libgomp`, `libm`, `libgcc_s`, `libc`.

## 3. The GPU stack under HIP (not replaceable by application code)

ROCm 7.2.4: HIP runtime (CLR) -> ROCr (`libhsa-runtime64`) -> kernel driver `amdgpu` / KFD (`/dev/kfd`, `/dev/dri`) -> GPU firmware.
We use: device memory, streams and events, host <-> device copies, kernel launch. Kernels are compiled offline by `hipcc`
(AMD clang 22, ROCm 7.2.4) to gfx1201 code that is embedded in the binary.

## 4. Build time and validation only

- Build: `hipcc` (server and GPU tools), `g++` 13.3 (CPU tools), `make`; `scripts/gen/gen_unicode_tables.py` generated a header
  that is committed.
- Validation only, never in a job's path: the fork + PyTorch as the oracle (`oracle/`), comfy-kitchen as a kernel oracle.
- Data: weights from Hugging Face (appmana/MAGI-2-preview-int8 incl. the refiner and both VAEs, appmana/Qwen3.5-27B-int8,
  Comfy-Org/stable-audio-open-1.0); tokenizer files are in `engine/assets/`.
- Packaging: Docker (images `magi2-dev72` for building, `magi2-oracle` for running because of the Python side-process).

## 5. Proposal: order of replacement

Estimates are reasoning from the shapes involved; each item would be validated against the fork's output like the engine was.

| # | replace | with | why this order | size of the work |
|---|---|---|---|---|
| 1 | turbo video decoder (PyTorch) | DONE (C069): direct convolution on the bf16 matrix cores, chunks spread over the four cards | 1080p: 12.7 s instead of 136-176 s; 540p: 1.9 s instead of 20-24 s; as accurate as the fork's production path | open: fused norm, register prefetch, two cards sharing a chunk |
| 2 | audio decoder (PyTorch) + resampler (SciPy) | CPU or HIP: 1-D convolutions with Snake activations in fp32; FFT resampling as `scipy.signal.resample` does it | audio is the priority of this project: owning this stage end to end matters more than its 3 s | medium; needs our own FFT of non-power-of-two length |
| 3 | Wan 2.2 image encoder (PyTorch) | the convolution kernel of item 1 (it would need an fp32-accurate variant: the reference encodes in fp32), one frame | removes the last use of PyTorch (then no Python in a job) | medium once item 1 exists |
| 4 | Pillow: image file decoding and Lanczos resize | own PNG and JPEG decoders + Pillow's resampling arithmetic | small inputs, but exact resize arithmetic matters for matching the reference | medium (two file formats; which others does the dispatcher send?) |
| 5 | PyAV / FFmpeg: H.264, AAC, MP4 | own MP4 writer (small). For the codecs: see below | - | muxer small; encoders see below |
| 6 | OpenMP runtime | own thread pool in the host code | removes `libomp` / `libgomp` | small |
| 7 | dynamic `libstdc++` / `libgcc` | static link flags | one binary + the ROCm runtime | trivial |
| 8 | Docker image with Python | the binary on the host (or a minimal image with only the ROCm runtime) | possible after items 1-5 | small |

The one place where "write it ourselves" is not what I would recommend: the **H.264 and AAC encoders**. x264 is a product of
many years of tuning, an own encoder would be worse at the same bitrate for a long time, and AAC touches the audio quality this
project cares most about. Options: (a) statically link libx264 and FFmpeg's AAC encoder into the binary (GPL / LGPL code in the
binary, no Python, no shared libraries); (b) use the cards' hardware encoder (another vendor library); (c) write simple encoders
and accept larger files for the same quality. This is a decision for the operator.

Not proposed: going below HIP (driving the driver directly). It would replace a stable interface with an unstable one for no
measurable gain: uploads already run at the bus's speed and kernel launches are not a bottleneck.

## 6. What "no dependencies" can mean here

After items 1-7 a job would execute: our binary, the C library, the ROCm runtime + kernel driver, and (by decision) the two
codec libraries or our own encoders. No Python, no PyTorch, no ComfyUI code, no BLAS / MIOpen.
