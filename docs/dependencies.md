# Dependency map (first pass, 2026-11-29; items 1-5 of the proposal done the same day: no Python in a job)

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
| reference image -> latent | ours since magi2d 0.7 (C072): PNG and JPEG decoders, Pillow's Lanczos arithmetic, the Wan 2.2 image encoder (CPU, fp32) | OpenMP runtime |
| video latent -> frames | ours since magi2d 0.4 (HIP kernels, C069); the fork's decoder is only a fallback | the HIP stack |
| audio latent -> waveform | ours since magi2d 0.5 (CPU, fp32, C070): decoder and Fourier resampler; the fork's path is only a fallback | OpenMP runtime |
| frames + waveform -> MP4 | ours since magi2d 0.6 (C071): colour conversion and MP4 writer | x264 and FFmpeg's AAC encoder, statically linked (operator decision) |

Since magi2d 0.7 no row runs in Python: with the default options the server starts no side-process and runs in the image
without the Python stack. The earlier paths remain selectable (`--ref-encoder torch`, `--video-decoder torch`,
`--audio-decoder torch`, `--muxer pyav`); they need the `magi2-oracle` image: Python 3.12, 142 installed distributions, 5.9 GB of
site-packages (torch 2.9.1+rocm7.2.4, numpy 2.4.6, scipy 1.17.1, pillow 12.2.0, av 18.1.0, safetensors 0.8.0, comfy-kitchen
0.2.42, the ComfyUI fork at b7e50fb mounted read-only). That image stays the oracle for validation.

Cost of those rows per job, measured: reference image about 2 s in the side-process, now 0.9 s for an 896x512 reference (C072); H.264 + AAC + MP4 0.7 s at 540p and 3.3 s at 1080p. Before the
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
| 2 | audio decoder (PyTorch) + resampler (SciPy) | DONE (C070): CPU, fp32, 118 dB below the signal against the production output; runs while the cards decode the video | audio is the priority of this project: this stage is now ours end to end | open: 2.2-2.9 s could be trimmed (0.67 TFLOPS on the CPU) |
| 3 | Wan 2.2 image encoder (PyTorch) | DONE (C072): CPU, fp32, our GEMM; for one frame the video encoder is a 2D network | 6e-7 to 2e-6 from the fork's fp32 run (the fork's GPU run is 1e-6 from its CPU run); 0.9 s against 1.9 s | - |
| 4 | Pillow: image file decoding and Lanczos resize | DONE (C072): own PNG (with inflate) and JPEG decoders, EXIF orientation, Pillow's resampling arithmetic | identical to Pillow on 2,715 test files and 199 resize cases; 1.1 million damaged files under sanitizers | open: other formats (WebP, HEIC, AVIF are refused with a reason) |
| 5 | PyAV / FFmpeg: H.264, AAC, MP4 | DONE (C071): own MP4 writer and colour conversion; x264 + FFmpeg's AAC encoder as static libraries (scripts/build_codecs.sh) | removes Python from every job; fixed the 540p frame rate and the missing colour tags of the earlier path | - |
| 6 | OpenMP runtime | own thread pool in the host code | removes `libomp` / `libgomp` | small |
| 7 | dynamic `libstdc++` / `libgcc` | static link flags | one binary + the ROCm runtime | trivial |
| 8 | Docker image with Python | the binary on the host (or a minimal image with only the ROCm runtime) | half done: the server runs in the build image, which has no part in a job beyond the ROCm runtime; a minimal image is not built | small |

Decided by the operator on 2026-11-29: the encoders stay library code, statically linked (option a below).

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
## 7. State after items 1-5 (2026-11-29, magi2d 0.7)
A job executes: our binary; the C / C++ / OpenMP runtime libraries; the ROCm runtime and kernel driver; x264 and FFmpeg's AAC
encoder inside the binary (by decision). No Python process, no PyTorch, no Pillow, no PyAV, no ComfyUI code.
Open: items 6, 7 and the minimal image of item 8; image formats beyond PNG and JPEG.

## 8. Earlier note, after items 1 and 2: what a job still ran that was not ours
- Every job: the MP4 writer (PyAV -> FFmpeg: libx264, AAC encoder, MP4 muxer) in the Python side-process, 0.7-3.3 s. This is item 5; with the operator's decision it becomes statically linked FFmpeg / x264 code called from the server, plus our own or FFmpeg's muxer. It is also where the audio bitrate gets chosen (now AAC-LC at 128 kb/s, about 24 dB waveform SNR: C070).
- Jobs with reference images: Pillow (file decoding, Lanczos) and the Wan 2.2 image encoder in PyTorch, about 2 s (items 3 and 4).
- When both are done the Python side-process, the `magi2-oracle` run-time image and its 5.9 GB of packages are no longer needed to run jobs.
