# MAGI-2 on 4x R9700 - source registry (2026-11-28)

Evidence levels: VERIFIED = read/measured by us here; AUTHOR-CLAIM = statement in upstream code/docs, not reproduced; REPORTED = third-party web source; UNTESTED.

## Local state
| Item | Value |
|---|---|
| Host | 4x Radeon AI PRO R9700 (gfx1201, 31.9 GiB each), 251 GiB RAM, 261 GB free disk at start (before 115.5 GB download) |
| Weights | appmana/MAGI-2-preview-int8 rev 14bd09837669a3921cb4c7d530ab5c20085d4097 (HF lastModified 2026-11-13), diffusion_models/magi2_preview_int8_convrot-0000{1..3}-of-00003.safetensors + index, in /root/huggingface_cache/hub (sizes match the Hub listing byte for byte; SHA256 not yet checked against SHA256SUMS) |
| Also in the cache (same snapshot; stated as not downloaded on 2026-11-28, fetched since) | diffusion_models/magi2_refiner_int8_convrot.safetensors (6,797,335,679 bytes, 625 tensors; used by the refiner engine, C067), vae/magi2_turbo_vae.safetensors, vae/magi2_wan2.2_vae_fp32.safetensors; appmana/Qwen3.5-27B-int8 (text encoder); Comfy-Org/stable-audio-open-1.0 (audio VAE) |
| Code (read only, never executed) | /root/magi2/src/fork-master, fork-mps, ck-src, ck-wheel |
| Strata/DeepSeek | container ds-strata. Engine had died 2026-11-27 18:56 EET (GPU page fault on amdgpu 06:00.0, front-end stayed up and reported unhealthy). Restarted 2026-11-28 via `strata launch --stop/--preset vis1`; healthy, 4 GPUs ~32 GB used each. Cause of the fault unknown. |

## Upstream sources
| Source | Revision | What we took from it | Level |
|---|---|---|---|
| huggingface.co/appmana/MAGI-2-preview-int8 (README, index, safetensors headers, comfy_quant tensors) | 14bd0983 | 2695 tensors, 40 layers, 115.55 GB; routed experts 109.96 GB (95.2%); format int8_tensorwise + convrot, group 256; MoE banks num_experts 3072, top_k 6, route_scale 4.9; dense weights stay INT8 with per-output-channel F32 scales; norms/routers/mhc params BF16/F32 | VERIFIED |
| README weight-error table (expert banks mean 0.73%, dense mean 0.94%) | same | author sampling over 8 layers; says "full-size generation results will be added once validated" | AUTHOR-CLAIM |
| github.com/hiddenswitch/forks-pip-and-uv-installable-ComfyUI branch master | b7e50fb0a73b7c586ddcfbf85a62c10126816323 (2026-11-21) | MAGI-2 model code (comfy/ldm/magi2), quant formats, int8 gate, pins comfy-kitchen==0.2.42 | VERIFIED (read) |
| github.com/Comfy-Org/comfy-kitchen | 4d0a99666d7a3ca7ec5161364e0c561dc968eb46 (2026-11-27); wheel 0.2.42 py3-none-any sha256 20f4668e... matches fork lock | HIP backend: gfx1200/gfx1201 in wmma_gfx12; iu8 and iu4 WMMA builtins; int8_linear, convrot_w4a4_linear, w4a8_int8_linear, int8 sage attention; no hipBLAS/hipBLASLt; builds from source on ROCm | VERIFIED (read) |
| gemm_int8.hip comments | same | "R9700, ROCm 10.1 sweep", 1590 ops/CU/clk vs peak 2048; 7-10% ahead of prior kernel at M 1024-41713 | AUTHOR-CLAIM |
| AMD R9700 spec page | - | BF16 191, FP8 383, INT8 383, INT4 766 TFLOPS/TOPS dense | REPORTED |
| gpuopen WMMA guide RDNA4 part 2 | - | FP16/INT8/INT4 share fragment layout | REPORTED |
| vLLM forum: native FP8 WMMA on RDNA4 | - | FP8 unused by default in vLLM on R9700 (framework gap, not hardware) | REPORTED |
| ROCm/TransformerEngine #359 | - | FP8 autocast rejects gfx1201 | REPORTED |
| ROCm/rocm-libraries #7192 | - | rocBLASLt loads gfx1200 Tensile file on R9700 (relevant to hipBLASLt paths, which comfy-kitchen avoids) | REPORTED |
| ROCm Kimi-K2.5 W4A8 blog; arXiv 2601.16536 | - | W4A16 runs on BF16 units; W4A8 can use INT8 units; W4A16 gain capped ~1.5x | REPORTED |
| vLLM RDNAHybridW4A16LinearKernel docs | - | gfx11/12 W4A16 path exists (HIP skinny + Triton) | REPORTED |
| Community brief (pasted 2026-11-27) | - | sizes, 100/5 steps, consumer-GPU timings (640x480 16 steps ~612 s cold) | REPORTED, unverified |

## Corrections to earlier statements
- Earlier "dequantise-then-BF16 is the realistic path" was based on web search only; the fork's source shows native INT8 WMMA kernels exist for gfx1201 (not yet executed by us).
- Earlier "GPUs idle" reading was a symptom of the dead DeepSeek engine, not a free machine.

- 2026-11-28: SandAI-org/MAGI-2-preview (GitHub, main) source files read for the text encoder and reference images, cached in docs-cache/sandai-src/ (hashes in docs-cache/MANIFEST.tsv): inference/model/qwen35.py (tokenizer pattern, prompt flattening, hidden_states[-3], <Figure k> pooling), inference/pipeline/inference_engine.py (reference hint, image letterboxing, image map), inference/pipeline/preview_data_proxy.py (token order, positions, per-token time), prompt_enhancement/pe_markdown.py, configs. Licence Apache-2.0 (LICENSE cached).
## Encoder libraries linked into the server (2026-11-29, scripts/build_codecs.sh; sources in third_party/src, not in the repository)
| Library | Source | SHA-256 of the tarball | Build | Licence |
|---|---|---|---|---|
| x264 | https://code.videolan.org/videolan/x264/-/archive/stable/x264-stable.tar.bz2 (stable branch, X264_BUILD 165) | 740126cb48549ca4e2f09b4ae13beed592d5b54744044e38f28662fd96d0ba56 | static, 8-bit 4:2:0 only, no CLI | GPL-2.0-or-later |
| FFmpeg 8.1.3 | https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz | 7138d28c96d9d3e3af4ee3d8cad72741f8ffb40da90c1112235dea3ecd3178a3 | --disable-everything --enable-encoder=aac, libavcodec + libavutil only, static | LGPL-2.1-or-later |
Player behaviour on untagged colour (C071): FFmpeg colorspace wiki and ticket 4978 (default RGB -> YUV matrix is BT.601, output untagged); W3C public-web-and-tv 2018-06 (Chrome and Firefox: BT.709 for HD, BT.601 for SD, 1024x576 counted as HD); Mozilla bug 1237562; Mux blog 2020-07-29. Level: REPORTED.
- 2026-11-29 (C072): source files read for the reference-image path, cached in docs-cache/ (hashes in MANIFEST.tsv): Pillow 12.2.0 (github.com/python-pillow/Pillow, tag 12.2.0) src/libImaging/Resample.c, Convert.c, Unpack.c, Paste.c, JpegDecode.c and src/PIL/Image.py, ImageOps.py, JpegImagePlugin.py, PngImagePlugin.py; libjpeg-turbo 3.1.4.1 (github.com/libjpeg-turbo/libjpeg-turbo, tag 3.1.4.1; the version inside the Pillow wheel of the oracle image) src/jidctint.c, jdsample.c, jdcolor.c, jdcolext.c, jdhuff.c, jdphuff.c, jdmarker.c, jdcoefct.c, jdmaster.c, jdapimin.c, jdinput.c, jdmainct.c, jutils.c. Formats from memory of the standards, checked by test files: PNG (W3C PNG specification), DEFLATE / zlib (RFC 1951 / 1950), JPEG (ITU-T T.81), EXIF orientation (tag 0x0112).
- 2026-11-29 (C073): the OpenMP run-time interface was read from the compiler's own sources, ROCm/llvm-project tag rocm-7.2.4 (the LLVM that hipcc is), openmp/runtime/src/kmp_csupport.cpp, kmp_sched.cpp, kmp_dispatch.cpp, kmp_runtime.cpp, kmp.h; cached as docs-cache/llvm-openmp-roc724-* (hashes in MANIFEST.tsv). Licence of those files: Apache-2.0 with LLVM exceptions; engine/rt/threads.cpp is written from the interface, no code copied.