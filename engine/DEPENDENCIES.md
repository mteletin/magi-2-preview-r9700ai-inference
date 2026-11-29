# Dependency policy (adopted 2026-11-28)
Principle: we prefer native code we write and statically link, but only on evidence. Every third-party library on a hot path must win a head-to-head benchmark against a native implementation of the same operation, with correctness compared bit-for-bit (integer paths) or against a float64 reference (float paths). Results go in experiments/conclusions with raw output in results/.

## Rules
1. Each candidate dependency gets an entry below: purpose, version, licence, what native alternative we wrote, benchmark result, decision.
2. Decisions are revisited when hardware, toolchain or shapes change.
3. Static linking for our own code and anything we keep; the HIP runtime/driver stack is the unavoidable dynamic dependency.
4. Benchmarks use the model's real shapes (C002) and report best-of-N and spread; GPU numbers only from a planned GPU window.
5. A library may still be kept as a correctness oracle even when it loses on speed.

## Inventory
| Area | Candidate library | Native alternative | Evidence | Decision |
|---|---|---|---|---|
| safetensors/JSON reading | safetensors-cpp, nlohmann/json | mref/safetensors.hpp (mmap, tiny JSON) | works on all shards; no benchmark needed (I/O-bound) | native |
| CPU INT8 GEMM (reference/analysis) | torch._int_mm (oneDNN in torch) | mref gemm_i8_nt_avx2 | C021: native 1.1-1.45 TOPS vs 7-28 GOPS | native; TODO also test oneDNN/FBGEMM standalone |
| CPU FP32 GEMM | torch/oneDNN/OpenBLAS | not written yet | torch fp32 0.87-1.22 TFLOPS (C021) | open |
| Threading (CPU) | OpenMP (libgomp) | own thread pool | not compared | open (OpenMP for now; can link libgomp statically) |
| Hadamard transform | comfy-kitchen kernels, fast-hadamard-transform | mref hadamard (CPU); HIP version TBD | CPU only so far | native on CPU |
| GPU dense W8A8 linear | hipBLASLt (torch), comfy-kitchen HIP int8_linear | own: g8::rotq8 + g8::gemm_i8_v3 (engine/hip/gemm) | C036/C038/C050: torch bf16 117-126 TFLOPS, torch INT8 ~70 TOPS, ck 0.58-10.1 ms vs ours 0.35-9.8 ms on the same cases (ours faster in 7 of 8), bit-exact | native; ck kept as oracle |
| GPU grouped expert GEMM | fork Triton kernel (weight-only int8, bf16 hi/lo) | own HIP pipeline moe8 (engine/hip/gemm/moe_i8_k.hpp) | C051: fork 364 ms per head at 540p (1.9 TOPS-eq) vs ours 6.8-7.6 ms (89-100 TOPS-eq) | native |
| GPU attention | torch SDPA (aotriton), comfy-kitchen int8_attention | own HIP kernels: bf16 v2, INT8 v4/v5 (engine/hip/attn) | C039/C043/C045: SDPA ~48 TFLOPS; ours bf16 84 TFLOPS (0.23%); ours INT8 ~150 TOPS-eq = ck at 540p (1.58% vs 1.59%) | native (adds sink + LSE that ck lacks); ck kept as oracle |
| Multi-GPU comms | RCCL | own P2P/host-staged copies via HIP | none yet (topology C010) | to benchmark |
| Matrix-core intrinsics | rocWMMA | direct __builtin_amdgcn_wmma_* in one header | compile-only C013 | native |
| Refiner (window attention, linears) | fork refiner.py through PyTorch | own: hip/refiner/refiner_k.hpp + the shared GEMM / rotq8 kernels | C067: fork 275-278 s per forward at 128,520 tokens on one card vs ours 14.1 s (19.6x), same memory; ours 0.8 % from fp32, 15.8-16.4 s per forward at 1080p on four cards | native |
| Video decoder (turbo VAE) | fork TurboVAEDecoder through PyTorch / MIOpen | own: hip/vdec/vdec_k.hpp + hip/rt/vdec.hpp (direct bf16 convolution, chunks over four cards) | C068 / C069: fork 136-176 s and 20 GB at 1080p (tiled), 14-24 s at 540p; ours 12.7 s / 14.4 GB and 1.9 s; 59.3 dB against the fork's frames, same distance from fp32 as the fork's own bf16 run | native; the fork's decoder kept as fallback and oracle |
| Audio decoder + resampler | fork AudioOobleckVAE through PyTorch, scipy.signal.resample | own: mref/audio_vae.hpp + mref/resample.hpp (CPU fp32, block GEMM, AVX2 sine, mixed-radix DFT) | C070: 1.3e-6 from the production output (118 dB); 2.2 s for 10 s of audio vs the fork's 7.2 s on this CPU and 1.2 s on a GPU; runs beside the video decode | native; the fork's path kept as fallback and oracle |
| MP4 container, RGB -> YUV | PyAV -> libavformat, libswscale | own: server/mp4.hpp, server/encode.hpp | C071: read back correctly by FFmpeg's demuxer; 0.6 s / 1.7 s per clip against 0.7 s / 3.3 s; fixes the earlier path's 540p frame rate and untagged BT.601 colour | native |
| H.264 and AAC encoders | - | none (operator decision 2026-11-29: library code, statically linked) | x264 build 165, FFmpeg 8.1.3 AAC encoder only (scripts/build_codecs.sh) | library, static |
| Wan 2.2 image encoder (reference images) | fork WanVAE through PyTorch | own: mref/wan_enc.hpp (CPU fp32, block GEMM) | C072: 6e-7 to 2e-6 from the fork's fp32 run, every stage within 1.4e-6; 0.89 s against 1.93 s at 896x512 | own |
| Image files, Lanczos resize | Pillow (libjpeg-turbo, zlib) | own: mref/png.hpp (with inflate), jpeg.hpp, imgfile.hpp, image.hpp | C072: identical to Pillow on 2,301 JPEG and 414 PNG files and on 199 resize cases; 12-megapixel JPEG 0.11-0.22 s against 0.16-0.29 s; fuzzed under sanitizers | own (PNG and JPEG only) |
| Thread pool (run-time behind `#pragma omp`) | libomp (LLVM OpenMP runtime, shared library) | own: engine/rt/threads.cpp (the compiler's 15 entry points on our pool; test engine/rt/threads_test.cpp) | C073: same object files linked either way: image encoder 0.68 s vs 0.67 s, audio decoder 1.23 vs 1.23 s, text encoder 2.54-2.58 vs 2.52-2.55 s, a whole job equal, outputs bit-identical; a region after a quiet period costs 0.2-0.8 ms more (workers sleep after 5 ms, libomp's spin for 200 ms) | own |
| C++ runtime | libstdc++.so, libgcc_s.so | static link | C073 | static |

Full run-time map and the proposed order of replacement: docs/dependencies.md.

