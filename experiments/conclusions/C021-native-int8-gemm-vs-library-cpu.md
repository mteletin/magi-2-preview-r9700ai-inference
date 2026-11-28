---
id: C021
title: Native AVX2 INT8 GEMM: 1.1-1.45 TOPS, bit-exact, 50-190x faster than torch._int_mm here
kind: conclusion
basis: experiment (CPU, 24 threads, Threadripper PRO 3945WX)
status: settled for these two implementations
date: 2026-11-28
depends_on: C015
---

results/gemm_i8_native_cpu.txt and results/gemm_i8_torch_cpu.txt. Shapes 1024x3072x3072, 1024x1280x256, 1024x256x1280, 4096x1280x256, 2048x9216x3072.
mref gemm_i8_nt_avx2 (int16 widen + vpmaddwd, 2x4 micro-tile, 64-row W panels): 1076-1455 GOPS, bit-exact vs naive (4-8x faster than the auto-vectorised naive loop).
torch 2.9.1+rocm7.2.4 (container) torch._int_mm on CPU: 7.4-27.9 GOPS (no fast int8 CPU path in this build); fp32 matmul 875-1223 GFLOPS.
Limits: only the library available here was tested; oneDNN/FBGEMM/OpenBLAS used directly might be much faster than torch's int8 path. Zen2 lacks VNNI, so INT8 on this CPU is at best ~fp32 speed; estimated int16-madd peak ~2.9 TOPS (reasoning), we reach ~50%.
