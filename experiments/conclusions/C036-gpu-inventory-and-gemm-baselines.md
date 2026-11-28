---
id: C036
title: GPU window A: 4x gfx1201 healthy; bf16 GEMM 117-126 TFLOPS (113-116 sustained at the 300 W cap); torch/hipBLASLt INT8 only ~70 TOPS
kind: conclusion
basis: experiment (GPU, torch 2.9.1+rocm7.2.4 in magi2-dev72)
status: settled
date: 2026-11-28
depends_on: -
---

results/gpu_e0_e2_e8.txt, gpu_e5_*.txt. 31.86 GiB per card (31.78 free). Peer access enabled for every pair.
torch bf16 matmul (hipBLASLt): 4096-16384 x 3072-9216 x 3072-8192: 117-126 TFLOPS (~63-66% of the 191 TFLOPS spec); 8192x1280x256 (expert-like) 58 TFLOPS.
torch._int_mm INT8: 69-72 TOPS on the same shapes (bit-exact) -> slower than bf16; library INT8 path is poor on gfx1201 (cf. rocm-libraries #7192). INT8 speed must come from our own (or comfy-kitchen's) WMMA kernels.
fp32 matmul 2.0-2.6 TFLOPS (no fp32 matrix path): fp32-activation semantics are not viable on GPU; GPU numerics are bf16- or int8-based.
Sustained 40 s bf16 load on all 4: 113-116 TFLOPS each, sclk 2.2-2.4 GHz, mclk 1258 MHz, 284-300 W (power-capped), junction 55-76 C.
