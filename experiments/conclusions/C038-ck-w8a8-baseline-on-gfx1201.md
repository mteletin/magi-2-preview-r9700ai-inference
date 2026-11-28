---
id: C038
title: comfy-kitchen HIP W8A8 ConvRot linear on gfx1201: 160-203 TOPS-eq end to end, 1.3-1.7x torch bf16; error 0.88% (matches CPU emulation)
kind: conclusion
basis: experiment (GPU 0, real layer weights)
status: settled; this is the library baseline our kernel must beat
date: 2026-11-28
depends_on: C036 C016
---

results/gpu_e2_ck_int8.txt. comfy-kitchen 4d0a996 built from source for gfx1201 (COMFY_HIP_ARCHS=gfx1201, nanobind 2.9.2) into /root/magi2/venvs/ck-target; has_wmma() True.
Includes per-call online Hadamard rotation + per-row INT8 quantisation + WMMA INT8 GEMM + scale epilogue, bf16 in/out.
qkv 9216x3072: 198-203 TOPS-eq (1.67-1.72x bf16); proj 3072x3072: 164-172 (1.44-1.57x); shared fc1 2560x3072: 162-165 (1.30-1.42x); dense down 3072x8192: 178-186 (1.67-1.72x). M = 4096 / 16384 / 32768.
Relative error vs fp32 reference: W8A8 0.88-0.94%, bf16 0.23%.
Library quirk: its nanobind binding rejects bias=None with nanobind 2.9.2 (optional ndarray without .none()); passing a zero bias works.
Implications: real INT8 gain over bf16 for big linears is ~1.5-1.7x (fits A004's 1.5-2x range). Experts (K=256, small M per expert) are not covered by this kernel; the fork uses Triton for them.
