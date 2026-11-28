---
id: C039
title: Attention per GPU (6 heads x 128): torch SDPA bf16 only 43-48 TFLOPS; comfy-kitchen INT8 attention 145-168 TOPS-eq (3.4-3.5x), error 1.5-1.6% vs 0.24%
kind: conclusion
basis: experiment (GPU 0)
status: settled
date: 2026-11-28
depends_on: C036
---

results/gpu_e7_attention.txt. S = 14.6k / 51.2k / 115.5k: SDPA (flash/efficient backends allowed) 15.4 / 169.5 / 846.7 ms; ck int8_attention (signed INT8 QKV, uint8 P, block-Hadamard, fp32 softmax) 4.5 / 47.8 / 246.2 ms.
Error vs fp32 on 256 query rows: SDPA 0.23-0.24%, ck INT8 1.46-1.64%. No sink support in ck's kernel (sink = exact rescale of the output by 1/(1+exp(sink-LSE)), needs the LSE).
Attention at 540p+ is the dominant cost; this kernel class (and our own) is the main speed lever.
