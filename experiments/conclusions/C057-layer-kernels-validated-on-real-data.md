---
id: C057
title: Every stage of a MAGI-2 layer now runs on the GPU and matches the CPU reference stage by stage on real data (MoE layer 20, modality-dense layer 0, both adapters); what remains per stage is bf16 storage noise (0.2%) or W8A8/INT8 quantisation noise (0.2-1.2%)
kind: conclusion
basis: experiment (one R9700; real weights; real activations dumped from the validated CPU reference at 4,915 tokens: 256x144, 10 s, prompt sp_en_barista, sigma 0.99986)
status: settled for single-layer correctness; whole-model forward on GPU not built yet
date: 2026-11-28
depends_on: C050 C052 C054 C045 C046
---

Code: engine/hip/layer/layer_k.hpp (kernels), engine/hip/layer/layer_test.hip (harness), engine/ref/tools/magi2_layer_dump.cpp (CPU dump of every stage).
Raw output: results/gpu_layer_test_L20.txt, results/gpu_layer_test_L00.txt.

Method: teacher forcing. Each kernel gets the CPU reference's input for that stage (rounded to bf16, the engine's activation format) and is compared with the CPU reference's fp32 output, so every number isolates one kernel. Error = relative L2, per token modality (video / audio / text).

Layer 20 (MoE), v2 kernels (C058) with per-group activation scales (C059):
| stage | video % | audio % | text % | what the number is |
|---|---|---|---|---|
| mHC logits + coefficients (sigmoid, Sinkhorn x20) | coefficients max diff 2e-4, rms 1.5e-5 | | | noise of the bf16 state itself (C058) |
| branch input + RMSNorm | 0.23 | 0.21 | 0.19 | bf16 rounding in and out |
| attention gate logits | 0.04 | 0.04 | 0.06 | |
| QKV projection | 0.37 | 0.47 | 0.55 | W8A8 |
| q/k norm + RoPE (bf16 variant) | 0.23 | 0.23 | 0.23 | bf16 rounding |
| attention, bf16 kernel | 0.36 | 0.25 | 0.26 | |
| attention, INT8 + Hadamard-128 (fused q/k prep) | 0.88 | 0.78 | 0.92 | INT8 scores and values |
| gate + output projection | 0.68 | 0.66 | 0.66 | W8A8 (1.29 / 1.19 / 1.25 with per-row scales) |
| connect (4x4 stream mix + branch output) | 0.22 | 0.22 | 0.21 | bf16 rounding |
| split linear | 0.65 | 0.61 | 0.69 | W8A8 |
| routed experts, CPU's routing decisions | 0.79 | 1.09 | 1.04 | fused W8A8 expert kernel, 12 heads |
| merge linear | 0.66 | 0.67 | 0.69 | W8A8 (1.36 / 1.23 / 1.16 with per-row scales) |
| shared expert (fc1, SwiGLU7, fc2) | 0.98 | 1.56 | 1.19 | two W8A8 linears |
| modality-specific shared expert | 0.86 | 0.98 | 0.85 | two W8A8 linears |
| MLP branch sum (3 terms) | 0.75 | 0.87 | 0.84 | |

Routing on the GPU from the CPU's own router input (rounded to bf16): 98.7 / 99.1 / 99.3 % of (token, head) top-6 sets identical. The 1% that flip are the known knife-edge decisions (C031): rounding the router input to bf16 is enough.

Layer 0 (modality-dense, three weight copies per linear and per norm): QKV 0.21 / 0.21 / 0.33; INT8 attention 0.97 / 0.30 / 1.15; gate + proj 0.29 / 0.18 / 0.40; up/gate 3072->16384 with SwiGLU7 in the GEMM epilogue 0.34 / 0.34 / 0.85; down 8192->3072 0.21 / 0.45 / 0.52.
Adapters: pre-adapter (embedders + time embedding, fp32 math, bf16 out) 0.15 / 0.16 / 0.17; post-adapter (final RMSNorm + linear, fp32-exact weights, fp32 velocity out) video 0.08, audio 0.05.

Whole layer chained on the GPU (only x_in comes from the CPU; every later input is GPU-produced), error of the stream state after the layer:
| | video % | audio % | text % |
|---|---|---|---|
| layer 20 (MoE), v1 kernels, per-row scales | 1.53 | 1.21 | 0.63 |
| layer 20 (MoE), v2 kernels, per-group scales | 1.32 | 1.07 | 0.58 |
| layer 0 (dense), v1 | 0.49 | 0.79 | 0.46 |
| layer 0 (dense), v2 | 0.41 | 0.58 | 0.40 |
In the chained MoE layer 94-96% of top-6 sets match the CPU and the MLP branch output differs by 5.0 / 4.8 / 2.9 %: that is routing flips, not kernel error (with the CPU's routing decisions the same experts are within 0.8-1.1%). Replacing INT8 attention by the bf16 kernel moves the chained v1 result only from 1.53 to 1.46 (video), far less than the routing flips do.

Limits: one prompt, one noise level (first step), two layers, 4,915 tokens. Mid-trajectory inputs and the 36 other layers are covered only by the full forward, which is the next step.
