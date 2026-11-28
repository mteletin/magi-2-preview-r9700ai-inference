---
id: C058
title: The non-GEMM "glue" of a layer is bound by memory bandwidth (620 GB/s), not arithmetic; fusing it into fewer sweeps over the stream state cuts it from 54 ms to 24.5 ms per layer at 540p on one GPU
kind: conclusion
basis: experiment (one R9700, 57,651 tokens, random data, mean of 5 runs) + reasoning for the pass counts
status: settled for the kernels built; mhc_step is still 40% above its bandwidth floor
date: 2026-11-28
depends_on: C057
---

results/gpu_layer_test_L20.txt (section "glue kernels at 57651 tokens").
The stream state is [T][4][3072] bf16 = 1.42 GB at 57,651 tokens. Reading it once (row rms) takes 2.28 ms = 620 GB/s, i.e. the card's memory bandwidth. Every v1 glue kernel except the logit GEMM ran at that limit:
| v1 kernel | ms | traffic |
|---|---|---|
| row rms over 12288 | 2.28 | read state |
| mHC logits [T,12288]x[24,12288], fp32-exact (3 bf16 parts) | 9.6 | read state |
| mHC coefficients | 0.06 | |
| branch input + RMSNorm | 2.97 | read state, write 0.35 GB |
| connect, in place | 5.75 | read + write state, read branch output |
| gate logits | 0.91 | |
| q/k per-head RMSNorm + RoPE | 2.96 | |
| Q and K INT8 prep (two kernels) | 3.14 | |
| interleaved SwiGLU7 2560->1280 / 16384->8192 | 0.74 / 4.65 | |
| rotate + quantise 3072 (one per consuming linear) | 0.90 | |
v1 glue per MoE layer (same accounting as v2 below): 54.0 ms.

v2 (layer_k.hpp, second half):
- mhc_step: connect of the previous branch + row rms + logits of the NEXT branch + its coefficients in one sweep (workgroup = 64 rows; per 64-channel block the threads mix and write back the 4 streams, park the new values in LDS, and 8 waves run the logit WMMAs from LDS). 7.2 ms instead of 2.28 + 9.6 + 0.06 + 5.75 = 17.7 ms. Bandwidth floor for its traffic (3.2 GB) is 5.1 ms.
- bin_rotq8: branch input + RMSNorm + gain + ConvRot rotation + INT8 in one wave per row; the codes are shared by every linear that reads the normalised branch input (QKV; split, shared fc1, modality fc1; up/gate). 2.67 ms (3.28 ms when it also writes the bf16 copy the gate GEMM needs) instead of 2.97 + up to 4 x 0.90.
- qk_prep_i8: q/k norm + RoPE + Hadamard-128 + INT8 straight from the QKV output. 3.34 ms instead of 2.96 + 3.14.
- SwiGLU7 moved into the GEMM epilogue (interleaved pairs sit next to each other in a lane's accumulator): the 2560- and 16384-wide intermediates never reach memory.
- f32 -> bf16 by bit arithmetic (g8::f2bf): 2 VALU instructions per value instead of 5 (the language cast also quiets NaNs); results identical, bit-exact GEMM checks unchanged.
v2 glue per MoE layer = 2 x mhc_step + 2 x bin_rotq8 + gates + qk_prep_i8 = 24.5 ms (2.2x less). State passes per branch: 3 (read + write in mhc_step, read in bin_rotq8) instead of 5.

Precision of the mHC logit weights (CPU experiment on the real state: scripts/analysis/mhc_phi_parts.py, results/mhc_phi_parts.txt; the checkpoint's phi is true fp32, not bf16-representable):
| weights | coefficient error rms | max |
|---|---|---|
| noise the bf16 STATE already causes | 1.1e-5 .. 1.9e-5 | 0.8e-4 .. 2.7e-4 |
| 1 bf16 part | 0.9e-5 .. 1.4e-5 | 0.7e-4 .. 2.7e-4 |
| 2 bf16 parts (hi + mid) | 1.3e-8 .. 2.2e-8 | 0.8e-7 .. 2.4e-7 |
The logits feed sigmoids and a Sinkhorn, no discrete decision, so 1 part would do; 2 parts are used because they fit in LDS and cost nothing measurable (7.2 ms vs 7.7 ms measured for 1 part). The third part of v1 bought nothing.

What this means for the clip estimate: glue was missing from the 182 ms/layer/GPU composite (C056). On one GPU holding all tokens it is 24.5 ms per layer; split four ways by tokens it is ~6 ms per layer per GPU, ~50 s per 100-step clip (modelled from the measurement above, not measured on 4 GPUs).
Open: mhc_step arithmetic (7.2 ms vs 5.1 ms floor); the final connect of a forward could be merged with the post-adapter's rms.
