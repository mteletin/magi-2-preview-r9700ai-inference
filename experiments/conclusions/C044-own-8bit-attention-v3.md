---
id: C044
title: Our 8-bit attention v3: INT8 QK + FP8 PV 110 TOPS-eq / 3.7% error; INT8 QK + u8xINT8 PV 98 TOPS-eq / 2.0-3.2%; ck still ahead (168 / 1.6%)
kind: conclusion
basis: experiment (GPU 0, random Gaussian inputs = flat attention, worst case for error averaging)
status: settled for v3; optimisation plan below
date: 2026-11-28
depends_on: C043 C039
---

engine/hip/attn/attn_q8.hip. FP8 conversion builtins (cvt_pk_fp8_f32 / cvt_f32_fp8) and iu8/fp8 WMMA verified on gfx12 (engine/hip/smoke/fp8_probe.hip).
v3: Q,K per-row INT8; V FP8 e4m3 per channel, transposed; P scaled x256 to FP8. 540p: 92.7 ms = 110 TOPS-eq; rel error 3.5-3.8% (e4m3 3-bit mantissa ~3.6% rms per element on both P and V; with flat attention errors do not average out). 193 VGPRs.
v3b: P unsigned 8-bit (x255 vs running max), V INT8 per channel, iu8 WMMA with int32 per-block accumulators converted into fp32 O every block: 104.2 ms = 98 TOPS-eq; error 2.0% at S=4096 but 3.2% at S=57651 (tail of small probabilities lost, grows with sequence length). Slower: +64 cvt+fma per lane per block.
Prep (Q,K INT8 rows + V transpose/quant) 1.6-1.8 ms at 540p per call (to be fused into the QKV epilogue).
Diagnosis: (1) the softmax/conversion VALU work is now comparable to WMMA time with head_dim 128 (~10-12 VALU ops per score vs ~0.4 clk of WMMA); (2) 8-bit P against the running max loses the tail.
Plan: per-block K scales (one FMA per score), packed u8/fp8 conversions, lazy rescale (keep int32 P*V accumulators across blocks while a lane's max does not move, flush on change), P quantised against the block max for precision, K mean shift + block Hadamard for QK (as SageAttention/ck), and a middle tier INT8 QK + bf16 PV. Accuracy tier choice must be made at model level (excess over the bf16 floor, audio first), with audio/text queries kept on the bf16 kernel.
