---
id: C059
title: One INT8 activation scale per (row, 256-group) instead of per row halves the W8A8 error where groups differ in magnitude (gated attention output, expert output) and trims it 15-20% elsewhere; it costs ~22% of dense-GEMM speed; default on for every linear
kind: conclusion
basis: experiment (CPU: quantiser error on real activations; GPU: bit-exact kernel, speed at 57,651 rows, per-stage and whole-layer error on real data)
status: settled as the default for the 8-bit engine; the routed experts already worked this way (C052)
date: 2026-11-28
depends_on: C050 C057
---

Why: ConvRot rotates inside 256-wide groups only, so the magnitude differences between groups survive the rotation. A 256-group of the attention output is two heads, each scaled by its own sigmoid gate; a 256-group of the expert output is one MoE head. Measured spread of group rms within a row (max/min): gated attention output median 16x (p95 41x) on layer 20, 10x on layer 0; expert output 4.5x; normalised branch inputs 1.2-2.3x.

Quantiser error of the rotated input, real activations (scripts/analysis/act_scale_groups.py, results/act_scale_groups.txt; video / audio / text %):
| input of | per-row scale | per-(row, group) scale |
|---|---|---|
| QKV, split, shared fc1 (normalised branch input, L20) | 0.85 / 0.85 / 0.85 | 0.70 / 0.70 / 0.70 |
| output projection (gated attention output, L20) | 1.38 / 1.29 / 1.37 | 0.68 / 0.66 / 0.70 |
| merge (expert output, L20) | 1.55 / 1.40 / 1.27 | 0.71 / 0.70 / 0.71 |
| up/gate (normalised branch input, L0) | 1.23 / 1.26 / 0.86 | 0.68 / 0.70 / 0.70 |
| down (SwiGLU output, 8192 wide, L0) | 0.93 / 0.82 / 1.06 | 0.69 / 0.64 / 0.52 |

Kernel (engine/hip/gemm/gemm_i8_k.hpp, template flag GS on rotq8 and gemm_i8_v3): the int32 accumulators keep running over all of K (exact prefix sums A_g); after each group (4 K-blocks) fp32 accumulators take A_g x (s_g - s_{g+1}), which equals sum_g s_g x (A_g - A_{g-1}) (summation by parts: no second int32 set and no reset). Two accumulator sets do not fit in 256 VGPRs with the 4x4 wave tile, so GS uses the 2x4 tile.
Checks at 57,651 rows, real weights: 0 mismatches against the host reference computing the same formula; error against fp32 truth on random inputs 0.874% -> 0.735%.
Speed: QKV 213 TOPS (4x4 tile, row scale) -> 167 TOPS (GS); output projection 207 -> 160; down 221 -> 169. Of the ~22% loss about 10 points are the narrower tile (2x4 without GS: 193 TOPS) and the rest the 128 convert/multiply-add instructions per group; no register spills (172 VGPRs).
Rejected alternatives (reasoning): power-of-two group scales with shifted int32 accumulators keep the 4x4 tile but leave groups 1-2x coarser than ideal (~1.0% instead of 0.70%); an extra rotation across groups would need the published INT8 weights re-quantised.

Effect on a whole layer chained on the GPU (stream state error after the layer, video / audio / text %):
| | L20 (MoE) | L0 (dense) |
|---|---|---|
| per-row scales everywhere (v1 kernels) | 1.53 / 1.21 / 0.63 | 0.49 / 0.79 / 0.46 |
| group scales on output projection and merge only | 1.41 / 1.09 / 0.60 | 0.47 / 0.75 / 0.45 |
| group scales on every linear | 1.32 / 1.07 / 0.58 | 0.41 / 0.58 / 0.40 |
Attention branch output on L20: 1.63 / 1.49 / 1.62 -> 1.14 / 1.06 / 1.17. The audio tokens of the dense layers gain the most from having it on every linear (0.75 -> 0.58), which is why it is the default (audio first).
Cost of the default: dense linears are ~11% of a layer's kernel time, so about +3% per clip (modelled). The MoE numbers move with routing flips, so differences of a few hundredths there are not significant.
