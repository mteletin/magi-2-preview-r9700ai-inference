---
id: C053
title: 4-bit float (FP4 / NVFP4 / MXFP4) brings no speed on gfx1201 (no FP4 matrix instruction) and no accuracy gain on these weights: 8.6-11.7% weight error vs 7.3% for the 16-level table and 8.5% for INT4
kind: conclusion
basis: established-fact (toolchain builtin list, AMD spec page, comfy-kitchen README) + experiment (CPU, real weights: 27 expert + 2 dense tensors)
status: settled
date: 2026-11-28
depends_on: C022 C049
---

Hardware: the ROCm 7.2.4 clang exposes gfx12 WMMA for f16, bf16, fp8/bf8 (16x16x16), iu8 and iu4 only. FP4 / microscaling builtins exist in the compiler (wmma_f32_32x16x128_f4, ..._f8f6f4, wmma_scale_*) but without the gfx12 suffix: they belong to a later architecture. AMD's R9700 page lists FP16, FP8 (E5M2, E4M3), INT8 and INT4 matrix rates, no FP4. comfy-kitchen README: 'RDNA has neither fp4 WMMA nor microscaling hardware'.
FP4 levels (E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6) do not fit the INT4 instruction (range -8..7 after x2 scaling needs 12), so FP4 weights would be decoded to INT8 and run at INT8 speed: a storage format only, like W4A8.
results/fp4_probe_cpu.txt (weight error vs the INT8 weights): NVFP4-style (blocks of 16, absmax/6) 9.42%; with MSE-refined block scale 8.58%; MXFP4-style (blocks of 32, power-of-two scale) 11.73%; INT4 uniform g16 8.52%; 16-level optimal table g16 7.27%.
FP4's non-uniform levels suit heavy-tailed data; these weights are near-Gaussian (C018), where a fitted table is better.
On NVIDIA Blackwell FP4 has native tensor cores (2x FP8); that advantage does not transfer to this hardware.
