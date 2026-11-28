---
id: C013
title: ROCm 7.2.4 clang lowers gfx12 iu8 and iu4 WMMA builtins to real instructions
kind: conclusion
basis: experiment (compile-only, no GPU), raw output results/wmma_smoke_gfx1201_rocm724.s
status: settled
date: 2026-11-28
depends_on: C011
---

Image magi2-dev72 (comfyui-rocm:h3 + cmake 3.31.6), AMD clang 22.0.0git roc-7.2.4, hipcc --offload-arch=gfx1201 -O3.
engine/smoke/wmma_smoke.hip compiles. Disassembly: v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[0:7] and v_wmma_i32_16x16x32_iu4 with the same operand shapes (2 VGPRs per A/B fragment for both); 13 VGPRs, 0 LDS.
What this does NOT show: that the instructions execute correctly or fast, or what the lane/fragment layout is (needs GPU).
