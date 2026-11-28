---
id: C004
title: comfy-kitchen HIP backend has gfx1201 INT8/INT4 WMMA kernels
kind: conclusion
basis: established-fact
status: settled (existence); performance unverified
date: 2026-11-28
depends_on: -
---

comfy-kitchen @ 4d0a9966: architectures.json lists gfx1200/gfx1201 as wmma_gfx12; mma.h issues __builtin_amdgcn_wmma_i32_16x16x16_iu8 and _16x16x32_iu4 (gfx12), fp8, bf16; ops int8_linear, convrot_w4a4_linear, w4a8_int8_linear, int8 sage attention. No hipBLAS/hipBLASLt dependency. Builds from source on ROCm.
Existence of kernels is read from source. That they compile and run correctly on this machine is UNTESTED (see S007, E1).
