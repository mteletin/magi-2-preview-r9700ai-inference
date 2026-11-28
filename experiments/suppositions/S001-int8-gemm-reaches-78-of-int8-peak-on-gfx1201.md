---
id: S001
title: INT8 GEMM reaches ~78% of INT8 peak on gfx1201
kind: supposition
basis: established-fact (author claim only)
status: PARTLY CONFIRMED 2026-11-28 -> C038, C050: library core 200-242 TOPS, ours 198-236 TOPS; that is 65-80% of the ~300 TOPS available at the measured 2.3 GHz clock (the 383 TOPS spec assumes a higher clock)
date: 2026-11-28
depends_on: -
---

Claim in gemm_int8.hip comments: 1590 ops/CU/clk vs peak 2048 on R9700, ROCm 10.1, for H3 shapes.
Test: E2 GEMM microbench at MAGI-2 shapes (M 1k-40k).
