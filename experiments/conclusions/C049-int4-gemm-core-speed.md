---
id: C049
title: Native INT4 GEMM core (W4A4 math) runs 1.85-2.04x faster than the INT8 core on gfx1201: 342-354 TOPS, bit-exact
kind: conclusion
basis: experiment (GPU 0, random packed operands, same kernel with the iu4 16x16x32 instruction)
status: settled for core speed; accuracy on real activations and end-to-end tolerance NOT tested
date: 2026-11-28
depends_on: C048 C022
---

engine/hip/gemm/gemm_i4_speed.hip; results/gpu_gemm_i4_speed.txt.
M=32768 N=3072 K=3072: INT8 3.35 ms (185 TOPS) vs INT4 1.81 ms (342 TOPS); N=9216: 10.49 vs 5.33 ms (349 TOPS); M=16384 N=3072 K=8192: 4.75 vs 2.33 ms (354 TOPS). 0 mismatches vs host nibble reference.
Unlike attention (C047), a linear has no per-element arithmetic inside the K loop, so the 2x matrix rate shows up almost fully.
Value if adopted for all linears + experts: they are ~30% of a modelled 540p step (C041), so ~15% off the step. Cost: per-layer error 15-19% in CPU emulation with synthetic activations (C022) vs 0.9% for W8A8. Fast path requires per-row activation scale and per-output-channel weight scale (finer K-group scales need float accumulation per K-block and would forfeit the gain).
