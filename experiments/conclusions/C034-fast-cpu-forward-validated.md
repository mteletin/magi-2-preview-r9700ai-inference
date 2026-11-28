---
id: C034
title: Fast CPU forward (packed fp32 GEMMs, grouped experts, vectorised softmax) matches the oracle like the reference; ~210 s per 4.9k-token forward under contention
kind: conclusion
basis: experiment (CPU)
status: settled for correctness; speed still being tuned
date: 2026-11-28
depends_on: C030
---

engine/ref/include/mref/magi2_fast.hpp, sgemm_avx2.hpp, vexp.hpp; results/magi2_fast_validate.txt, magi2_fast_profile_contended*.txt.
Tiny oracle input: fast vs oracle video 3.4e-5, audio 2.0e-4 (reference: 3.8e-5 / 2.4e-4); vs double reference 2.4e-5 / 1.4e-4, 20 of 161k routing slots differ (rank-order swaps inside the same top-6 set; outputs agree to 1e-5).
Native fp32 GEMM: 0.8-1.15 TFLOPS on large MAGI-2 shapes (torch/oneDNN 1.04-1.22 measured earlier, uncontended); expert-shaped single-thread-per-expert GEMMs 676 GFLOPS aggregate incl. INT8 unpacking.
Realistic size 256x144x10 s (4608 video + 250 audio + 57 text tokens): 236 s -> 210 s per forward while the text encoder also used all cores. Phase split (contended): MoE experts 53 s, MoE dense linears 48 s, attention linears 33 s, attention core 31 s, routing 10 s, mHC 5 s, dense MLP 5.5 s. Clean profile pending.
