---
id: C047
title: INT4-scores attention kernel works on gfx1201 (iu4 WMMA verified) but buys only ~8% speed over INT8 for 4-9x the error: 2.9-9.0% video, 1.2-7.9% audio on real data even with smoothing + rotation
kind: conclusion
basis: experiment (GPU 0; real step-0 dumps as C046 for error, random 540p-shape inputs for speed)
status: settled for this kernel generation; revisit only if softmax arithmetic stops being the bottleneck
date: 2026-11-28
depends_on: C046 C013
---

engine/hip/attn/attn_q4_k.hpp, attn_q4.hip; results/gpu_attn_replay_s00.txt.
iu4 layout probe ok: v_wmma_i32_16x16x32_iu4, lane l -> row/col l%16, k = (l/16)*16 + nibble index (low nibble first).
Kernel: INT4 Q*K^T with per-query and per-key scales, mean smoothing (q.kbar folded into a per-query sink shift, qbar.(k-kbar) as fp32 per-key bias), optional Hadamard-128; P*V as INT8 v5.
Speed, S=57651, 6 heads: 62.9-63.6 ms (160-162 TOPS-eq) vs INT8 v5 68.2 ms: +8%. The INT4 matrix instruction halves Q*K^T work, but per-score softmax arithmetic (scale, bias, max, exp2, u8 pack) now dominates the kernel.
Error on real data (video / audio / text): plain 6.7-17% / 1.8-20% / 3.2-11.7%; + mean smoothing 5.2-14.6% / 1.9-19.9% / 5-15%; + smoothing + Hadamard 2.9-9.0% / 1.2-7.9% / 3.5-16.3%; worst heads 9-15%. Random inputs: 17%.
Rotation is what helps (about 2x); mean smoothing alone helps little here.
Verdict: not worth it now. The attention speed lever is the softmax/conversion arithmetic, which helps INT8 equally. INT4 scores remain available as a tier for model-level tests.
