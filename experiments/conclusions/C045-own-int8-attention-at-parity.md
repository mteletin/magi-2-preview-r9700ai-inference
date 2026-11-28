---
id: C045
title: Our INT8 attention v4/v5 matches comfy-kitchen at the 540p shape (68 ms, ~150 TOPS-eq, 1.58% error) and adds sink + LSE support
kind: conclusion
basis: experiment (GPU 0; same S=57651, 6 heads, statistically equal random inputs)
status: settled
date: 2026-11-28
depends_on: C044 C039
---

engine/hip/attn/attn_q8.hip (attn_fwd_q8v4 / attn_fwd_q8v5), results/gpu_e7b_ck_peaky.txt.
v4 = per-16-key K scales with the tile max on int32 scores, P quantised to u8 against the TILE max (fixes the long-tail loss: 3.2% -> 1.6%), running max with 2^8 headroom (rare O rescale), hardware exp2, cvt_pk_u8, sad_u8 sums (ideas from comfy-kitchen int8_attn.hip, Apache-2.0, credited in source). v5 adds the float-bias int->float trick (+1-2%).
S=57651: ours v5 68.2 ms / 149.7 TOPS-eq / 1.58% (qk std 1), 67.1 ms / 152.1 / 4.02% (qk std 3); ck 67.8 ms / 150.7 / 1.59%, 62.5 ms / 163.2 / 4.04%. S=4096 B=2: v4 0.68 ms 152 TOPS-eq, 1.49%.
Error grows with attention peakiness (INT8 Q/K error scales with logit magnitude, then exp amplifies): real MAGI-2 Q/K statistics decide whether INT8 QK is acceptable per layer/head; bf16 v2 (84 TFLOPS, 0.23%) stays available and is the audio/text lane.
Progression at 540p: v1 275 ms -> bf16 v2 122 ms -> v3 93 ms -> v4/v5 68 ms (4x v1, 3.2x torch SDPA bf16).
