---
id: C046
title: On REAL MAGI-2 attention inputs (first denoising step, 7 layers): bf16 kernel 0.2-0.5% error, INT8 kernel 0.6-1.3% (video), 0.3-2.1% (audio); Hadamard-128 on Q,K trims INT8 to 0.45-1.04% / 0.3-1.0%
kind: conclusion
basis: experiment (GPU 0 kernels on Q/K/V dumped by the validated CPU engine; 256x144, 10 s, prompt sp_en_barista, sigma 0.9999, cond pass, 4915 tokens, all 24 heads)
status: settled for steps 0, 5 and 9 of a 10-step trajectory (sigma 0.9999, 0.875, 0.437), one prompt, 256x144
date: 2026-11-28
depends_on: C045 C034
---

results/gpu_attn_replay_s00.txt; tool engine/hip/attn/attn_replay.hip; dumps runs/attn_dump/barista_s00_L{00,02,10,20,30,37,39}.bin (mref fast_attention hook, MAGI2_DUMP_* env).
Reference = fp32 attention with sink on fp32 Q/K/V; kernels get bf16-rounded inputs; error = gate-weighted relative L2 per query modality (video / audio / text).
Statistics: sink mass ~0.0% at every sampled layer (sink barely used at step 0); effective number of attended keys 110-1200 of 4915 (video 234-1199); mean vector carries 21-45% of Q/K energy; row crest factor 3.2-4.7 (Gaussian-128 would be ~2.8).
bf16 v2: video 0.22-0.47%, audio 0.17-0.82%, text 0.17-0.27%.
INT8 v5: video 0.57-1.33%, audio 0.32-2.08%, text 0.23-1.22%; worst single head 1.3-2.1%.
INT8 v5 + Hadamard-128 rotation of Q and K in the prep (dot-preserving, kernel unchanged): video 0.45-1.04%, audio 0.31-1.00%, text 0.22-1.15%; worst head 0.8-1.5%. -> make the rotation the default INT8 prep.
Real-data INT8 error is lower than on random inputs (1.58%).

UPDATE 2026-11-28 (mid/late trajectory, results/gpu_attn_replay_s05_s09.txt; dumps barista_s05_*, barista_s09_* from the 10-step fp32 CPU run):
bf16 v2: video 0.19-0.50%, audio 0.17-1.07%, text 0.17-0.28%.
INT8 v5: video 0.37-1.46%, audio 0.19-2.61%, text 0.24-1.17%; worst head 0.8-2.4%.
INT8 v5 + Hadamard-128: video 0.32-1.06%, audio 0.19-1.25%, text 0.23-1.09%; worst head 0.6-1.6%.
INT4 scores (smoothing + Hadamard): video 2.3-9.8%, audio 0.4-10.6%, text 3.4-16%.
Sink mass stays ~0% except audio queries in layer 10 (1.2-2.5%). Effective keys 130-800 (video), same range as step 0.
=> the step-0 picture holds across the trajectory: no noise level where INT8 attention degrades; layer 2 audio queries are the most sensitive spot for every tier (bf16 itself 1.07% there), which supports keeping audio queries on the bf16 kernel.
First audio from our own engine: runs/barista_256x144_10steps_fp32.wav (CPU fp32 reference path, 10 steps, 256x144, 10.0 s stereo 44.1 kHz, peak 0.104, rms 0.032; sampling took 61.6 min on CPU). Not auditioned by the agent.
