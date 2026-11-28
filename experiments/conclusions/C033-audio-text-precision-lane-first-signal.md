---
id: C033
title: Keeping audio+text tokens at full precision while video runs W8A8 put audio divergence below the bf16 floor (8.7% vs 12.4%) in a first single-input test
kind: conclusion
basis: experiment (CPU, ONE tiny random input, single forward: noisy)
status: provisional: needs several real inputs and seeds (S017)
date: 2026-11-28
depends_on: C032
---

results/magi2_compound_tiny_audio_lane.txt (token-range exemption hook g_prot_lo/hi in mref/magi2.hpp).
Audio-token routing changes / audio output divergence vs fp32: bf16 all 3.95% / 12.4%; W8A8 all 5.68% / 13.0%; W8A8 with audio fp32 3.65% / 12.0%; W8A8 video only (audio+text fp32) 2.97% / 8.7%; control W8A8 on audio+text only (video fp32) 6.81% / 18.6%.
Reading: the precision of the audio and text tokens themselves drives audio divergence more than the precision of the much more numerous video tokens; text tokens matter because every modality attends to the conditioning. Single chaotic forward: rankings between close numbers are not reliable yet.
