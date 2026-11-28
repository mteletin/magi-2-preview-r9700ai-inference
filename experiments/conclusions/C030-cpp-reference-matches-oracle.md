---
id: C030
title: C++ MAGI-2 reference forward matches the fork oracle: per layer 1-5e-7, end-to-end 4e-5 (video) / 2.4e-4 (audio); 28x faster
kind: conclusion
basis: experiment (CPU)
status: settled for the tiny oracle input
date: 2026-11-28
depends_on: C028
---

engine/ref/include/mref/magi2.hpp, tools/magi2_validate.cpp, results/magi2_validate_tiny.txt.
Teacher-forced (oracle layer input -> our layer -> oracle layer output): rel 1.2e-7 .. 5.3e-7 on all 40 layers (dense and MoE); pre-adapter 7.2e-7; post-adapter 1.5-1.8e-7. FP32 rounding level: semantics match (mHC, sinkhorn, sink attention, split-half partial RoPE, sigmoid routing with selection bias, SwiGLU7, modality groups, adapters, time embedding).
Free-running 40 layers: 6e-7 -> 7e-5 at the last layer; outputs video 3.8e-5, audio 2.4e-4 (no routing flips, see C031).
Speed: 16.3 s per forward (56 tokens, 24 threads, naive double-accumulation loops) vs oracle 456 s: only routed experts are touched, no fp32 bank dequantisation.
