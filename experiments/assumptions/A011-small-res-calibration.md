---
id: A011
title: Activations at reduced size (e.g. 256x144, 2 s, few-step trajectories) are representative enough for calibration statistics
kind: assumption
basis: reasoning
status: to verify on GPU at full size
date: 2026-11-28
depends_on: -
---

Needed to make self-generated calibration affordable on CPU (~17 TFLOP per forward at ~1.35k tokens vs 580 TFLOP at 272p/10 s with CFG). Risks: RoPE position range, attention over fewer tokens, routing statistics. Verify by recomputing means/Hessians at full size in a GPU window and comparing.
