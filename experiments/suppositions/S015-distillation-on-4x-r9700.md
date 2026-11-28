---
id: S015
title: Quantisation-aware distillation (EfficientDM-like) of the 4-bit model against the INT8 teacher is feasible on 4x R9700
kind: supposition
basis: reasoning
status: doubtful; only if 4-bit is required
date: 2026-11-28
depends_on: C023
---

Teacher INT8 115 GB + student 68 GB + activations/gradients exceed 128 GB VRAM: needs precomputed teacher targets, block-wise training, streaming. LoRA per routed expert (3072/layer) is large; LoRA only on shared/dense paths can only compensate in aggregate. Estimated weeks of GPU time with Strata down. Not justified while bits do not buy speed (C023).
