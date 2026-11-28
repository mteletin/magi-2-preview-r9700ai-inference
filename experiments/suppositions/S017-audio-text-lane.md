---
id: S017
title: An audio+text precision lane (full-precision activations for audio and text tokens, W8A8 for video) keeps audio quality at or above the official bf16 numerics for ~2-4% extra compute
kind: supposition
basis: reasoning + first experiment C033
status: untested at scale -> real text embeddings, several seeds, trajectories
date: 2026-11-28
depends_on: C033
---

Cost: audio 250 + text ~100-500 tokens vs video 14k (448x256) .. 116k (720p) tokens; running them through a BF16/fp32-activation path doubles their linear cost: +2-4% at 272p, <1% at 720p. Engine implication: the packed token layout is already modality-contiguous, so a lane is a second GEMM call over a contiguous row range, no gather needed.
