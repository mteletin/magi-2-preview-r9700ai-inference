---
id: C029
title: Each layer changes the 12288-wide residual stream by ~20-65% of its norm (tiny random input)
kind: conclusion
basis: experiment (CPU oracle, 56 tokens, random seeded inputs)
status: provisional: random inputs, tiny size
date: 2026-11-28
depends_on: C028
---

|out-in|/|in| per layer: layer 0 5.79 (stream built from small embedding), 1 0.87, 2 0.30, 10 0.42, 20 0.65, 30 0.52, 36-39 0.19-0.36; mean 0.64. Stream rms grows 0.35 -> 13.7 across the 40 layers. Hidden width 12288 = 4 hyper-connection streams x 3072.
Meaning for C026: a branch error of relative size e enters the stream at roughly 0.2-0.65 e per layer; with W8A8 (e ~0.7-0.9%) that is ~0.2-0.5% per layer before any compounding. Real activations needed to firm this up.
