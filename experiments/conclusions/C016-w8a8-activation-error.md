---
id: C016
title: INT8 activations (W8A8) add ~0.5-0.9% relative output error per layer on real MAGI-2 weights
kind: conclusion
basis: experiment (CPU, synthetic activations)
status: provisional (see A007, S009)
date: 2026-11-28
depends_on: C015 A007
---

results/layer_probe_w8a8_cpu.txt. Real tensors: layer 2 attn proj, layer 20 shared_expert_fc1, layer 20 qkv, layer 20 gate_proj experts 0/5/1500. Gaussian activations, with and without 8 (dense) / 4 (expert) outlier channels at x30.
Dense K=3072: w8a8 rel err 0.85-0.89%, cos 0.99996. Expert K=256: 0.50-0.70%. Weight-only path matches ground truth to 1e-7.
Compare: README's INT8-weight error vs BF16 original is 0.7-0.9% (author claim), so activation INT8 roughly doubles per-layer error. End-to-end effect unknown.
