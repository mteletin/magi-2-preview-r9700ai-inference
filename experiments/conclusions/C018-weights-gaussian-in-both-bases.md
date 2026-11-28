---
id: C018
title: Weights are near-Gaussian in both bases; rotation only matters for expert down_proj
kind: conclusion
basis: experiment (CPU)
status: settled for the 5 tensors sampled
date: 2026-11-28
depends_on: C015
---

results/kurtosis_probe_cpu.txt. Excess kurtosis stored vs un-rotated: qkv(L2) 0.37/0.37; attn proj(L20) 0.08/0.14; shared_fc1(L20) 0.48/0.49; expert gate(L20) 2.12/2.14; expert down(L20) 0.02/2.08 (crest 3.5 vs 4.8).
CORRECTION to an earlier statement in this log: ConvRot does not make weights Gaussian; they already are (except expert down_proj). Its role is activation outlier smoothing. The uniform error in C017 comes from per-row/group scaling of near-Gaussian weights.
