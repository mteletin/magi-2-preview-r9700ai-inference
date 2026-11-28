---
id: C031
title: MoE routing makes a forward pass discontinuous: perturbations above ~1e-4 flip ~13% of expert choices and change outputs by ~30%
kind: conclusion
basis: experiment (CPU, tiny random oracle input: 56 tokens, random text embeddings, sigma 0.6)
status: provisional (out-of-distribution input, see S016)
date: 2026-11-28
depends_on: C030
---

results/magi2_compound_tiny.txt, magi2_compound_tiny_2.txt. Relative Gaussian perturbation of the pre-adapter output:
1e-6: output video 1.5e-6, audio 6.7e-6, 0 routing changes (linear regime, gain 2-7x).
1e-5: video 8.6e-6, audio 1.3e-5, 0 changes.
1e-4: 13.2% of 145k top-6 selections change; stream divergence 4% by layer 10, ~10% at the end; output video 37%, audio 9%.
1e-3: 13.3% changes; video 36%, audio 9%.
Mechanism: routing margins key(6th)-key(7th): p1 5e-5, p10 5.5e-4, median 4.0e-3, p90 1.6e-2; 16.9% below 1e-3, 1.9% below 1e-4. A flip swaps one expert's output (weighted ~4.9/6 of the slice), which perturbs later layers enough to flip more: a cascade. Below the threshold no decision flips and errors stay linear.
