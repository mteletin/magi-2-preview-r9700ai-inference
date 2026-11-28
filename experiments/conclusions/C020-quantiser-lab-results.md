---
id: C020
title: Better scalar quantisers cut 4-bit error only 10-20%; error halves per extra bit
kind: conclusion
basis: experiment (CPU, 27 expert + 3 dense real tensors; codebook trained on a held-out expert)
status: settled for weight-only scalar quantisers
date: 2026-11-28
depends_on: C017 C015
---

results/quantizer_lab_cpu.txt. Error = relative weight error vs stored INT8 (== output error under random activations).
4-bit at ~4.25-4.3 bpw (g64): RTN sym 10.75%, clip sym 9.46%, learned codebook 8.95%, clip asym 8.72%. Best 4-bit seen: clip asym g16 6.74% at 5.25 bpw; clip asym g32 7.79% at 4.63 bpw; codebook g32 8.44% at 4.5 bpw.
Curve (best per bpw): 3.5 bpw 16.7% | 4.5 8.4% | 5.25 4.5% | 5.5 4.2% | 6.25 2.4% | 6.5 2.2%.
Experts and dense layers identical to 0.01 pp (C017 again). Learned 4-bit levels (g32) are near-Gaussian Lloyd-Max shaped: +-0.12, 0.37, 0.63, 0.91, 1.21, 1.55, 1.96, 2.55.
Meaning: scalar weight-only quantisers are near their floor. Going clearly below ~8% at 4 bits needs output-aware methods (GPTQ-like, needs real activations) or vector/trellis quantisation (unexplored). Bits are the main quality knob.
