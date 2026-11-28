---
id: C017
title: Round-to-nearest low-bit expert error is the same in every layer/bank: w4 8-11%, w6 2.4%, w3 17%
kind: conclusion
basis: experiment (CPU, synthetic activations, 8 experts per bank, 9 layers)
status: settled for RTN weights; says nothing about end-to-end quality
date: 2026-11-28
depends_on: C015
---

results/w4_probe_experts_cpu.txt (quantised in the stored rotated basis, reference = stored INT8 dequantised).
w4 sym g32 9.7%, g64 10.7%; w4 asym g32 8.1%, g64 9.1%, g128 10.0%; w6 sym g64 2.4%; w3 asym g32 17.3%. Spread across layers 2..37 and gate/up/down: <0.1 percentage points. Output error == weight error (random activations).
Meaning: weight statistics cannot rank layers by sensitivity. Any per-layer allocation must come from activation/output-side measurement (real activations, forward propagation), not weight statistics.
