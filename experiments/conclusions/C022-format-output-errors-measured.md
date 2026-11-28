---
id: C022
title: Per-layer output error of real formats: W8A8 0.73%, W6A8 2.2%, W5A8 4.1%, W4A8 7.3-8.8%, W3A8 15%, W4A4 15-19%
kind: conclusion
basis: experiment (CPU, real weights: 27 expert + 3 dense tensors, synthetic activations A007)
status: settled per layer; end-to-end unknown
date: 2026-11-28
depends_on: C015 A007
---

results/combo_probe_cpu.csv. Formats emulated from comfy-kitchen source (engine/ref/include/mref/kitchen_formats.hpp): W{3..6}A8 = level table + ALS group scale + e4m3 relative scale + decode onto the int8 grid; W4A4 = int4 g64 weights, per-row int4 activations.
Reference = stored INT8 weights with float activations. Expert / dense output error (gauss acts):
W8A8 0.73 / 0.85 | W6A8 g16 2.18 / 2.28 | W5A8 g16 4.11 / 4.13 | W4A8 g16 7.30 / 7.36 | W4A8 g32 8.11 / 8.19 | W4A8 g64 8.79 / 8.86 | W3A8 g16 14.97 / 14.93 | W4A4 17.1 / 18.9 (act g64 variant 15.3).
Validation: our W4A8 g16 weight error 7.27% vs comfy-kitchen's own source comment 'relL2 ~0.0706'. Weight and activation errors add in quadrature (W6A8: sqrt(2.06^2+0.73^2)=2.19).
