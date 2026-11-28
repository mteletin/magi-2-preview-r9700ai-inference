---
id: C006
title: FLOP split per denoising step
kind: conclusion
basis: reasoning
status: revisit (A002 refuted: 2 forwards/step; relative results hold, absolute times x2) (depends on A001, A002, A003)
date: 2026-11-28
depends_on: C001 C002 A001 A002 A003
---

scripts/flops_model.py, output results/flops_model.txt. From C001/C002 shapes plus assumptions.
448x256: 290 TFLOP/step, attention 39%, routed experts 26%. 640x480: 1215 TFLOP, attention 62%, experts 16%. 1280x720: 7975 TFLOP, attention 83%, experts 7%.
