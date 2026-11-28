---
id: A002
title: One transformer forward per denoising step (no CFG doubling)
kind: assumption
basis: reasoning
status: REFUTED 2026-11-28 -> see C025
date: 2026-11-28
depends_on: -
---

If CFG doubles forwards, absolute times double; shares and ratios do not change.

REFUTED: preview sampling runs 2 forwards per step (cond + uncond, Guider_LTXAVDualCFG, video cfg 5, audio cfg 7), 100 steps = 200 forwards per clip. Refiner: CFG 2.0, 5 steps = 10 forwards. Absolute times double; FLOP shares and relative speedups are unchanged.
