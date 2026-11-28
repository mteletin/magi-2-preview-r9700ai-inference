---
id: S003
title: INT8 sage attention beats BF16 flash on gfx1201 with acceptable error
kind: supposition
basis: reasoning
status: CONFIRMED 2026-11-28 -> C039, C045, C046: INT8 attention 3.2x torch SDPA bf16 at the 540p shape, ~1% error on real MAGI-2 inputs; accepted by the operator as default for video queries
date: 2026-11-28
depends_on: -
---

Kernels exist (C004). Whether they are faster than the aotriton/SDPA path on this GPU, and whether attention sinks and the numerics are acceptable, is unknown.
