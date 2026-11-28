---
id: S009
title: W8A8 per-layer error on real activations stays below ~1.5%
kind: supposition
basis: reasoning
status: PARTLY CONFIRMED 2026-11-28 -> C046 (attention on real inputs: INT8 0.3-1.5% video, up to 2.6% audio at layer 2); linears and experts on real activations still untested
date: 2026-11-28
depends_on: A007 C016
---

Test: capture hidden states (CPU forward of early layers with the fork's code or our C++ ops) and rerun layer_probe on them.
