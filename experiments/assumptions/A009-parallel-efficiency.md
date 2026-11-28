---
id: A009
title: 4 GPUs run in parallel at 50% of BF16 peak (for absolute times only)
kind: assumption
basis: reasoning
status: to measure
date: 2026-11-28
depends_on: -
---

Only used to convert FLOPs to seconds when comparing with PCIe streaming time. Real placement (pipeline vs tensor vs sequence parallel) may leave GPUs idle; that makes streaming relatively cheaper, not dearer.
