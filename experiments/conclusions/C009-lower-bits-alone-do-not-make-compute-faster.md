---
id: C009
title: Lower bits alone do not make compute faster
kind: conclusion
basis: reasoning
status: provisional
date: 2026-11-28
depends_on: C003 C004
---

Weight-only 4/8-bit with BF16 math runs on BF16 units; speed gain needs integer activations too (W8A8/W4A8). 4-bit weights reduce memory/streaming volume only. The workload is compute-bound at video token counts.
