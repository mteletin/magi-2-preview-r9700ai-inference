---
id: S006
title: Dense layers actually run W8A8 in the fork
kind: supposition
basis: reasoning
status: MOOT 2026-11-28: unresolved in the fork, no longer relevant since dense layers run on our own W8A8 kernels (C050)
date: 2026-11-28
depends_on: -
---

Two code paths seen (ops.py weight_only_quant branch vs. int8 dispatch handler to comfy_kitchen::int8_linear). Which one runs for MAGI-2 is unresolved.
