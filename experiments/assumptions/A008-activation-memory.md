---
id: A008
title: Activation working set ~100 KB per token + 2 GB workspace per GPU
kind: assumption
basis: reasoning
status: to measure
date: 2026-11-28
depends_on: -
---

Residual streams fp32 4x3072x4 = 48 KB/token (PreAdapter output_dtype float32), qkv bf16 18 KB, attention out 6 KB, temporaries ~28 KB; MoE routed workspace bounded by chunking (MOE_ROW_CHUNK) ~2 GB. Estimate, to measure in E4/E6.
