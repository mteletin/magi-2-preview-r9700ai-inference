---
id: C019
title: Projected footprint: INT8 115 GB; ~6-bit ~91 GB; ~4-bit ~62-69 GB
kind: conclusion
basis: reasoning
status: provisional
date: 2026-11-28
depends_on: C001 C017
---

Experts 109.96 GB x bits/8 + scale overhead (fp16 scale per 64 -> +0.25 bit; asym adds zero-point) + ~5.5 GB non-expert INT8.
6.25-bit experts ~85.9 + 5.5 = ~91 GB (~23 GB/GPU, ~9 GB free per card). 4.5-5 bit experts ~62-69 GB (~16-17 GB/GPU). INT8: 115.5 GB (28.9 GB/GPU, ~3 GB free: too tight without streaming).
The fork already defines w6a8_int8 (6-bit codes, same kernels as asym_w4a8_int8).
