---
id: S002
title: Expert streaming from host RAM can overlap with compute
kind: supposition
basis: reasoning
status: CONFIRMED at 540p 2026-11-28 -> C056 (streaming 755 MB per layer per GPU on 4 GPUs: no measurable slowdown); interaction with P2P collectives still to measure (G3)
date: 2026-11-28
depends_on: A005
---

~27 GB of expert weights per GPU per step; PCIe 25-50 GB/s per GPU assumed (A005) -> 0.5-1 s vs ~3 s compute. If true, INT8 experts can live in host RAM and 4-bit is optional.
Test: E8 (bandwidth, 4 GPUs concurrently), E9 (streamed MoE layer).
