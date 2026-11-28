---
id: A005
title: Usable PCIe bandwidth per GPU ~25 GB/s (Gen4 x16), all four concurrent
kind: assumption
basis: reasoning (link speed itself is C010)
status: to measure (E8)
date: 2026-11-28
depends_on: C010
---

Gen4 x16 = 31.5 GB/s theoretical per direction; ~25-27 GB/s typical practical. Concurrent 4-GPU rates also depend on host memory bandwidth (8-channel DDR4) and IO-die routing. Updated from the earlier 25-50 GB/s guess, which was too optimistic.
