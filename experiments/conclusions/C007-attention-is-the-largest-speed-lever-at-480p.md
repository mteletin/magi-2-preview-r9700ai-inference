---
id: C007
title: Attention is the largest speed lever at 480p and above
kind: conclusion
basis: reasoning
status: provisional
date: 2026-11-28
depends_on: C006 S003
---

Follows from C006: dense S^2 attention dominates FLOPs once S > ~20k tokens. If RDNA4 attention kernels run at lower efficiency than GEMMs (S003 / E7), its share of time is larger still.
