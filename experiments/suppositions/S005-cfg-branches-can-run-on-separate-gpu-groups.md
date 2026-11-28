---
id: S005
title: CFG branches can run on separate GPU groups without communication
kind: supposition
basis: reasoning
status: ANSWERED 2026-11-28 -> C025 (CFG exists: 2 forwards per step) + DESIGN-NOTES: possible but REJECTED (each GPU pair would need its own weight copy, 57.8 GB/GPU); the CFG pair is batched in one forward instead
date: 2026-11-28
depends_on: -
---

Only valid if MAGI-2 sampling uses classifier-free guidance with separate forwards. Not yet read.
