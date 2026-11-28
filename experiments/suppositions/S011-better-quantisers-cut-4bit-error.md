---
id: S011
title: Clipping search, non-uniform codebooks and GPTQ-style compensation cut 4-bit error well below RTN's 8-10%
kind: supposition
basis: reasoning
status: MOSTLY REFUTED 2026-11-28 -> C020: clipping and learned codebooks cut 4-bit error only 10-20% (8.7-9.5% vs 10.75% RTN at 4.25 bpw); the GPTQ-style part is still untested (needs real activations)
date: 2026-11-28
depends_on: C017
---

Weight-only parts (MSE-optimal clipping, Lloyd-Max/NF-style codebook; the fork's asym_w4a8_int8 already has a codebook argument) can be tested now on CPU. GPTQ/AWQ-style output-aware methods need activations (A007).
