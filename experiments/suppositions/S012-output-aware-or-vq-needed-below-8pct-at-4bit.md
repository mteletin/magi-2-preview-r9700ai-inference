---
id: S012
title: Getting 4-bit expert error well below ~8% needs output-aware (GPTQ-like) or vector quantisation
kind: supposition
basis: reasoning (C020)
status: untested; needs real activations for GPTQ
date: 2026-11-28
depends_on: C020 A007
---

Gaussian-like weights + scalar quantiser are near Lloyd-Max limits. Rate-distortion bound for Gaussian at 4 bits is ~6% rms; trellis/VQ codes approach it at a decode cost. Output-aware methods minimise ||(W-W')X|| using activation statistics and may help more if activations are anisotropic after rotation.
