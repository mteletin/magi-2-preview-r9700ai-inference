---
id: A010
title: Low-bit -> INT8 grid decode adds ~10% to expert GEMM time
kind: assumption
basis: reasoning
status: to measure
date: 2026-11-28
depends_on: -
---

comfy-kitchen decodes chunk-wise into an int8 workspace before the WMMA GEMM (w4a8_codec.h). Our engine could fuse decode into the GEMM load. Unmeasured.
