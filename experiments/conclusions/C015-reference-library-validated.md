---
id: C015
title: C++ reference ops (Hadamard, int8 quant, int8 GEMM, ConvRot linear) pass unit tests
kind: conclusion
basis: experiment (CPU)
status: settled
date: 2026-11-28
depends_on: C001
---

engine/ref (header-only mref, g++ 13.3 -O3 -fopenmp). tests/test_core.cpp: fast Hadamard == explicit kron(H4)/sqrt(n) for n=4,16,64,256; H*H=I; norm preserved; INT8 rowwise scale=absmax/127, ties-to-even, clamp [-128,127] (matches comfy_kitchen eager); INT8 GEMM exact vs int64; weight-only ConvRot path == original-basis ground truth (rel 1.2e-7).
Limit: conventions follow the comfy-kitchen eager source (C004), not an independent BF16 original; the ConvRot convention is therefore verified against the library, not against how the checkpoint was produced.
