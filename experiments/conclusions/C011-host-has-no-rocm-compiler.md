---
id: C011
title: Host has ROCm 7.2.0 runtime only; dev toolchain available in comfyui-rocm:h3 (7.2.4)
kind: conclusion
basis: established-fact (dpkg, ls, docker run)
status: settled
date: 2026-11-28
depends_on: -
---

Host packages: rocm-core 7.2.0, hsa-rocr 1.18.0, rocminfo, rocm-smi 5.7.0, amdgpu-dkms 6.16.13 (kernel 6.17.0-20). No hipcc, no LLVM, no cmake. dotnet SDK 10.0.401 and g++ 13.3 present.
Image comfyui-rocm:h3 (42 GB) contains /opt/rocm 7.2.4 with hipcc and clang++. Compiling gfx1201 code objects needs no GPU. ghcr.io/niko1221/strata image has no compiler.
rocminfo: gfx1201, 64 CU/GPU, wave32, 8 MB L2, 64 MB L3 (Infinity Cache), max clock 2350 MHz reported, max 32 waves/CU, workgroup max 1024.
