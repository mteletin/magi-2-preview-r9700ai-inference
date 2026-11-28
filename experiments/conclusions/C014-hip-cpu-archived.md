---
id: C014
title: HIP-CPU (HIP on CPUs) is archived since March 2024
kind: conclusion
basis: established-fact (GitHub API)
status: settled
date: 2026-11-28
depends_on: -
---

ROCm/HIP-CPU: archived, last push 2024-03-19. Not a basis for our CPU-side testing. ROCm/HIP has no CPU execution backend; kernels run only on AMD GPUs. (Whether HIP-CPU would handle gfx12 WMMA builtins is moot; it would not.)
