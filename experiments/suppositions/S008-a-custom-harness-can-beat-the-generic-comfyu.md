---
id: S008
title: A custom harness can beat the generic ComfyUI path for this model
kind: supposition
basis: reasoning
status: SUPPORTED AT KERNEL LEVEL 2026-11-28 -> C043-C051 (attention 3.2x torch, dense linear ahead of comfy-kitchen, experts ~50x the fork's Triton kernel on this card); engine-level proof (full forward on 4 GPUs) still open
date: 2026-11-28
depends_on: -
---

Plausible gains: staged loading, expert streaming, parallel placement, fused rotate+quantise. Cost/benefit analysis in conclusions once costed (see PLAN.md).
