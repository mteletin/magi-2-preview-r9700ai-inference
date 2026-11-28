---
id: C001
title: Checkpoint layout and size
kind: conclusion
basis: established-fact
status: settled
date: 2026-11-28
depends_on: -
---

Source: safetensors headers + index of appmana/MAGI-2-preview-int8 @ 14bd0983 (we hold the files).
2695 tensors, 40 layers, 115.55 GB. Routed experts 109.96 GB (95.2%), attention 1.82, shared experts 1.70, dense MLP 1.64, other 0.31, routers 0.11 GB.
Weights I8 with F32 per-output-channel scales; comfy_quant tag: format int8_tensorwise, convrot true, group 256; expert banks num_experts 3072.
Reproduce: header-parsing snippets in the session log; SOURCES.md.
