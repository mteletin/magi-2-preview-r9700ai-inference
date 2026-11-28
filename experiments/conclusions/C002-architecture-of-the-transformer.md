---
id: C002
title: Architecture of the transformer
kind: conclusion
basis: established-fact
status: settled
date: 2026-11-28
depends_on: -
---

Read from shard shapes and fork comfy/ldm/magi2/model.py (b7e50fb).
40 layers, hidden 3072, 24 heads x 128 (MHA, qkv 3072->9216), attention sinks. Layers 0,1,38,39 modality-dense (3 copies; MLP 3072->16384 / 8192->3072). Layers 2-37 MoE: 12 routed heads, each head takes a 256-wide token slice, top-6 of 256 experts; expert 256->1280->256; plus shared and modality-shared experts (1280) and split/merge linears. Attention is dense over all packed tokens (no window in code).
