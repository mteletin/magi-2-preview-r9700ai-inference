---
id: A003
title: Attention modelled as dense S^2 over all tokens
kind: assumption
basis: established-fact (code read, not run)
status: low risk
date: 2026-11-28
depends_on: -
---

No windowing found in model.py Attention; sinks padded in. If the ComfyAttention backend sparsifies, C007 weakens.
