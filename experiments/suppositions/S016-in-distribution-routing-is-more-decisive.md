---
id: S016
title: With real text embeddings and in-distribution latents, routing margins are larger and the flip cascade weaker
kind: supposition
basis: reasoning
status: untested -> text-encode prompts with the oracle, rerun compound test at sigma ~1 (pure noise is in-distribution there)
date: 2026-11-28
depends_on: C031
---

Random 0.5*N(0,1) text embeddings are far from Qwen3.5 hidden states; the router may be indecisive on them. Either way the floor comparison (C032) is the decision rule.
