---
id: C040
title: Official pipeline: base preview at 896x512 (540p), 100 steps; refiner to 1088x1920 (1080p), 5 steps, CFG 2.0; refiner = 30-layer dense GQA transformer with block-window attention
kind: conclusion
basis: established-fact (model card README cached in docs-cache; fork refiner.py, supported_models.py)
status: settled
date: 2026-11-28
depends_on: -
---

docs-cache/hf-sandai-magi2-preview-README.md L45-46, L186-197: 'preview stage generates 512x896 and the refiner takes that to 1088x1920'; '1080p is a delivery tier'. github README: 'Neither transformer has been step-distilled'; distilled release 'coming soon' with far fewer steps.
Refiner (refiner.py): 30 layers, hidden 4096, head_dim 128, 32 q heads / 8 kv groups, MLP 10920, multimodal layers 0,1,28,29, video queries attend to neighbouring blocks of an (8,4,4) block grid with radius (2,2,2) plus all text/audio tokens; no hyper-connections, sinks or experts; shift 5.0, renoise index 220. 6.8 GB INT8.
720p is not a native generation shape of the preview model (off-distribution if used directly).
