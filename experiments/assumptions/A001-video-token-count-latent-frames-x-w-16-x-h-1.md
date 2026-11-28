---
id: A001
title: Video token count = latent frames x (W/16 x H/16), patch 1
kind: assumption
basis: reasoning
status: to confirm (task 0.10)
date: 2026-11-28
depends_on: -
---

Basis: video_in_channels 48 and Wan2.2-style VAE (16x16 spatial, 4x temporal). Latent frames = (frames-1)/4+1. Audio 250 tokens, text 512 are placeholders.
