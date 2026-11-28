---
id: A007
title: Gaussian (+outlier channel) activations stand in for real hidden states in CPU experiments
kind: assumption
basis: reasoning
status: to replace with captured activations
date: 2026-11-28
depends_on: -
---

Real DiT hidden states are heavy-tailed and structured; C016 and any output-error number built on random activations may be optimistic or pessimistic. Needs captured activations from real forward passes (first layers on CPU, or a GPU window).
