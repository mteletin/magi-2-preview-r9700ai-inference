---
id: C028
title: The fork's MAGI-2 code runs on CPU as a golden oracle; 456 s per tiny forward (weight-dequant bound)
kind: conclusion
basis: experiment (CPU, container magi2-oracle)
status: settled
date: 2026-11-28
depends_on: -
---

oracle/README.md, oracle/out/tiny_forward.safetensors, results/oracle_tiny_forward_inspect.txt.
Fork b7e50fb on CPU: 'Native ops: awq_w4a16, emulated ops: ... int8_tensorwise ...' -> INT8 weights dequantised to fp32 (W8A32 reference semantics). 56-token forward: 456 s; outputs finite, out.video rms 1.31, out.audio rms 1.20.
Role: validation reference for our C++ engine and text encoding of prompts. Too slow for calibration trajectories (200 forwards/clip ~ 26 h): those need our native engine (CPU) or a GPU window.
