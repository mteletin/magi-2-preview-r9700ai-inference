---
id: C027
title: The systematic part of weight-quantisation error has a closed-form correction: bias b = -(W_q - W) * mean(x)
kind: conclusion
basis: reasoning (linearity) + literature (DFQ bias correction, PTQD)
status: settled as math; size of the effect unmeasured
date: 2026-11-28
depends_on: C026
---

For a linear layer y = W x, the quantised layer gives W_q x = W x + dW x. Over the data, E[dW x] = dW E[x]: a fixed per-output-channel offset whenever the inputs have non-zero mean. Subtracting dW*mu (mu = mean input, per layer, per expert, per modality, optionally per timestep bucket) removes it exactly; costs one bias add at runtime (zero for layers that already add bias in the epilogue).
INT8 activation rounding (A8) is round-to-nearest of continuous values: approximately zero-mean and decorrelated -> mostly the benign, step-attenuated kind (C026-1).
Needs only input means, which converge with few samples: thousands of tokens per forward.
