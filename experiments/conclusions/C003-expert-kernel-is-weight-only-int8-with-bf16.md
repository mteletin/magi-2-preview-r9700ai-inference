---
id: C003
title: Expert kernel is weight-only INT8 with BF16 math
kind: conclusion
basis: established-fact
status: settled
date: 2026-11-28
depends_on: -
---

model.py L237-466 (kernels) and L1390-1478 (dispatch): INT8 banks are loaded, cast to bfloat16, and multiplied with two bf16 tl.dot per tile (activation split into hi/lo bf16 after Hadamard rotation). Same kernel on every device. Experts do not use INT8/INT4 matrix instructions.
Not yet run by us.
