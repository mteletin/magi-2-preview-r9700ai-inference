---
id: C005
title: DeepSeek engine crash on 2026-11-27
kind: conclusion
basis: established-fact
status: settled; cause unknown
date: 2026-11-28
depends_on: -
---

ds-strata engine log ends with 'Memory access fault by GPU node-4 ... Page not present'; dmesg shows amdgpu gfxhub page faults (06:00.0). Front-end stayed up and reported unhealthy. Restarted 2026-11-28 with strata launch --stop / --preset vis1; healthy afterwards.
Cause not established. Relevant risk for any GPU work on this box.
