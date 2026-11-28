---
id: C010
title: Host links are PCIe 4.0 x16 per GPU; two GPUs per IO-die quadrant
kind: conclusion
basis: established-fact (lspci -vv, read-only)
status: settled
date: 2026-11-28
depends_on: -
---

Threadripper PRO 3945WX (Zen2, PCIe 4.0 max), 251 GiB RAM, one NUMA node reported.
Chain per GPU: root port (16 GT/s x16) -> on-card bridge upstream (16 GT/s 'downgraded' from 32, x16) -> on-card bridge downstream (32 GT/s x16) -> GPU. The 32 GT/s seen on the GPU endpoint is the on-card internal link, not the slot.
GPU 03:00.0 and 06:00.0 hang off root complex 00 (ports 00:01.1, 00:03.1); GPU 43:00.0 and 46:00.0 off root complex 40 (ports 40:01.1, 40:03.1). Every GPU has its own x16 root port; no switch shared between GPUs.
Consequence: host<->GPU about 25 GB/s each way per GPU; GPU<->GPU traffic crosses the host (no xGMI/PCIe switch). Peer-to-peer behaviour untested (E8).
