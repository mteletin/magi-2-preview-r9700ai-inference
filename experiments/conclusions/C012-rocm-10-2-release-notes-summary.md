---
id: C012
title: ROCm Core SDK 10.2.0 notes: gfx1201/R9700 listed as supported; WMMA details not found
kind: conclusion
basis: established-fact (vendor docs, partly via a summarising reader - treat (summary) items as unverified)
status: provisional
date: 2026-11-28
depends_on: -
---

Source: rocm.docs.amd.com docs-10.2.0 release notes, dated 2026-11-18, read by a sub-agent; only ~40% verbatim.
Verbatim: hardware table lists gfx1201 with Radeon AI PRO R9700 / R9700S / R9600 / R9600D and RX 9070 series. ROCm uses TheRock since 7.14. LLVM per-target runtime dir change coming, with compat symlinks kept until the next major version. New HIP APIs hipModuleEnumerateFunctions, hipLibraryGetModule, hipKernelSetAttributeForDevice.
Summary-only (unverified): LLVM 24.0.0; hipBLASLt Origami improved fp8/bf8/int8 TN GEMM on gfx1201; HIP 7.17.0.
Reported earlier by search (transition guide, 7.14): ABI/API compatibility with ROCm 7.2 maintained, no recompilation required; install layout and package names changed (amdrocm-*, /opt/rocm/core).
NOT found: gfx12 WMMA/int8/int4 builtin changes, code-object version, minimum kernel driver, RDNA4 known issues.
Needs: read the 10.0 and 10.1 notes and the transition guide ourselves before committing to a 10.x target.
