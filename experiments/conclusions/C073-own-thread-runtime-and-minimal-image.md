---
id: C073
title: Our own thread run-time behind the OpenMP pragmas (within 1.5 % of libomp, identical results), a static C++ runtime and recycled work buffers: the server needs libc, libm and the ROCm runtime only and runs in a 277 MB image; audio decode 1.97 -> 1.22 s, image encode 0.80 -> 0.67 s; first full-size job (reference image, 100 steps, refined to 1080p) in one go: 19.7 min
kind: conclusion
basis: experiment (same object files linked against our run-time and against libomp; a test of every loop form; three CPU tools; live server in three images; a full-size job; the same job on both server builds)
status: settled for what was measured
date: 2026-11-29
depends_on: C072 C071 C070 C064
---

Code: engine/rt/threads.cpp (run-time), engine/rt/threads_test.cpp, threads_micro.cpp, engine/ref/include/mref/bufpool.hpp, engine/server/build.sh, engine/server/runtime-image/Dockerfile, scripts/{build_threads_test.sh, build_clang_tools.sh, build_runtime_image.sh}, scripts/server/{start.sh, run_job.py}.
Raw: results/threads_runtime.txt, server_test_reference_v08.txt, server_test_comfy_flow_v08.txt, server_test_native_api_v08.txt, server_test_refine_v08.txt, server_fullsize_v08.txt, server_cpu_ours_vs_libomp.txt.
Sources read (docs-cache/llvm-openmp-roc724-*): ROCm/llvm-project tag rocm-7.2.4 (the LLVM that hipcc is), openmp/runtime/src kmp_csupport.cpp, kmp_sched.cpp, kmp_dispatch.cpp, kmp.h.

## What was replaced
- The code base marks parallel loops with `#pragma omp` (94 places). The compiler outlines each region into a function and calls a run-time library to run it on threads and to hand out iterations. That library was libomp.so.
- Our code makes the compiler emit 15 different calls (nm -u magi2d): __kmpc_fork_call, __kmpc_global_thread_num, __kmpc_serialized_parallel + end, __kmpc_for_static_init_4 / _8, __kmpc_for_static_fini, __kmpc_dispatch_init_4 / _8, __kmpc_dispatch_next_4 / _8, __kmpc_dispatch_deinit, __kmpc_barrier, omp_get_max_threads, omp_get_wtime.
- engine/rt/threads.cpp implements these (and the unsigned variants and the other omp_* queries) on a pool of our own, about 130 lines. The pragmas stay; the binary is compiled with -fopenmp and linked against this file instead of the library. Constructs we do not use (tasks, sections, critical, run-time reductions) are absent on purpose: using one is a link error that names it.
- Design: max_threads - 1 workers; a region takes the calling thread plus the workers idle at that moment (reserved atomically), so a barrier never waits for a thread that has not started and regions from several threads share the pool; nested regions run on their caller; static schedule in contiguous shares that differ by at most one iteration; dynamic schedule from a shared counter; workers spin, then sleep on a futex.

## Correctness
- engine/rt/threads_test.cpp: every iteration exactly once for static, static with chunk, dynamic (1 and 16), guided, collapse(2), int / long / unsigned loop variables, counting down, 0 to 100,003 iterations; two loops in one region where the second needs the first complete (barrier); regions inside regions; a region with 22 captured variables; if(false); six threads starting 2,000 regions each at the same time. All pass with our run-time and with libomp.
- Tools built from the same object files, linked either way: text features byte-identical; image-encoder and audio-decoder results identical to the last printed digit.
- Server: the test job's latents are bit-identical between the libomp build, our run-time in the build image and our run-time in the minimal image.

## Speed against libomp (same object files, 12 cores / 24 threads)
| workload | libomp | ours (default: spin 5 ms) |
|---|---|---|
| empty region, back to back | 4.5 us | 4.8 us |
| region + sqrt over 65,536 floats, back to back | 9.9 us | 12.1 us |
| region + sqrt over 524,288 floats, back to back | 62 us | 62 us |
| empty region after 5 ms without one | 3.5 us (workers still spinning) | 0.2-0.8 ms (workers asleep, worst 5 ms) |
| Wan 2.2 image encoder, 896x512 | 0.670-0.672 s | 0.679-0.682 s |
| audio decoder, 10 s | 1.23-1.26 s | 1.23-1.24 s |
| text encoder, 46-token prompt | 2.52-2.55 s | 2.54-2.58 s |
| server, sampling stage of an 896x512 job, 10 steps | 102.5-103.7 s | 101.6-101.8 s |
- Our run-time is within 1.5 % of libomp on the CPU stages and equal on a whole job. The one place where it costs more is a region that follows a quiet period: its workers have gone to sleep and have to be woken (libomp's are still spinning). The server's sampling stage, which has such regions, takes the same time with both.
- With the same idle policy the two are equal on the audio decoder (ours with a 200 ms spin 1.22 s, libomp 1.22 s; libomp with a 5 ms limit 1.23 s, ours 1.24 s).

## The spin limit
- An idle worker spins for a while, then sleeps; waking a sleeping thread costs 50-400 us here.
- Region over 524,288 floats, back to back, by spin limit: 300 us -> 94 us per region; 600 -> 107; 1,000 -> 77; 2,000 -> 68; 5,000 -> 62; 20,000 -> 61 (libomp 62).
- Cause of the slow settings: once one worker sleeps, the region waits for it to wake; the others idle past their own limit meanwhile and sleep too; from then on every region pays for wake-ups. libomp with KMP_BLOCKTIME=0 shows the same (35-110 us for the regions above).
- Default 5 ms: back-to-back regions run as with libomp, and idle cores are released 40 times sooner than with its 200 ms. The price is the wake-up after a quiet period (table above).
- How the spinning is done made no measurable difference (1 to 64 pauses per check, with or without sched_yield).

## Recycled work buffers (found with the run-time's statistics)
- MAGI2_THREADS_STATS=1 on the audio decoder: 124 regions, all with 24 threads, 0.81 s in total, of a 2.09 s decode. The rest was outside any parallel work.
- Cause: every layer allocates its output (130-260 MB), uses it once and frees it. The allocator maps such a block from the system, every page faults on first write, and freeing unmaps it on one thread.
- mref/bufpool.hpp keeps blocks of 1 MB and more and hands them out again (limit 4 GB held). Per-thread scratch of the audio decoder and of the multi-threaded GEMM moved to thread-local storage as well (no measurable effect by itself).
- Result, either run-time: audio decoder 1.97 -> 1.21-1.24 s (convolutions 1.60 -> 1.10, Snake 0.36 -> 0.12), still 117.4 dB below the signal against the production output; image encoder 0.80 -> 0.67 s, still 2.3e-6 from the fork.
- In the server the first decode after a start is slower (audio 2.2-2.3 s for 10 s: the pool is empty and the video decoder's host threads run beside it); later ones 1.6-1.7 s. Warming the pool at start is not done.

## Linking and the run-time image
- build.sh compiles and links in two steps (so the driver does not add the OpenMP library) with -static-libstdc++ -static-libgcc. The binary's own needs (readelf NEEDED): libamdhip64.so.7, libm, libc.
- What a live server maps (/proc/<pid>/maps), 15 files: libamdhip64, libhsa-runtime64, librocprofiler-register, libamd_comgr (loaded by HIP at run time, 160 MB), libc, libm, the loader, libstdc++ and libgcc_s (for the ROCm libraries), libdrm, libdrm_amdgpu, libelf, libnuma, libz, libzstd.
- Image magi2-run: built from an empty image with exactly these files: 277 MB against 42 GB for the build image. No shell, no Python, no compiler. All three server tests pass in it (reference images and uploads, ComfyUI flow, native API with queueing and cancel).
- magi2d 0.8 in that image: reference-image test, ComfyUI flow, native API (queue order, cancel) and the refiner test all pass.

## The same job on both server builds (896x512, 10 s, 10 steps; results/server_cpu_ours_vs_libomp.txt)
| | libomp build | our run-time |
|---|---|---|
| latents | - | bit-identical to the libomp build's |
| sampling | 102.5-103.7 s, 7.7-7.8 cores busy | 101.6-101.8 s, 7.8 cores busy |
| text stage | 2.3 s, 59 CPU-seconds | 2.3 s, 56 CPU-seconds |
| decode + MP4 stage | 3.6-4.6 s, 75-77 CPU-seconds | 4.1 s, 52-58 CPU-seconds |
- During sampling the host uses about 8 of the 24 hardware threads with either run-time: that is work (staging the exchanges between cards, expert uploads), not idle spinning, so the shorter spin changes nothing there. In the decode stage our run-time uses a quarter to a third fewer CPU-seconds for the same wall time.

## First full-size job in one go (magi2d in the minimal image; results/server_fullsize_v08.txt)
- Request: one reference image (896x512 PNG), 896x512, 10 s, 100 steps, refined to 1920x1088 (5 steps), seed 20261129. Until now the stages had been run at full size only separately.
- 1,182 s in total = 19.7 min: text 3.8 s, reference 0.7 s, sampling 988.4 s (9.88 s per step), refiner 173.3 s, decode + MP4 15.8 s (video 13.7 s on the cards, audio 2.2 s on the CPU beside it, H.264 + AAC + file 1.9 s). No warnings.
- CPU: 7.9 hardware threads busy on average while sampling, 4.0 while refining. Card temperatures at the three moments they were read: 64-75 C early in sampling, 70-81 C at step 12, 68-80 C right after the job.
- The file read back with FFmpeg's reader: H.264 High 1920x1088, 249 frames at 25 fps (0.04 s apart, 0 to 9.92 s), BT.709 tagged; AAC 44.1 kHz stereo, 10.0 s, 223 kb/s. Contact sheet runs/i2v_barista_v08_1080p_sheet.png: the scene of the prompt with the person of the reference image.
- Not judged here: how the audio sounds (operator's ears).
