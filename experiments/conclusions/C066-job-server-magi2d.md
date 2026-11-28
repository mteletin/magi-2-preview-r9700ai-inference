---
id: C066
title: magi2d, the job server: one process keeps the engine resident and serves a native job API (queue, per-user fairness, metadata) and the ComfyUI subset the Mobvision dispatcher uses; end-to-end flows pass; results differ from the command-line sampler only by the model's numerical chaos
kind: conclusion
basis: experiment (live server on the box, 4 GPUs)
status: settled for what was tested (listed below); not yet driven by the real dispatcher, not yet a gpu-profiles profile
date: 2026-11-29
depends_on: C062 C064 C065
---

Code: engine/server/{magi2d.hip, http.hpp, vae_worker.py, build.sh}, engine/hip/rt/sampler.hpp (sampling loop shared with sample_gpu), scripts/server/{start.sh, stop.sh, test_comfy_flow.py, test_native_api.py}. API reference: docs/server-api.md.

## Shape
- One C++ process (hipcc, OpenMP for the CPU text encoder): HTTP/1.1 + WebSocket server written on POSIX sockets (no library: keep-alive, chunked and Content-Length bodies, multipart uploads, file responses, RFC 6455 frames), scheduler, text encoder + tokenizer in process, the four-GPU engine resident (6.92 GB of weights per card; per-job buffers are allocated for the job's layout and freed after sampling).
- The three convolutional VAE stages (Wan 2.2 image encoder, turbo video decoder, Stable Audio decoder) and the MP4 muxer still run the fork's PyTorch code in vae_worker.py, a child process started once before the engine (fork + exec), one GPU visible, models resident, cached VRAM returned after every call.
- Scheduler: one job at a time; queue with "least recently served user first" (round robin across users, FIFO within a user; a newcomer is not stuck behind another user's backlog); limits 64 queued, 16 per user; finished jobs persisted in server/state/history.json.
- Two surfaces over the same scheduler: native /api/v1 (user id, free metadata, positions, cancel, status) and the ComfyUI subset from docs/api-contract-mobvision.md (a prompt is only accepted when it can start at once: 503 "busy" otherwise).

## Measured
- Start: 42 s the first time (22.7 s to encode and cache the default negative prompt, 20 s engine), about 20 s afterwards. Job calls answer 503 until ready.
- ComfyUI flow (scripts/server/test_comfy_flow.py, 256x144, 6 steps, one reference image): upload 200; POST /prompt 200; a second POST while busy 503 busy; /queue echoes the graph; 6 progress frames for node "12" (1/6 .. 6/6) plus status and the final executing frame; history "success" with outputs.16.videos[0]; /view returned the MP4; timings text 2.3 s, reference 1.8 s (0.2 s once the encoder is loaded), sampling 28.8 s then 13.3 s (first job includes kernel warm-up), decode 3.4 s then 1.8 s.
- Cleanup with the real token file: removed output and latents of the job and its history entry; without / with a wrong token 401.
- Native API (scripts/server/test_native_api.py): missing user_id and oversize requests rejected with clear 400s; with A1 running and A2, A3, B1, C1, B2 submitted the queue order was B1, C1, A2, B2, A3 as designed; a queued job (A3) and a running job (C1, during sampling) were cancelled; finish order A1, B1, C1 (cancelled), A2, B2; metadata returned unchanged; history restored after a restart (3 jobs).
- Eight jobs with different layouts back to back: VRAM in use returned to 9.7 GB on cards 0-2 and 11.1 GB on the card that also hosts the VAE models (9.5 GB before the first job): no growing leak.
- Same job through the server and through sample_gpu (same prompt, seed, image, 6 steps): video cosine 0.91, audio 0.79. Control: two sample_gpu runs whose only difference is the reference latent encoded on CPU vs GPU (relative difference 1e-6) give video cosine 0.90, audio 0.70. So the server differs from the command line by no more than two command-line runs differ from each other: the model's routing chaos (C031, C061), not a server defect. The sampling loop itself is shared code and sample_gpu stayed bit-identical after the extraction.
- Full-size job through the server: see the addendum.

## Bugs found while building it
- The reference encoder must be created in fp32 explicitly when it runs on a GPU (the fork's float32_copy cannot reload a VAE built from a state dict); fixed in vae_worker.py and oracle_ref_encode.py.
- Prompt files are stripped of surrounding white space (te_encode @file), as SandAI's entry point does; the unstripped negative prompt gave 430 tokens instead of 429.

## Not done
- Not driven by the real Mobvision dispatcher yet; port, client id and the reference/negative inputs of the graph are our proposals until the ai-tlt side confirms.
- No profile in the gpu-profiles switcher: starting magi2d while ComfyUI or DeepSeek hold the GPUs is the operator's/switcher's job.
- A HIP runtime error still ends the process (docker restarts it; the running job is lost and reported as missing).
- The VAE stages and the muxer are not native; no TLS and no authentication beyond the cleanup token (LAN service, like the ComfyUI workers).

## Addendum: first full-size job through the server
Native API, user "operator", prompt = calibration prompt sp_en_news, seed 7, 896x512, 10 s, 100 steps: done in 959 s (16.0 min) end to end: text 2.7 s, sampling 932.5 s (9.32 s per step, cards at their 110 C limit as in C063), decode + mux 23.9 s. Output server/output/tests/news_540p_server_00001_.mp4 (anchor in a dark suit at a studio desk, as prompted; contact sheet next to it); latents kept in server/latents/tests/. During the job /gpu_temps reported thermal_throttling = true for two cards for most of the run: a dispatcher that "holds back on throttling cards" must not read that as a fault of the running job.
Also checked on the live server while that job ran: chunked request bodies (as .NET's JSON content sends them), keep-alive reuse, curl's multipart upload with "Expect: 100-continue" (stored file identical to the source), /view of an input file, and a path-traversal attempt on /view (400).
