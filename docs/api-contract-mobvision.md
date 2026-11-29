# API contract for the MAGI-2 worker (agreed with the ai-tlt side on 2026-11-28; server NOT built yet)
Source: the Claude session working in the ai-tlt workspace read this from its current code (workers/generation/H3ComfyClient.cs, H3DispatchService.cs, H3ProgressListener.cs) and relayed the operator's decisions. Recorded here so the last phase (PLAN.md "Final phase") builds the right thing.

## Shape
A small server on the box that speaks the subset of the ComfyUI HTTP/WebSocket API the dispatcher already uses. ONE worker = the whole box (all 4 GPUs), one base URL, no path prefix, one job at a time. The box is either 4 ComfyUI workers (8188-8191) or 1 MAGI worker, never both.
Who talks to it: one dispatcher (the ai-tlt-workers "generation" worker). The queue, users, references and fairness live in ai-tlt-tools (Postgres, per-user round robin, max in flight per user). The box is a plain executor and must keep no queue of its own for this traffic.
Network: the dispatcher reaches the box through a TCP relay; a new port has to be opened there by the ai-tlt side. Proposed port 8192 (free on the box). No auth except the cleanup token.

## Calls, in the order the dispatcher makes them
- GET /prompt (every 30 s): reads exec_info.queue_remaining. Non-2xx = unreachable.
- GET /queue (before every claim): any item in queue_running or queue_pending = busy. Items are [number, prompt_id, graph, {"client_id":..}, outputs]; the graph must be echoed, because the dispatcher re-adopts a running job after ITS restart by finding the first node with class_type "SaveVideo" and reading inputs.filename_prefix.
- POST /upload/image (multipart: image, subfolder=mvh3/<32hex>, overwrite=true): accept; unused by MAGI for now.
- POST /prompt {"client_id":"aitlt-h3-<host>","prompt":{graph}} -> {"prompt_id":..}. A non-2xx answer or a missing prompt_id is a FINAL rejection (reads error.message / node_errors). Never accept a prompt that cannot start immediately.
- GET /ws?clientId=<client_id>: text frames {"type":"progress","data":{"prompt_id":..,"node":"12","value":v,"max":m}}; only node "12" counts; send one per sampler step, nothing during text encoding or decoding, never max 0. Progress goes only to the client that queued the prompt.
- GET /history/<prompt_id> (every 3 s): <id>.status.status_str ("success" or not), <id>.status.messages (["execution_error",{"exception_message","node_type"}]), <id>.outputs. Missing entry + not in /queue = LOST (requeued). Keep the entry until cleanup.
- Result: first .mp4/.webm/.mkv with type "output" in outputs.<node>.{images|videos|gifs}[] (fields filename, subfolder, type); GET /view?filename=..&subfolder=..&type=output, whole body in one request (10 min timeout per request).
- POST /mobvision/cleanup {"job":"<32hex>"} with header X-Mobvision-Token (same token file as the ComfyUI node): removes the output and the mvh3/<32hex> input folder.
- POST /interrupt {"prompt_id":..}: stop that prompt only. POST /queue {"delete":[prompt_id]} for a pending one.
- GET /gpu_temps?all=1 (every 5 s): MUST be served by the MAGI server with the same JSON as the existing ComfyUI custom node (/root/comfy/custom_nodes/gpu_stats): {"gpus":[{"pci","render_node","temp_junction_c","temp_junction_limit_c","busy_percent","vram_used_mb","vram_total_mb","power_w","perf_level","thermal_throttling"}, ... all 4 cards, real PCI addresses, null for unreadable sensors, thermal_throttling a JSON boolean]}. The dispatcher refuses to start ANY job when this is older than 60 s and holds back on hot or throttling cards; the GPU strip in Mobvision and studio is drawn from it.
- While the GPUs belong to another profile: 503 on /queue and /prompt (or be down); jobs then wait on their side.

## Graph and result
{"12":{"class_type":"Magi2Sampler","inputs":{"prompt":"...","seed":123,"steps":100,"width":896,"height":512,"seconds":10}},
 "16":{"class_type":"SaveVideo","inputs":{"filename_prefix":"mvh3/<32hex>","format":"mp4","codec":"h264"}}}
History on success: {"<prompt_id>":{"status":{"status_str":"success","completed":true,"messages":[]},"outputs":{"16":{"videos":[{"filename":"<32hex>_00001_.mp4","subfolder":"mvh3","type":"output"}]}}}}
Job id = Guid as 32 hex digits. Dispatcher rules: heartbeat refreshed every 3 s; stale after 15 min of the box not answering (requeue, max 2 attempts); a failed run is final.

## Parameters sent to the ai-tlt side (proposals marked *)
Port 8192*; model id "magi-2", label "MAGI-2 Preview"*; sizes 896x512 (256x144 only as a smoke test); steps default 100, accept 10-100; seconds 10 only; seed 0..2^53-1; no negative prompt input (fixed built-in), guidance fixed (video 5, audio 7); English prompts, suggested cap 2000 characters (tokenizer truncates at 7000 tokens); no references; output H.264 896x512 125 frames at 12.5 fps + AAC stereo; optional WAV under a non-video key; cancel at the next step boundary.

## Not ready on the box
1. The server itself (last phase). 2. Text encoding of arbitrary prompts (engine runs from precomputed embeddings today). 3. A MAGI profile in the gpu-profiles switcher and the rule for who switches.
Status 2026-11-29: all three exist. The profile is `magi2` (docs/gpu-profile.md); who may switch is decided on the ai-tlt side (operator: superadmin only).
Open point for the operator: a legacy dispatcher with client id prefix "mobvision-h3-" may still share the box.

## Feature requests from the ai-tlt side (2026-11-28, later message) and what the fork's code says. Not agreed, not built; operator to prioritise.
1. Reference images, 1..N, mapped to "<Figure 1>".."<Figure N>" written by the caller into the prompt.
   Fork facts (comfy/ldm/magi2/model.py Magi2Layout/_forward, comfy_extras/nodes/nodes_magi2.py): the forward takes a LIST of references. Per reference: Wan 2.2 fp32 encoder mean of the image (letterboxed on white to the clip's long edge, floored to multiples of 32, one latent frame, normalised) appended to the video rows; one 5120-wide vector appended to the text rows = mean of the text encoder's hidden states over the prompt tokens overlapping "<Figure k>". Layout [video, reference images | audio | text, reference tokens]; references sit at time offset T+2+index, carry timestep 0, and go on both positive and negative conditioning. The node exposes one image and appends "The first frame refers to <Figure 1>".
   Engine impact: new work (layout with reference rows, positions, per-token time, Wan 2.2 encode step; weights are in the checkpoint's vae folder). 1,792 extra tokens per 896x512 reference (~6% more attention time each). Requested rule: append the first-frame hint only for a plain single-image request without "<Figure" in the prompt.
   Proposed graph input: node "12" inputs.images = ["mvh3/<32hex>/a.png", ...] in Figure order.
2. Negative prompt as a per-request string (may be empty): no engine change; node "12" inputs.negative_prompt (absent = built-in default). Needs the text encoder on the box. Their reason: the default negative list (deadpan, flat delivery, multiple speakers, music, ...) fights dialogue/comedy prompts.
3. Enhancer-schema JSON prompts through SandAI's full renderer (pe_markdown.render_markdown): the fork converts JSON with "global_layer" through json_to_compact_markdown ("the training-time text form" per its docstring) and passes any other string unchanged; the full renderer is not in the fork. Offered: they render to text and send plain text, or supply the renderer source to port.
4. Sizes: 896x512 yes; 448x256 (fork's 272p preset) supported in principle, not run yet; 1920x1088 needs the refiner (not implemented).

## Status update 2026-11-29 (box side)
- Text encoding of arbitrary prompts: READY on the box (our C++ encoder on the CPU, 2-5 s per prompt, 25 s for a 429-token negative prompt; the default negative is cached). Per-request negative prompts (feature request 2) therefore need no further engine work.
- Reference images (feature request 1): IMPLEMENTED and validated (experiments/conclusions/C065). 1..N images in Figure order; each 896x512 reference adds ~5% to the sampling time. Entry point today: scripts/generate.sh <name> <prompt> --image a.png [--image b.png] [--hint always|auto|never].
  Hint rule: SandAI's own pipeline ALWAYS appends "The first frame refers to <Figure 1>" when a job has images (plain text: glued to the end as "reference_layer:The first frame refers to <Figure 1>"; JSON-object prompt: reference_layer = [that sentence]). Default on the box = always (what the model's pipeline does). The rule requested by the ai-tlt side (only for a single image and a prompt without "<Figure") exists as hint=auto. Which one the API uses is the operator's decision.
  SandAI orders several images by the sorted key strings of {"<Figure N>": path}; the box takes them in Figure-number order (identical up to 9 images).
- Structured prompts (feature request 3): the box flattens enhancer-schema JSON exactly as SandAI's json_to_compact_markdown (417 test cases identical to the fork). SandAI's fuller renderer (prompt_enhancement/pe_markdown.py) is now cached at docs-cache/sandai-src but is not ported; it belongs to their prompt-enhancement step (an LLM rewriting the prompt), which the box does not run.
- Tokenizer note for anyone comparing token counts: MAGI-2's tokenizer isolates digits and capitals A-U (C064), so counts are higher than stock Qwen tokenisation.

## Status update 2026-11-29 (later): refiner available on the worker
- `Magi2Sampler` inputs accept `refine` (bool), `refine_width`, `refine_height`, `refine_steps`, `refine_cfg`. With `refine: true` the job returns the 1920x1088, 25 fps clip instead of the 896x512, 12.5 fps one; same audio. Progress frames then count sampler steps + refiner steps (`max` = their sum).
- Time: about 21.5 min per job with `refine` instead of 16 (refiner 170 s, 1080p decode 175 s, no 540p decode).
- Refining a clip that was already delivered at 540p is a native call, `POST /api/v1/jobs/<prompt_id>/refine` (new job id in the answer); it needs the job's latents, which `/mobvision/cleanup` removes.

## Agreed with the ai-tlt side on 2026-11-29 (their answers, checked against ai-tlt-workers/workers/generation; implemented in magi2d 0.3)
- Reference hint: default `auto` (operator asked the two sides to decide this together). Users do not type tokens: the dispatcher uploads the reference slots in order and the prompt skill writes `<Figure 1>`..`<Figure N>`. A job whose prompt never mentions one of its images is rejected at POST /prompt with HTTP 400 and the sampler node in `node_errors` (a non-2xx answer is final in the dispatcher, which is right for a bad prompt, and it saves a 16-21 min render). Prompt format: plain text until their operator decides otherwise (their recommendation: they render the enhancer JSON to text themselves).
- Graph: `Magi2Sampler` inputs as named in docs/server-api.md; `images` = the upload widget values (`mvh3/<32hex>/<name>`); `SaveVideo.filename_prefix` = `mvh3/<32hex>`. The sampler node is "12": they keep only node "12" progress frames; refiner steps arrive as the same node with max = sampler + refiner steps from the first frame.
- Port 8192, one worker = the whole box; they add an 8192 frontend on the relay (.87) when wiring it.
- Busy: POST /prompt QUEUES when a job is running (changed from 503 `busy`). Their SubmitAsync treats any non-2xx as a rejected prompt, fails the job for good and marks the worker unhealthy, and a native job could land between their GET /queue and their POST.
- `extra_data.user_id`: optional, they do not send it.
- Calls they make, all confirmed present with these shapes: GET /prompt (exec_info.queue_remaining); GET /queue (items [number, prompt_id, graph, {client_id}, outputs]; they read the job id from the SaveVideo prefix in the graph); POST /queue {"delete":[id]}; POST /interrupt {"prompt_id"} (stops only that prompt); /ws?clientId= progress frames; GET /history/<id> (status_str, outputs.<node>.videos[] with type "output", messages with execution_error {exception_message, node_type}; absent from history and queue = lost); GET /view; POST /mobvision/cleanup (2xx removed, 401 bad token, 503 no token file); GET /gpu_temps?all=1 (gpus[] with pci, render_node, temp_junction_c, temp_junction_limit_c, busy_percent, vram_used_mb, vram_total_mb, power_w, perf_level, thermal_throttling).
- Thermal: their rule for MAGI will gate on temperature only ("any card at 110 C or more blocks the next MAGI job; resume when all are below 100 C") and ignore the flag. Measured here (results/thermal_refine_server_job.txt, C063): during sampling and refining the hottest card sits at its 110 C limit, the others at 92-106 C; `thermal_throttling` is just "junction >= limit" at the moment of the read (no latch) and clears within about 10 s of the load ending (110 -> 96 C in 10 s, 83 C in 20 s).
## Status update 2026-11-29 (evening): native video decoder
- The decode stage of a job is now 3.3 s at 896x512 and about 19 s at 1920x1088 (was 24 s and 175 s). A job with `refine` takes about 19 min, refining a delivered clip about 3.2 min. The silent period at the end of a job (no progress frames during decode) is correspondingly short.
## Status update 2026-11-29 (night): MP4 written by the server itself (magi2d 0.6)
- Output files: 896x512 clips are 125 frames at 12.5 fps = 10.00 s; refined clips 249 frames at 25 fps; AAC-LC 256 kb/s; BT.709, tagged; index before the media data. Before 0.6 the 896x512 files carried their 125 frames at 25 fps (5 s of video under 10 s of audio): any 540p file fetched from the worker before this version should be regenerated (none went through the dispatcher).
- Decode stage 3.7 s (540p) / 17 s (1080p).

## Status update 2026-11-29 (late night): reference images handled by the server itself (magi2d 0.7)
- No change to calls, graph, progress or outputs.
- POST /upload/image now checks the file: PNG and JPEG are accepted; other formats (WebP, GIF, BMP, TIFF, HEIC, AVIF) and damaged files are answered with 400 `{"error": "this file cannot be used as a reference image: <reason>"}`. Earlier any bytes were stored and a bad file failed the job at the reference stage.
- The EXIF orientation is applied (phone photos arrive upright), as ComfyUI's LoadImage does; the earlier worker path did not.
- Asked the ai-tlt side (message of 2026-11-29): which formats its uploads can have, whether it converts before uploading, the largest dimensions. No answer yet at the time of writing; until then the 400 is the contract for other formats.
- Answer of the ai-tlt side (2026-11-29, evening): it uploads PNG and JPEG only, byte for byte; WebP and GIF (first frame) are converted to PNG on its side, without downscaling; its gallery caps images at 25 MB. So the 400 for other formats stays as the contract and no further decoder is needed here.
- Checked against that cap on the running server (results/server_large_uploads.txt): files up to 25.1 MB and 108 megapixels are accepted, an upload answers in 0.3-1.4 s and the reference stage of a job takes up to about 2.3 s instead of 0.7 s. Limits here: 256 MB per request, 120 megapixels per image (above that: 400 with the reason).

## Status update 2026-11-29 (evening): live on the ai-tlt side
- The ai-tlt side pushed and deployed its MAGI-2 work on the operator's go (relayed from this session) and reports the model live since about 18:55 UTC. First job through the whole chain: results/first_app_side_job.txt.
- Shape it sends, by the operator's ruling there: always 10 s at 896x512, or that clip refined to 1920x1088; landscape only; steps 20-100, default 100 (clamped by its tools server for studio, mobvision and MCP). No other sizes or lengths. Its release tags: tools `magi2-shape-2026-11-29`, studio `studio-magi2-shape-2026-11-29`, mobvision `mobvision-magi2-shape-2026-11-29`.
- Path: its generation worker (client id `aitlt-h3-ai-tlt-workers`) -> relay relay-host:8192 -> this box :8192. The worker fetches the clip and calls the cleanup, so nothing of a finished job stays here. A thermal gate on its side holds the next job while any card reports 110 C or more and releases it when all are below 100 C.
- Reference images arrive as PNG or JPEG only, up to 25 MB (results/server_large_uploads.txt).
- Steps: 10 is not usable, 20 and up hold together on the one request compared here (results/steps_ladder.txt). Time: about 10 s per step plus about 8 s, plus about 3 min for the refiner.
- Not built on its side: the superadmin switch between the GPU profiles (not approved there). The profile `magi2` exists on the box (docs/gpu-profile.md).

