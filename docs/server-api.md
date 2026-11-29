# magi2d - API of the MAGI-2 job server

One process on the box (container `magi2d`, port 8192) keeps the model resident on the four GPUs and runs one job at a time:
prompt -> text features (our encoder, CPU) -> optional reference images -> sampling on the GPUs -> optional refiner to 1080p
(also on the GPUs) -> MP4 with audio.
Start / stop: `scripts/server/start.sh`, `scripts/server/stop.sh`. Logs: `docker logs -f magi2d`. Source: `engine/server/`.
The server needs the four GPUs for itself (stop the other GPU profile first). While the weights load (about 20 s, 45 s the very
first time) job calls answer 503; telemetry always answers. It listens on the LAN without authentication (only the cleanup call
takes a token), like the ComfyUI workers it replaces.

Data on disk (`/root/magi2/server/`): `input/` uploads, `output/` videos, `latents/` the 540p latents of every job (kept for the
1080p refiner), `state/history.json` finished jobs (survives restarts), `state/negative_default.safetensors` cache.

## Job parameters (both surfaces)

| field | type | default | notes |
|---|---|---|---|
| `prompt` | string | required | plain text, or SandAI's enhancer JSON (flattened as their pipeline does) |
| `negative_prompt` | string | built-in | absent or null = the model authors' negative prompt (cached); a custom one costs one more text encode |
| `images` | list of strings | none | paths under `input/` of files uploaded before, in `<Figure 1>`, `<Figure 2>`, ... order |
| `reference_hint` | `auto` / `always` / `never` | `auto` | see "Reference images" |
| `seed` | integer 0..2^53-1 | 0 | same seed + same inputs = same clip up to the model's numerical chaos (see C061) |
| `steps` | integer 1..200 | 100 | |
| `width`, `height` | multiples of 16 | 896 x 512 | clip limit 57,344 video tokens = 896x512 for 10 s |
| `seconds` | 0.32..10 | 10 | the model is trained on 10 s |
| `refine` | true / false | false | also run the refiner: see "Refiner" |
| `refine_width`, `refine_height` | multiples of 16 | from the preview size | 1920 x 1088 for 896 x 512 |
| `refine_steps` | integer 1..20 | 5 | |
| `refine_cfg` | 1..10 | 2.0 | 1 = no guidance, half the refiner time |

Guidance of the sampler is fixed (video 5, audio 7). Video is 12.5 fps (125 frames for 10 s), or 25 fps (249 frames) after the
refiner. MP4 with the index first ("fast start"): H.264 High (CRF 23), BT.709 limited range and tagged as such; AAC-LC stereo
44.1 kHz at 256 kb/s (server options `--crf`, `--aac-kbps`). Files written before magi2d 0.6 had 540p video at 25 fps (5 s of
video for 10 s of audio) and untagged BT.601 colour.

### Reference images
Each image conditions the clip through extra rows plus one text vector pooled over its `<Figure N>` token in the prompt.
An image whose `<Figure N>` does not appear in the prompt would condition nothing, so such a job is rejected when it is submitted
(400; on the ComfyUI surface with the sampler node in `node_errors`). `<Figure 1>` is covered by the hint sentence unless the
request sets `reference_hint` to `never`.
`reference_hint`:
- `always`: append SandAI's sentence "The first frame refers to <Figure 1>" whenever the job has images (their pipeline's behaviour);
- `auto` (default): append it for a single image when the prompt does not mention `<Figure`; also append it when the prompt never
  mentions `<Figure 1>` (otherwise image 1 would be ignored); prompts that address their figures themselves are left as written;
- `never`: never append.
Each 896x512 reference adds about 5 % to the sampling time. Limits: 8 images and 70,000 video rows in total (the 896x512 clip plus up to seven 16:9 references).

### Refiner (the model's second stage, 540p -> 1080p)
The refiner takes the finished 540p video latent, upsamples it to the refined size and to twice the frame rate, adds noise and
denoises it in 5 guided steps with the same prompt. It changes the picture only: the audio is the 540p stage's.
- In one job: `"refine": true`. The job's stages are text, [reference,] sample, refine, decode; `step` counts the sampler steps and
  then the refiner steps (`steps` = their sum). Only the refined MP4 is produced; the 540p latents are kept as for any job.
- Later, for a clip you have already seen: `POST /api/v1/jobs/<id>/refine` (below) starts from the saved latents of that job.
- Default size: long side x 15/7, short side x 17/8, rounded to 16 (896x512 -> 1920x1088, the model's 1080p tier). Limit 514,080
  video tokens = 1920x1088 for 10 s.
- Time at full size on this box: about 172 s for the refiner plus about 19 s to decode and encode 249 frames at 1080p (a 540p decode
  stage is 3.3 s), so a job with `refine` takes about 19 min instead of 16, and refining a finished job 3.2 min.
- The refiner's weights (6.1 GB per card) are on the cards only while a job refines.

## Native API

- `POST /api/v1/jobs` - body: the parameters above plus `user_id` (required), optional `meta` (any JSON, returned unchanged),
  `client_id` (to receive WebSocket progress), `filename_prefix` (default `jobs/<id>`). Answer 202 `{"job_id","number","position"}`.
  400 = invalid request (message says why), 429 = queue full (64) or too many queued jobs for this user (16), 503 = not ready.
- `POST /api/v1/jobs/<id>/refine` - refine a finished job from its saved latents. Body (all optional): `refine_width`, `refine_height`,
  `refine_steps`, `refine_cfg`, `user_id` (default: the job's user), `meta`, `client_id`, `filename_prefix`. Answer 202
  `{"job_id","number","position","source_job"}`: a new job (stages text, refine, decode) queued like any other; its `params.source_job`
  names the original. 404 = no such job, 409 = the job has not finished, its latents were cleaned up, or it is itself a refinement.
- `GET /api/v1/jobs[?user_id=..&state=queued|running|done|failed|cancelled&limit=100]` - running job, queue in the order it will
  run, then finished jobs (newest first).
- `GET /api/v1/jobs/<id>` - one job: `state`, `stage` (text, reference, sample, refine, decode), `step`/`steps`, `position`, timestamps,
  `params`, `meta`, `output` (`filename`, `subfolder`, `type`), `error`, `warnings`, `timings` (`text_s`, `reference_s`, `sample_s`,
  `refine_s`, `decode_s`, and inside the decode stage `video_decode_s` (GPUs), `audio_decode_s` (CPU, at the same time) and
  `encode_s` (H.264 + AAC + MP4)).
- `GET /api/v1/jobs/<id>/video` - the MP4 (409 until the job is done).
- `DELETE /api/v1/jobs/<id>` - cancel: a queued job leaves the queue, a running job stops at its next sampler step.
- `GET /api/v1/status` - version, engine state, running job, queue length, limits, GPU telemetry.

Queue and fairness: jobs wait in a queue; the next job always belongs to the user who was served least recently (a user who has not
run yet goes first), first in first out within a user. With several users waiting this is a round robin of one job per user, and a
newcomer does not wait behind another user's backlog. Example: A1 running, then A2, A3, B1, C1, B2 arrive -> order B1, C1, A2, B2, A3.

## ComfyUI-compatible subset (what the Mobvision dispatcher uses; contract in docs/api-contract-mobvision.md)

- `GET /prompt` -> `{"exec_info":{"queue_remaining":n}}`; `GET /queue` -> `queue_running` / `queue_pending`, items
  `[number, prompt_id, graph, {"client_id","user_id"}, [save node]]` with the submitted graph echoed.
- `POST /prompt` `{"client_id":..,"prompt":{graph}[,"extra_data":{"user_id":..,...}]}` -> `{"prompt_id","number","node_errors":{}}`.
  The graph needs a node with `class_type` `Magi2Sampler` (inputs = the job parameters, including the `refine` ones) and one `SaveVideo` (`filename_prefix`).
  A prompt posted while another job runs is queued, as in ComfyUI (it shows in `queue_pending` and `POST /queue {"delete":[id]}`
  removes it before it starts). 400 with `error.type` `invalid_prompt` for a bad graph; 400 with `error.type`
  `prompt_outputs_failed_validation` and the sampler node in `node_errors` for a bad input of that node (size, steps, an image that
  the prompt never mentions, ...); 503 `queue_full` only at the queue limits (64 jobs, 16 per client).
- `GET /ws?clientId=..` - WebSocket text frames: one `status` on connect, one `progress` per sampler step
  (`{"type":"progress","data":{"value","max","prompt_id","node"}}`, node = the sampler node; with `refine`, max = sampler steps +
  refiner steps and the refiner's steps are slower, about 34 s each), one `executing` with node null at the end.
  Nothing is sent during text encoding or decoding. Progress goes only to the client id that queued the job.
- `GET /history/<prompt_id>` -> `{}` or `{id: {"prompt","outputs":{"<save node>":{"videos":[{"filename","subfolder","type":"output"}]}},
  "status":{"status_str":"success"|"error","completed","messages"}, "magi2": <native job object>}}`. A failed job has
  `["execution_error",{"exception_message","node_type",..}]`, a cancelled one `["execution_interrupted",{..}]`. `GET /history` lists all.
- `GET /view?filename=..&subfolder=..&type=output|input` - the file.
- `POST /upload/image` (multipart: `image`, optional `subfolder`, `overwrite`) -> `{"name","subfolder","type":"input"}`.
  The file is decoded once on arrival (magi2d 0.7): PNG (any colour type, 8 / 16 bit, interlaced or not) and JPEG (baseline or
  progressive, grey / colour / CMYK) are accepted; anything else, and damaged or truncated files, get `400 {"error": "this file
  cannot be used as a reference image: <reason>"}` (for example `unsupported image format: webp (PNG and JPEG are supported)`).
  Limits: 120 megapixels per image, 256 MB per request (measured: a 25 MB file or a 108-megapixel JPEG answers in 0.5-1.4 s).
  The EXIF orientation is applied, alpha is dropped, as ComfyUI's LoadImage does. With
  `--ref-encoder torch` (the earlier Pillow path) uploads are stored unchecked.
- `POST /interrupt` (`{"prompt_id":..}` or empty = the running job), `POST /queue` `{"delete":[ids]}` or `{"clear":true}`,
  `POST /history` `{"delete":[ids]}` or `{"clear":true}` (entries only, files stay).
- `POST /mobvision/cleanup` `{"job":"<32 hex>"}` with header `X-Mobvision-Token` (same token file as the ComfyUI node; 503 if the
  file is missing): removes `output/mvh3/<job>_*`, `latents/mvh3/<job>_*`, `input/mvh3/<job>/` and the job's history entry.
- `GET /gpu_temps[?all=1]` - same JSON as the ComfyUI `gpu_stats` node (all four cards). `GET /system_stats` - minimal.

## Tests
`scripts/server/test_comfy_flow.py` (upload, submit, progress frames, history, download, cleanup) and
`scripts/server/test_native_api.py` (validation, fairness order, cancel queued / running) and `scripts/server/test_refine.py`
(refine options, a job that samples and refines, refinement from saved latents, cancel while refining) run against a live server.

## Reference images (magi2d 0.7)
A reference image is fitted inside a white canvas whose long edge is the clip's longer side and whose aspect is the image's,
then both sides are floored to multiples of 32 (so an image is never cropped, only scaled; an image more elongated than 28:1 for
an 896-pixel clip is refused). It is encoded by the Wan 2.2 image encoder in fp32 on the CPU: 0.9 s for a 16:9 image at 896x512.
Server options: `--ref-encoder native|torch` (default native). With all stage options at their defaults the server starts no
Python process. `scripts/server/start.sh` runs it in the minimal image `magi2-run` when that exists (build it once with
`scripts/build_runtime_image.sh`), else in the build image; `IMAGE=...` overrides. Environment: `OMP_NUM_THREADS` (CPU threads,
default all), `MAGI2_SPIN_US` (how long idle CPU threads spin before sleeping, default 5000).
Test: `scripts/server/test_reference.py`.
