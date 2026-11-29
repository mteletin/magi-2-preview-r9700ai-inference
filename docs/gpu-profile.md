# MAGI-2 as a profile of the box's GPU switcher

The four cards serve one thing at a time. The box's switcher (`/root/gpu-profiles`, service `gpu-profiles`, API on :5080, key in
`/etc/gpu-profiles/env`) knows named profiles and guarantees that only one runs: `comfyui` (the four H3 MiniMax ComfyUI workers)
and `deepseek` (Strata). MAGI-2 becomes a third one, `magi2`. Status 2026-11-29: prepared, NOT installed (operator's go-ahead
pending; until then `magi2d` is started and stopped by hand and the switcher does not know about it).

## What the profile is
The switcher needs no code change: a profile of kind "Containers" starts and stops an existing container by name and waits for
its readiness URLs. `GET /queue` of magi2d answers 503 while the weights load and 200 when jobs are accepted.

Add under `Switcher.Profiles` in `/opt/gpu-profiles/api/appsettings.json` (and in the source, `/root/gpu-profiles/api/appsettings.json`):
```json
"magi2": {
  "Description": "MAGI-2 video+audio engine (magi2d job server), one engine across 4x R9700, :8192",
  "Kind": "Containers",
  "Containers": ["magi2d"],
  "HealthUrls": ["http://127.0.0.1:8192/queue"],
  "StartTimeoutSeconds": 600,
  "StopTimeoutSeconds": 90
}
```
then `systemctl restart gpu-profiles` (on start it only re-applies the recorded active profile; with none recorded it touches
nothing) and `POST /api/switch/magi2` once, so that the recorded state matches what runs and a reboot brings MAGI-2 back.

The container must exist: `scripts/server/start.sh` creates (and starts) it; `scripts/server/stop.sh` stops it without removing
it. Run `start.sh` again after changing its options or the image; a rebuilt `magi2d` binary is picked up by a plain restart
because `/root/magi2` is mounted.

## The API a client uses (header `X-Api-Key`)
| call | answer |
|---|---|
| `GET /api/status` | `active` (absent when nothing is recorded), `busy`, `profiles[]` with `name`, `description`, `running`, `total`, `ready` |
| `POST /api/switch/<profile>` | 202 `{job, poll}`; 409 when another operation runs; 404 for an unknown profile |
| `GET /api/jobs/<id>` | `state` Running / Succeeded / Failed, `error`, `log[]` |
| `POST /api/stop` | stops every profile (GPUs idle) and clears the recorded one |

A switch stops the other profiles first: a MAGI-2 job is cancelled at its next sampler step, H3 and DeepSeek work in progress is
lost. Time until ready: MAGI-2 about 25-40 s, the H3 workers a few minutes, DeepSeek up to an hour (model load).
A model is usable only while its profile is `active` and `ready`: H3 MiniMax needs `comfyui`, MAGI-2 needs `magi2`.
