# MAGI-2 as a profile of the box's GPU switcher

The four cards serve one thing at a time. The box's switcher (`/root/gpu-profiles`, service `gpu-profiles`, API on :5080, key in
`/etc/gpu-profiles/env`) knows named profiles and guarantees that only one runs: `comfyui` (the four H3 MiniMax ComfyUI workers),
`deepseek` (Strata) and, since 2026-11-29, `magi2` (this server).

Status 2026-11-29: installed on the operator's go, `magi2` is the recorded profile, the server runs under it.
Raw log of the installation and its checks: `results/gpu_profile_magi2_install.txt`.

## What the profile is
The switcher needed no code change: a profile of kind "Containers" starts and stops an existing container by name and waits for
its readiness URLs. `GET /queue` of magi2d answers 503 while the weights load and 200 when jobs are accepted.

Under `Switcher.Profiles` in `/opt/gpu-profiles/api/appsettings.json` (and in the source, `/root/gpu-profiles/api/appsettings.json`;
the files from before the change are kept beside them as `appsettings.json.before-magi2`):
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
followed by `systemctl restart gpu-profiles` (on start the service only re-applies the recorded profile; with none recorded it
touches nothing) and one `POST /api/switch/magi2`, which recorded the profile. To remove it: switch to another profile or stop,
put the `.before-magi2` files back, restart the service.

## Measured on installation
| step | result |
|---|---|
| service restart with the server running | server untouched |
| switch to `magi2` with the server already running | recorded, server not restarted (under 1 s) |
| stop (what a switch to another profile starts with) | server exits cleanly in 0.9 s; 61 MB of VRAM left in use per card |
| switch to `magi2` from stopped (also what a reboot does) | ready in 24.3 s (weights 20.7 s) |

Not tested: a real reboot, and a switch to `comfyui` or `deepseek` and back (they start production services).

## Day to day
- `scripts/server/profile.sh` shows what runs; `profile.sh switch magi2 | comfyui | deepseek` switches; `profile.sh stop` idles
  the cards. It reads the key from `/etc/gpu-profiles/env`.
- After a reboot the switcher starts the recorded profile again (the container itself has no restart policy).
- `scripts/server/start.sh` creates and starts the container; it is needed once, and again after changing its options or the
  image. It does not ask the switcher: run it only while `magi2` (or nothing) is the recorded profile, otherwise two services
  share the cards. A rebuilt `magi2d` binary is picked up by a plain restart because `/root/magi2` is mounted.
- `scripts/server/stop.sh` stops the server without telling the switcher: the profile stays recorded and a reboot starts the
  server again. Use `profile.sh stop` to stop it for good.
- The container must exist for the profile to work (`docker rm magi2d` breaks the switch until `start.sh` is run again).

## The API a client uses (header `X-Api-Key`)
| call | answer |
|---|---|
| `GET /api/status` | `active` (absent when nothing is recorded), `busy`, `profiles[]` with `name`, `description`, `running`, `total`, `ready` |
| `POST /api/switch/<profile>` | 202 `{job, poll}`; 409 when another operation runs; 404 for an unknown profile |
| `GET /api/jobs/<id>` | `state` Running / Succeeded / Failed, `error`, `log[]` |
| `POST /api/stop` | stops every profile (GPUs idle) and clears the recorded one |

A switch stops the other profiles first: a MAGI-2 job is cancelled at its next sampler step, H3 and DeepSeek work in progress is
lost. Time until ready: MAGI-2 about 25 s, the H3 workers a few minutes, DeepSeek up to an hour (model load).
A model is usable only while its profile is `active` and `ready`: H3 MiniMax needs `comfyui`, MAGI-2 needs `magi2`.
