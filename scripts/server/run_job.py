#!/usr/bin/env python3
# Submit one job to magi2d's native API, follow it, and report the time and the server's CPU seconds per stage.
# usage: run_job.py --prompt "..." [--image file] [--width 896 --height 512 --seconds 10 --steps 100 --seed 1] [--refine] [--name out]
#        [--pid <host pid of magi2d>]   -> copies the MP4 to /root/magi2/runs/<name>.mp4 and the latents next to it
# The clip (and its reference image) is also put in the operator's Samba share, /var/repository/magi2, with a line in its
# README.txt (--share <dir> for another folder, --share "" to skip).
import argparse, json, os, shutil, time, urllib.request, uuid
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8192"); ap.add_argument("--prompt", required=True); ap.add_argument("--image"); ap.add_argument("--width", type=int, default=896); ap.add_argument("--height", type=int, default=512)
ap.add_argument("--seconds", type=float, default=10); ap.add_argument("--steps", type=int, default=100); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--refine", action="store_true"); ap.add_argument("--name", default="job"); ap.add_argument("--pid", type=int, default=0); ap.add_argument("--share", default="/var/repository/magi2")
a = ap.parse_args()
def call(method, path, body=None, headers=None):
    rq = urllib.request.Request(a.base + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(rq, timeout=900) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
def cpu():   # CPU seconds (user + system) the server process has used so far
    if not a.pid: return 0.0
    f = open("/proc/%d/stat" % a.pid).read().rsplit(")", 1)[1].split(); return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
job = {"user_id": "operator", "prompt": a.prompt, "steps": a.steps, "width": a.width, "height": a.height, "seed": a.seed, "seconds": a.seconds, "refine": a.refine, "meta": {"name": a.name}}
if a.image:
    bd = "----magi2job"; data = open(a.image, "rb").read(); name = os.path.basename(a.image)
    body = b"".join([b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"image\"; filename=\"" + name.encode() + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n" + data + b"\r\n",
                     b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\nrunjob/" + uuid.uuid4().hex[:8].encode() + b"\r\n", b"--" + bd.encode() + b"--\r\n"])
    st, r = call("POST", "/upload/image", body, {"Content-Type": "multipart/form-data; boundary=" + bd}); up = json.loads(r); print("upload ->", st, up, flush=True); assert st == 200; job["images"] = [up["subfolder"] + "/" + up["name"]]
st, r = call("POST", "/api/v1/jobs", json.dumps(job).encode()); r = json.loads(r); print("submit ->", st, r, flush=True); assert st == 202, r; jid = r["job_id"]; t0 = time.time(); last = None; tl = t0; cl = cpu()
while True:
    st, r = call("GET", "/api/v1/jobs/" + jid); r = json.loads(r)
    if r.get("stage") != last:
        now = time.time(); c = cpu()
        if last is not None: print("  stage %-10s %7.1f s wall, %7.1f CPU-seconds (%.1f cores busy on average)" % (last, now - tl, c - cl, (c - cl) / max(now - tl, 1e-9)), flush=True)
        last = r.get("stage"); tl = now; cl = c
    if r["state"] in ("done", "failed", "cancelled"): break
    time.sleep(0.5)
print("state", r["state"], "error", r.get("error"), "total %.1f s" % (time.time() - t0)); print("timings", json.dumps(r.get("timings"))); print("warnings", r.get("warnings"))
if r["state"] == "done":
    o = r["output"]; sub = (o["subfolder"] + "/" if o["subfolder"] else ""); src = "/root/magi2/server/output/" + sub + o["filename"]; dst = "/root/magi2/runs/%s.mp4" % a.name; shutil.copy(src, dst); print("clip:", dst, os.path.getsize(dst), "bytes")
    lat = "/root/magi2/server/latents/" + sub + o["filename"][:-4] + ".safetensors"
    if os.path.isfile(lat): shutil.copy(lat, "/root/magi2/runs/%s.safetensors" % a.name); print("latents: /root/magi2/runs/%s.safetensors" % a.name)
    if a.share and os.path.isdir(a.share):   # the operator looks at experiment clips through the Samba share
        shutil.copy(dst, os.path.join(a.share, a.name + ".mp4")); ref = ""
        if a.image: ref = a.name + "_reference" + os.path.splitext(a.image)[1]; shutil.copy(a.image, os.path.join(a.share, ref))
        t = r.get("timings") or {}; idx = os.path.join(a.share, "README.txt"); head = "Experiments (added by scripts/server/run_job.py as they finish)"
        if not os.path.isfile(idx) or head not in open(idx).read(): open(idx, "a").write("\n" + head + "\n")
        open(idx, "a").write("%s.mp4  %s  %dx%d%s, %g s, %d steps, seed %d, %s, made in %.0f s\n    prompt: %s\n" % (a.name, time.strftime("%Y-%m-%d %H:%M"), a.width, a.height, " refined to 1080p" if a.refine else "", a.seconds, a.steps, a.seed, ("reference image " + ref) if ref else "no reference image", time.time() - t0, a.prompt))
        print("share:", os.path.join(a.share, a.name + ".mp4"))
