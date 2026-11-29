#!/usr/bin/env python3
# Test of magi2d's reference-image path: which uploads are accepted, and one small job conditioned on an image.
# usage: test_reference.py [--base http://127.0.0.1:8192] [--files /root/magi2/runs/refenc/imgfiles] [--image /root/magi2/runs/ref_barista_frame70.png]
#                          [--steps 10] [--width 256] [--height 144] [--seed 7] [--tag native]
# Prints the upload answers, the job's timings and where its latents are; with --tag the latents are copied to
# /root/magi2/runs/refenc/job_<tag>.safetensors so that two server configurations can be compared (scripts/server/cmp_latents.py).
import argparse, json, os, shutil, time, urllib.request, uuid
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8192"); ap.add_argument("--files", default="/root/magi2/runs/refenc/imgfiles"); ap.add_argument("--image", default="/root/magi2/runs/ref_barista_frame70.png")
ap.add_argument("--steps", type=int, default=10); ap.add_argument("--width", type=int, default=256); ap.add_argument("--height", type=int, default=144); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--tag", default=""); ap.add_argument("--skip-uploads", action="store_true")
a = ap.parse_args()
def call(method, path, body=None, headers=None):
    rq = urllib.request.Request(a.base + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(rq, timeout=900) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
sub = "reftest/" + uuid.uuid4().hex[:8]
def upload(path, name=None):
    bd = "----magi2test"; data = open(path, "rb").read(); name = name or os.path.basename(path)
    body = b"".join([b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"image\"; filename=\"" + name.encode() + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n" + data + b"\r\n",
                     b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\n" + sub.encode() + b"\r\n", b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n", b"--" + bd.encode() + b"--\r\n"])
    st, r = call("POST", "/upload/image", body, {"Content-Type": "multipart/form-data; boundary=" + bd}); return st, json.loads(r or b"{}")
ok = True
if not a.skip_uploads:
    cases = [("files/orient_exif_6.jpg", 200), ("files/p_640x427_k0_s2_q75_prog.jpg", 200), ("files/w_big_adam7_16.png", 200), ("files/p_250x131_k0_cmyk.jpg", 200), ("bad/other.webp", 400), ("bad/other.gif", 400), ("bad/truncated_60.jpg", 400), ("bad/corrupt_idat.png", 400), ("bad/text.txt", 400), ("bad/arithmetic.jpg", 400)]
    for rel, want in cases:
        st, r = upload(a.files + "/" + rel); good = st == want; ok = ok and good; print("upload %-36s -> %d %s%s" % (rel, st, json.dumps(r), "" if good else "   UNEXPECTED (wanted %d)" % want))
st, up = upload(a.image); print("upload %s -> %d %s" % (os.path.basename(a.image), st, json.dumps(up))); assert st == 200, up
image = up["subfolder"] + "/" + up["name"]
# an image the worker holds but cannot use for this clip: far too elongated for a letterbox of at least 32 pixels
job = {"user_id": "reftest", "prompt": "The barista from <Figure 1> pours milk into a cup and smiles. Sound: the hiss of a steam wand, a quiet cafe.", "images": [image], "steps": a.steps, "width": a.width, "height": a.height, "seed": a.seed, "seconds": 2, "meta": {"test": "reference"}}
st, r = call("POST", "/api/v1/jobs", json.dumps(job).encode()); r = json.loads(r); print("submit ->", st, r); assert st == 202, r; jid = r["job_id"]; t0 = time.time(); last = ""
while time.time() - t0 < 1200:
    st, r = call("GET", "/api/v1/jobs/" + jid); r = json.loads(r)
    if r.get("stage") != last: last = r.get("stage"); print("  %6.1f s  state %s  stage %s" % (time.time() - t0, r["state"], last))
    if r["state"] in ("done", "failed", "cancelled"): break
    time.sleep(0.5)
print(json.dumps({k: r.get(k) for k in ("state", "error", "timings", "output")})); ok = ok and r["state"] == "done"
if a.tag and r["state"] == "done":   # the latents sit beside the output, under latents/ with the same name
    o = r["output"]; src = "/root/magi2/server/latents/" + (o["subfolder"] + "/" if o["subfolder"] else "") + o["filename"][:-4] + ".safetensors"
    if os.path.isfile(src): dst = "/root/magi2/runs/refenc/job_%s.safetensors" % a.tag; shutil.copy(src, dst); print("latents copied to", dst)
    else: print("latents file not found:", src); ok = False
    refs = "/root/magi2/runs/refenc/dump/" + jid + ".refs.safetensors"   # present when the server runs with MAGI2D_DUMP_REFS
    if os.path.isfile(refs): shutil.copy(refs, "/root/magi2/runs/refenc/refs_%s.safetensors" % a.tag); print("reference rows copied to /root/magi2/runs/refenc/refs_%s.safetensors" % a.tag)
print("OK" if ok else "FAILED"); raise SystemExit(0 if ok else 1)
