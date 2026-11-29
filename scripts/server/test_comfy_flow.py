#!/usr/bin/env python3
# End-to-end test of magi2d through the ComfyUI-subset surface, the way the Mobvision dispatcher drives it:
# upload a reference image (optional), open /ws, POST /prompt, count progress frames, poll /history, download with /view.
# usage: test_comfy_flow.py [--base http://127.0.0.1:8192] [--image file.png] [--size 256x144] [--steps 6] [--seed 42] [--prompt "..."] [--out file.mp4] [--cleanup-token-file path]
import argparse, base64, json, os, socket, struct, sys, threading, time, urllib.request, uuid
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8192"); ap.add_argument("--image"); ap.add_argument("--size", default="256x144"); ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--prompt", default='A barista slides a cup across the counter and says: "Careful, it\'s hot!" Soft cafe chatter.'); ap.add_argument("--out", default="/tmp/magi2_test.mp4"); ap.add_argument("--cleanup-token-file")
a = ap.parse_args(); host, port = a.base.split("//")[1].split(":"); port = int(port); W, H = [int(v) for v in a.size.split("x")]
def call(method, path, body=None, headers=None):
    rq = urllib.request.Request(a.base + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(rq, timeout=600) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
job = uuid.uuid4().hex; client = "aitlt-h3-test"; images = []
if a.image:
    bd = "----magi2test"; data = open(a.image, "rb").read(); name = os.path.basename(a.image)
    body = b"".join([b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"image\"; filename=\"" + name.encode() + b"\"\r\nContent-Type: image/png\r\n\r\n" + data + b"\r\n",
                     b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\nmvh3/" + job.encode() + b"\r\n", b"--" + bd.encode() + b"\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n", b"--" + bd.encode() + b"--\r\n"])
    st, r = call("POST", "/upload/image", body, {"Content-Type": "multipart/form-data; boundary=" + bd}); print("upload", st, r.decode()); up = json.loads(r); images = [up["subfolder"] + "/" + up["name"]]
frames = []; ws_ready = threading.Event()
def ws_listen():
    s = socket.create_connection((host, port)); key = base64.b64encode(os.urandom(16)).decode()
    s.sendall(("GET /ws?clientId=%s HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % (client, key)).encode())
    buf = b""
    while b"\r\n\r\n" not in buf: buf += s.recv(4096)
    assert b"101" in buf.split(b"\r\n")[0], buf; buf = buf.split(b"\r\n\r\n", 1)[1]; ws_ready.set()
    def need(n):
        nonlocal buf
        while len(buf) < n:
            d = s.recv(65536)
            if not d: raise EOFError
            buf += d
        out, buf = buf[:n], buf[n:]; return out
    try:
        while True:
            h = need(2); n = h[1] & 127
            if n == 126: n = struct.unpack(">H", need(2))[0]
            elif n == 127: n = struct.unpack(">Q", need(8))[0]
            frames.append(json.loads(need(n)))
    except Exception: pass
threading.Thread(target=ws_listen, daemon=True).start(); ws_ready.wait(10)
inputs = {"prompt": a.prompt, "seed": a.seed, "steps": a.steps, "width": W, "height": H, "seconds": 10}
if images: inputs["images"] = images
graph = {"12": {"class_type": "Magi2Sampler", "inputs": inputs}, "16": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "mvh3/" + job, "format": "mp4", "codec": "h264"}}}
st, r = call("GET", "/queue"); print("queue before", st, r.decode()[:80])
t0 = time.time(); st, r = call("POST", "/prompt", json.dumps({"client_id": client, "prompt": graph}).encode(), {"Content-Type": "application/json"}); print("POST /prompt", st, r.decode()); pid = json.loads(r)["prompt_id"]
# a second prompt while the first runs is queued (as in ComfyUI), shows in queue_pending and can be deleted before it starts
st, r2 = call("POST", "/prompt", json.dumps({"client_id": client, "prompt": graph}).encode()); print("second POST while busy ->", st, r2.decode()[:120]); pid2 = json.loads(r2).get("prompt_id")
st, r = call("GET", "/queue"); q = json.loads(r); print("queue running:", len(q["queue_running"]), "pending:", len(q["queue_pending"]), "| echoed prefix:", q["queue_running"][0][2]["16"]["inputs"]["filename_prefix"] if q["queue_running"] else None, "| client id in item:", q["queue_running"][0][3].get("client_id") == client if q["queue_running"] else None)
st, r = call("POST", "/queue", json.dumps({"delete": [pid2]}).encode()); st2, r = call("GET", "/queue"); print("delete queued prompt ->", st, "| pending now:", len(json.loads(r)["queue_pending"]))
# two images but the prompt never mentions <Figure 2>: rejected with node_errors, nothing runs
if images:
    bad = json.loads(json.dumps(graph)); bad["12"]["inputs"]["images"] = images + images; st, r = call("POST", "/prompt", json.dumps({"client_id": client, "prompt": bad}).encode()); e = json.loads(r)
    print("unaddressed second image ->", st, "| node_errors for:", list(e.get("node_errors", {}).keys()), "|", e.get("error", {}).get("message", "")[:110])
while True:
    st, r = call("GET", "/history/" + pid); h = json.loads(r)
    if pid in h: break
    time.sleep(3)
e = h[pid]; print("history status:", e["status"], "outputs:", e["outputs"]); prog = [f for f in frames if f.get("type") == "progress"]
print("ws frames:", len(frames), "progress:", len(prog), "first/last:", prog[0]["data"] if prog else None, prog[-1]["data"] if prog else None, "| wall %.1f s" % (time.time() - t0))
print("timings:", e["magi2"]["timings"], "warnings:", e["magi2"]["warnings"])
if e["status"]["status_str"] == "success":
    v = e["outputs"]["16"]["videos"][0]; st, data = call("GET", "/view?filename=%s&subfolder=%s&type=%s" % (v["filename"], v["subfolder"], v["type"])); open(a.out, "wb").write(data); print("view", st, len(data), "bytes ->", a.out)
if a.cleanup_token_file:
    st, r = call("POST", "/mobvision/cleanup", json.dumps({"job": job}).encode(), {"X-Mobvision-Token": open(a.cleanup_token_file).read().strip()}); print("cleanup", st, r.decode()); st, r = call("GET", "/history/" + pid); print("history after cleanup:", r.decode())
