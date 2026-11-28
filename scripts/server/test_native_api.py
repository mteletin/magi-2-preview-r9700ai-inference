#!/usr/bin/env python3
# Test of magi2d's native API: queueing with per-user fairness, job listing with metadata, cancel of a queued and of a running job.
# usage: test_native_api.py [--base http://127.0.0.1:8192]
import argparse, json, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8192"); a = ap.parse_args()
def call(method, path, obj=None):
    rq = urllib.request.Request(a.base + path, data=None if obj is None else json.dumps(obj).encode(), method=method)
    try:
        with urllib.request.urlopen(rq, timeout=600) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
def submit(user, tag, steps=2):
    st, r = call("POST", "/api/v1/jobs", {"user_id": user, "prompt": "A quiet snowy forest at dawn, soft wind. " + tag, "steps": steps, "width": 256, "height": 144, "seed": 1, "meta": {"tag": tag, "ticket": 123}})
    assert st == 202, (st, r); return r["job_id"], r["position"]
st, r = call("POST", "/api/v1/jobs", {"prompt": "no user"}); print("missing user_id ->", st, r)
st, r = call("POST", "/api/v1/jobs", {"user_id": "u", "prompt": "x", "width": 1920, "height": 1088}); print("too large ->", st, r)
ids = {}; order = [("alice", "A1"), ("alice", "A2"), ("alice", "A3"), ("bob", "B1"), ("carol", "C1"), ("bob", "B2")]
for user, tag in order: ids[tag], pos = submit(user, tag, steps=6 if tag == "A1" else 2); print("submitted", tag, "position", pos)
st, r = call("GET", "/api/v1/jobs?state=queued"); print("scheduled order of the queue:", [j["meta"]["tag"] for j in r["jobs"]], "(expected B1 C1 A2 B2 A3)")
st, r = call("DELETE", "/api/v1/jobs/" + ids["A3"]); print("cancel queued A3 ->", st, r)
st, r = call("GET", "/api/v1/jobs/" + ids["B1"]); print("B1:", {k: r[k] for k in ("state", "position", "user_id", "meta")})
done = []; t0 = time.time(); cancelled_c1 = False
while len(done) < 5 and time.time() - t0 < 600:
    st, r = call("GET", "/api/v1/status"); run = r["running"]
    if run and run["meta"]["tag"] == "C1" and run["stage"] == "sample" and not cancelled_c1: st2, r2 = call("DELETE", "/api/v1/jobs/" + ids["C1"]); print("cancel running C1 ->", st2, r2); cancelled_c1 = True
    st, r = call("GET", "/api/v1/jobs?limit=20"); fin = sorted([j for j in r["jobs"] if j["state"] in ("done", "failed", "cancelled") and j["meta"].get("tag") in ids and j["finished_at"]], key=lambda j: j["finished_at"])
    done = [(j["meta"]["tag"], j["state"]) for j in fin if j["id"] in ids.values() and j["meta"]["tag"] != "A3"]
    time.sleep(1)
print("finish order:", done, "(expected A1, B1, C1 cancelled, A2, B2)")
st, r = call("GET", "/api/v1/jobs/" + ids["A1"]); print("A1 result:", r["state"], r["output"], r["timings"])
