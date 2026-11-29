#!/usr/bin/env python3
# Live test of the refiner through magi2d (small sizes; about two minutes):
#   1. validation of the refine options
#   2. one job that samples at 256x144 and refines to the default size (544x304): stages, step counter, output file
#   3. "refine a finished job": a new job from the saved latents of job 2; a refinement cannot itself be refined
#   4. cancel during the refine stage
# usage: test_refine.py [http://127.0.0.1:8192]
import json, sys, time, urllib.request, urllib.error
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8192"
def call(method, path, body=None):
    rq = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=60) as r: return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try: return e.code, json.loads(raw)
        except Exception: return e.code, {"raw": raw.decode(errors="replace")}
def wait(job, until=("done", "failed", "cancelled"), stage=None, timeout=900):
    t0 = time.time(); seen = []
    while time.time() - t0 < timeout:
        s, j = call("GET", "/api/v1/jobs/" + job)
        if j["stage"] not in seen: seen.append(j["stage"])
        if j["state"] in until or (stage and j["stage"] == stage): return j, seen
        time.sleep(0.5)
    raise SystemExit("timeout waiting for " + job)
ok = True
def check(name, cond, detail=""):
    global ok; ok = ok and bool(cond); print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail else ""), flush=True)
P = {"user_id": "refine-test", "prompt": "A lighthouse on a cliff at dusk, waves below. A gull calls.", "width": 256, "height": 144, "steps": 6, "seed": 3}

# 1. validation
s, r = call("POST", "/api/v1/jobs", dict(P, refine=True, refine_width=4096, refine_height=2304)); check("refine size over the limit is rejected", s == 400 and "too large" in json.dumps(r), r)
s, r = call("POST", "/api/v1/jobs", dict(P, refine=True, refine_steps=0)); check("refine_steps 0 is rejected", s == 400, r)
s, r = call("POST", "/api/v1/jobs", dict(P, refine=True, refine_width=250)); check("refine_width not a multiple of 16 is rejected", s == 400, r)
s, r = call("POST", "/api/v1/jobs/00000000-0000-4000-8000-000000000000/refine", {}); check("refining an unknown job answers 404", s == 404, r)

# 2. sample + refine in one job
s, r = call("POST", "/api/v1/jobs", dict(P, refine=True, meta={"case": "combined"})); check("combined job accepted", s == 202, r); a = r["job_id"]
j, seen = wait(a); t = j["timings"]
check("combined job done", j["state"] == "done", j.get("error")); check("stages text, sample, refine, decode", [x for x in seen if x in ("sample", "refine", "decode")] == ["sample", "refine", "decode"], seen)
check("step counter reached steps + refine_steps", j["step"] == 11 and j["steps"] == 11, (j["step"], j["steps"])); check("refined size defaulted to 544x304", (j["params"]["refine_width"], j["params"]["refine_height"]) == (544, 304), j["params"])
print("   timings:", t)
with urllib.request.urlopen(BASE + "/api/v1/jobs/" + a + "/video", timeout=120) as r: data = r.read()
open("/tmp/magi2_refine_test.mp4", "wb").write(data); check("refined video downloads", len(data) > 20000 and data[4:8] == b"ftyp", len(data))

# 3. refine a finished job from its latents
s, r = call("POST", "/api/v1/jobs/" + a + "/refine", {"refine_steps": 2, "refine_cfg": 1.0, "meta": {"case": "from latents"}}); check("refine call accepted", s == 202 and r.get("source_job") == a, r); b = r["job_id"]
j, seen = wait(b); check("refinement done without sampling", j["state"] == "done" and "sample" not in seen and "refine" in seen, (j["state"], seen, j.get("error")))
check("it reports its source and 2 steps", j["params"]["source_job"] == a and j["steps"] == 2 and j["step"] == 2 and j["meta"] == {"case": "from latents"}, (j["params"]["source_job"], j["step"], j["steps"]))
print("   timings:", j["timings"])
s, r = call("POST", "/api/v1/jobs/" + b + "/refine", {}); check("a refinement cannot be refined again", s == 409, r)

# 4. cancel while refining
s, r = call("POST", "/api/v1/jobs/" + a + "/refine", {}); c = r["job_id"]; wait(c, stage="refine"); time.sleep(4.0)
s, r = call("DELETE", "/api/v1/jobs/" + c); check("cancel accepted during refine", s == 200, r); j, _ = wait(c); check("job ends cancelled", j["state"] == "cancelled", j["state"])
s, r = call("POST", "/api/v1/jobs", dict(P, steps=2)); d = r["job_id"]; j, _ = wait(d); check("a plain job runs afterwards", j["state"] == "done", j.get("error"))
print("ALL PASS" if ok else "SOME CHECKS FAILED"); sys.exit(0 if ok else 1)
