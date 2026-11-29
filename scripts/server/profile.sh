#!/bin/bash
# Talk to the box's GPU profile switcher (service gpu-profiles, :5080): which profile has the four cards, and switching.
# Profiles: magi2 (this server, container magi2d), comfyui (the four H3 MiniMax workers), deepseek (Strata).
# The API key is read from /etc/gpu-profiles/env (root only) and is never printed.
# usage: profile.sh                  status: recorded profile and what runs
#        profile.sh switch <name>    stop the other profiles, start this one, wait until it is ready (prints the job log)
#        profile.sh stop             stop every profile (cards idle) and forget the recorded one
# A switch away from a profile ends its work in progress (a MAGI-2 job is cancelled); see docs/gpu-profile.md.
set -e
. /etc/gpu-profiles/env
A=${GPUPROFILES_URL:-http://127.0.0.1:5080}; H="X-Api-Key: $GPUPROFILES_ApiKey"
status() { curl -sf -H "$H" $A/api/status | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("recorded profile:", d.get("active") or "none", "| operation running:", "yes" if d["busy"] else "no")
for p in d["profiles"]:
    print("  %-9s %d of %d containers running, %s" % (p["name"], p["running"], p["total"], "ready" if p["ready"] else "not ready"))'; }
follow() { python3 -c '
import json, sys, time, urllib.request
api, key, job = sys.argv[1:4]; seen = 0
while True:
    d = json.load(urllib.request.urlopen(urllib.request.Request(api + "/api/jobs/" + job, headers={"X-Api-Key": key})))
    for line in d["log"][seen:]: print("  " + line)
    seen = len(d["log"])
    if d["state"] != "Running": break
    time.sleep(2)
print("result:", d["state"], d.get("error") or "")
sys.exit(0 if d["state"] == "Succeeded" else 1)' "$A" "$GPUPROFILES_ApiKey" "$1"; }
post() { R=$(curl -s -X POST -H "$H" "$A$1"); J=$(echo "$R" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("job",""))'); [ -n "$J" ] || { echo "refused: $R" >&2; exit 1; }; follow "$J"; }
case "$1" in
  "" | status) status ;;
  switch) [ -n "$2" ] || { echo "usage: profile.sh switch <name>" >&2; exit 2; }; post "/api/switch/$2"; status ;;
  stop) post /api/stop; status ;;
  *) sed -n 2,8p "$0"; exit 2 ;;
esac
