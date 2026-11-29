#!/bin/bash
# Stop the MAGI-2 job server (the container stays, stopped; scripts/server/start.sh re-creates it with the current options). A running job is cancelled at its next sampler step; finished jobs stay in server/state/history.json.
docker stop -t 60 magi2d   # the container is kept, stopped: `docker start magi2d` (or the GPU profile switcher) brings it back as it was
