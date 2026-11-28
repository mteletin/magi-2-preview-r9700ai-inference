#!/bin/bash
# Stop the MAGI-2 job server. A running job is cancelled at its next sampler step; finished jobs stay in server/state/history.json.
docker stop -t 60 magi2d && docker rm magi2d
