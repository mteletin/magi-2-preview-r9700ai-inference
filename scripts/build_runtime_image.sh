#!/bin/bash
# Build the minimal run-time image "magi2-run" for magi2d from the local build image (engine/server/runtime-image/Dockerfile).
set -e
cd /root/magi2/engine/server/runtime-image && docker build -t magi2-run . && docker images magi2-run --format 'magi2-run: {{.Size}}'
