#!/bin/bash
# Build the minimal run-time image "magi2-run" for magi2d (engine/server/runtime-image/Dockerfile): the shared libraries the
# server maps, copied out of the build image (magi2-build when present, else magi2-dev72; BUILD_IMAGE overrides).
set -e
IMG=${BUILD_IMAGE:-$(docker image inspect magi2-build >/dev/null 2>&1 && echo magi2-build || echo magi2-dev72)}
cd /root/magi2/engine/server/runtime-image && docker build -q --build-arg BASE=$IMG -t ${RUN_IMAGE:-magi2-run} . >/dev/null && docker images ${RUN_IMAGE:-magi2-run} --format "{{.Repository}}: {{.Size}} (libraries from $IMG)"
