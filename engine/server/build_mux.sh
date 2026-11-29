#!/bin/bash
# Build the command-line muxer (engine/server/mp4_mux) on the host against the static encoder libraries (scripts/build_codecs.sh first).
set -e
cd "$(dirname "$0")"; C=/root/magi2/third_party/codecs
g++ -O3 -march=native -fopenmp -std=c++17 -I$C/include mux_cli.cpp -o mp4_mux -L$C/lib -lx264 -lavcodec -lavutil -lm -lpthread -ldl && ls -la mp4_mux
