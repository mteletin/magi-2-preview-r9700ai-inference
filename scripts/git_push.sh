#!/bin/bash
# Push this repository to the LAN GitLab. Its certificate is self-signed and expired (2021), so instead of the usual chain check
# the connection is pinned to the server's public key (sha256 below, read on 2026-11-29); nothing else is accepted.
# Credentials come from the environment (GL_USER, GL_PW) and are never written to disk.
# usage: GL_USER=... GL_PW=... scripts/git_push.sh [git push arguments, default: origin main]
set -e
[ -n "$GL_USER" ] && [ -n "$GL_PW" ] || { echo "set GL_USER and GL_PW" >&2; exit 2; }
cd "$(dirname "$0")/.."
exec git -c "http.https://gitlab.example.lan/.sslVerify=false" -c "http.https://gitlab.example.lan/.pinnedPubkey=sha256//vPiS1spd0Ojp0FAkM0fzTfdHaWNegxp6TxdOUH/EAQg=" \
  -c credential.helper= -c 'credential.helper=!f() { echo "username=$GL_USER"; echo "password=$GL_PW"; }; f' push "${@:-origin}" $([ $# -eq 0 ] && echo main)
