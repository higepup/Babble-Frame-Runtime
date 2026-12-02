#!/usr/bin/env bash
# Runs the simulator in Docker: fake eye and face values and camera frames, the remap stage, the OSC router and the
# web UI. Open http://localhost:8099/ . OSC goes to host.docker.internal (your PC) unless the routes say otherwise.
# Usage: host/run_sim.sh [sim args]   (host/build.sh first)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd -W 2>/dev/null || pwd)"
MSYS_NO_PATHCONV=1 docker run --rm -it -p 8099:8099 -p 9001:9001/udp -v "$ROOT:/src" -w /src babble-host \
    ./build-host/babble_sim --bind 0.0.0.0 --static-dir runtime/web "$@"   # 0.0.0.0: Docker publishes the port
