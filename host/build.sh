#!/usr/bin/env bash
# Builds the host targets and runs the tests. Usage: host/build.sh [extra doctest args]
# Uses the local g++/cmake/ninja when present (Linux or WSL), else Docker (image "babble-host" from host/Dockerfile).
# Each checkout (or git worktree) gets its own build dir: <checkout>/build-host.
#   From Windows:  wsl -d Ubuntu -- bash host/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v g++ >/dev/null && command -v cmake >/dev/null && command -v ninja >/dev/null; then
    cmake -S host -B build-host -G Ninja >/dev/null
    cmake --build build-host
    exec ./build-host/babble_host_tests "$@"
fi
ROOT="$(pwd -W 2>/dev/null || pwd)"   # Windows path under Git Bash, so Docker can mount it.
docker image inspect babble-host >/dev/null 2>&1 || docker build -t babble-host host
MSYS_NO_PATHCONV=1 docker run --rm -v "$ROOT:/src" -w /src babble-host bash -c "
    cmake -S host -B build-host -G Ninja >/dev/null &&
    cmake --build build-host &&
    ./build-host/babble_host_tests $*"
