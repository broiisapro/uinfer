#!/usr/bin/env bash
# linux-arm64 job: build and test on arm64 Linux.
#
# On an arm64 Linux machine, such as the hosted runner, the build runs directly.
# Anywhere else, such as a Mac, it runs in an arm64 Ubuntu 24.04 container.
#
# The image is built from scripts/ci/Dockerfile.linux-arm64 and tagged by the
# Dockerfile's sha256, so it is reused across runs. The checkout is mounted
# read-only and copied inside the container, so the job leaves no root-owned
# files in the workspace; the container is removed with --rm. The
# FetchContent cache is mounted so dependency downloads are reused.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = aarch64 ]; then
  cmake --preset linux-arm64
  cmake --build --preset linux-arm64
  build/linux-arm64/bin/uinfer info
  ctest --preset linux-arm64
  exit 0
fi

command -v docker >/dev/null 2>&1 || {
  echo "ERROR: docker is required" >&2
  exit 1
}

if command -v shasum >/dev/null 2>&1; then
  DOCKERFILE_HASH="$(shasum -a 256 scripts/ci/Dockerfile.linux-arm64 | awk '{print $1}')"
else
  DOCKERFILE_HASH="$(sha256sum scripts/ci/Dockerfile.linux-arm64 | awk '{print $1}')"
fi
IMAGE="uinfer-linux-arm64:${DOCKERFILE_HASH:0:16}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker build \
    --platform linux/arm64 \
    --file scripts/ci/Dockerfile.linux-arm64 \
    --tag "$IMAGE" \
    scripts/ci
fi

CACHE_DIR="${UINFER_FETCHCONTENT_DIR:-$HOME/.cache/uinfer-fetchcontent/docker-$(hostname -s)}"
mkdir -p "$CACHE_DIR"

CCACHE_HOST_DIR="${UINFER_CCACHE_DIR:-$HOME/.cache/uinfer-ccache/docker-$(hostname -s)}"
mkdir -p "$CCACHE_HOST_DIR"

# The container shares the runner's CPU budget: one core by default.
CI_CPUS="${UINFER_CI_CPUS:-1}"
BUILD_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-1}"
TEST_LEVEL="${CTEST_PARALLEL_LEVEL:-1}"

docker run --rm --platform linux/arm64 \
  --cpus "$CI_CPUS" \
  --volume "$REPO_ROOT":/src:ro \
  --volume "$CACHE_DIR":/fetchcontent \
  --volume "$CCACHE_HOST_DIR":/ccache \
  --env UINFER_FETCHCONTENT_DIR=/fetchcontent \
  --env CCACHE_DIR=/ccache \
  --env CMAKE_BUILD_PARALLEL_LEVEL="$BUILD_LEVEL" \
  --env CTEST_PARALLEL_LEVEL="$TEST_LEVEL" \
  "$IMAGE" bash -lc '
    set -euo pipefail
    mkdir -p /work/src
    for entry in CMakeLists.txt CMakePresets.json cmake include src tests tools bench; do
      cp -a "/src/$entry" /work/src/
    done
    cd /work/src
    cmake --preset linux-arm64
    cmake --build --preset linux-arm64
    build/linux-arm64/bin/uinfer info
    ctest --preset linux-arm64
    ccache -s
  '
