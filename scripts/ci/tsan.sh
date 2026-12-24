#!/usr/bin/env bash
# tsan job: ThreadSanitizer build with the full test suite.
#
# Pull requests run it on arm64 Linux, a nightly run on macOS.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRESET=tsan
if [ "$(uname -s)" = Linux ]; then
  PRESET=linux-tsan
fi

cmake --preset "$PRESET"
cmake --build --preset "$PRESET"
ctest --preset "$PRESET"
