#!/usr/bin/env bash
# sanitizers job: ASan + UBSan build with the full test suite.
#
# Pull requests run it on arm64 Linux, a nightly run on macOS. On Linux it also looks for leaks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRESET=asan
if [ "$(uname -s)" = Linux ]; then
  PRESET=linux-asan
fi

cmake --preset "$PRESET"
cmake --build --preset "$PRESET"
ctest --preset "$PRESET"
