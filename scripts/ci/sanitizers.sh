#!/usr/bin/env bash
# sanitizers job: ASan + UBSan build with the full test suite.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

cmake --preset asan
cmake --build --preset asan
ctest --preset asan
