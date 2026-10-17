#!/usr/bin/env bash
# tsan job: ThreadSanitizer build with the full test suite.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

cmake --preset tsan
cmake --build --preset tsan
ctest --preset tsan
