#!/usr/bin/env bash
# build-test job: release build, full test suite, foreign-kernel symbol check.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

cmake --preset release
cmake --build --preset release
build/release/bin/uinfer info
ctest --preset release
./scripts/check_no_foreign_kernels.sh build/release
