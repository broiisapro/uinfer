#!/usr/bin/env bash
# avx2-x86_64 job: native x86_64 Linux build with the AVX2 backend and the full
# test suite. On a Mac, avx2-x86_64.sh runs the same backend under Rosetta 2.
#
# The suite fails instead of skipping when the CPU has no AVX2
# (CpuInfo.Avx2Detected and Avx2.RegistryReportsAvailable).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

cmake --preset linux-x64
cmake --build --preset linux-x64
build/linux-x64/bin/uinfer info
ctest --preset linux-x64
./scripts/check_no_foreign_kernels.sh build/linux-x64
