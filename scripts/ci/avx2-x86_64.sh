#!/usr/bin/env bash
# avx2-x86_64 job: cross-build for x86_64 and run the tests under Rosetta 2.
#
# ctest itself is a native arm64 binary (Homebrew), so it launches the x86_64
# test binaries and macOS runs those under Rosetta 2 automatically. Prefixing
# ctest with `arch -x86_64` fails on an arm64-only ctest ("Bad CPU type in
# executable"). The x86_64-rosetta test preset sets ROSETTA_ADVERTISE_AVX=1 so
# CPUID reports AVX/AVX2 under Rosetta.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

cmake --preset x86_64-rosetta
cmake --build --preset x86_64-rosetta
ctest --preset x86_64-rosetta
