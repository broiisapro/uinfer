#!/usr/bin/env bash
# lint job: clang-format, threshold drift and foreign-kernel source checks.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

uv sync --project python --frozen

files="$(git ls-files '*.c' '*.cc' '*.cpp' '*.h' '*.hpp' '*.cxx')"
if [ -n "$files" ]; then
  # shellcheck disable=SC2086  # tracked paths are space-free; word splitting is intended
  uv run --project python clang-format --dry-run --Werror $files
fi

uv run --project python python scripts/gen_thresholds.py --check
./scripts/check_no_foreign_kernels.sh --source-only
