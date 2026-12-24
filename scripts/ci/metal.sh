#!/usr/bin/env bash
# metal job: Release build with the Metal backend and its device tests, macOS only.
#
# The device tests skip themselves on a Mac without a usable graphics device.
# That would be a green run that checked nothing, so it fails here.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PRESET=release-metal
LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT

cmake --preset "$PRESET"
cmake --build --preset "$PRESET"

# The names start with Metal, with or without a prefix. The contract test for
# builds without Metal has the word in the middle and must not count.
ctest --preset "$PRESET" --no-tests=error -R '(^|/)Metal' | tee "$LOG"

total=$(grep -cE '^ *[0-9]+/[0-9]+ Test +#' "$LOG" || true)
skipped=$(grep -cE '^ *[0-9]+/[0-9]+ Test +#.*\*\*\*Skipped' "$LOG" || true)
ran=$((total - skipped))

if [ "$ran" -eq 0 ]; then
  echo "Metal tests: none ran, all $skipped were skipped. This Mac has no usable Metal device, so nothing was checked." >&2
  exit 1
fi
echo "Metal tests: $ran ran on the graphics device and passed, $skipped were skipped."
