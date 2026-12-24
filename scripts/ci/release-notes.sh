#!/usr/bin/env bash
# Writes the notes of a release from the committed benchmark report, which
# names the machine its numbers were measured on.
#
# Usage: release-notes.sh TAG REPORT OUT_FILE
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "usage: $0 TAG REPORT OUT_FILE" >&2
  exit 2
fi
tag="$1"
report="$2"
out="$3"

if [ ! -s "$report" ]; then
  echo "::error::$report is missing or empty: commit the benchmark report before tagging" >&2
  exit 1
fi
if ! grep -q '^Machine: ' "$report"; then
  echo "::error::$report does not name the machine its numbers came from" >&2
  exit 1
fi

{
  echo "Prebuilt \`uinfer\` $tag for macOS (arm64) and Linux (x86_64)."
  echo "\`SHA256SUMS\` holds the checksums of the two archives."
  echo
  cat "$report"
} >"$out"
