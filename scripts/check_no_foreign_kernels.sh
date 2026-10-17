#!/usr/bin/env bash
# Enforce the no-hidden-reference rule for the hand-written SIMD kernels.
#
# Usage:
#   scripts/check_no_foreign_kernels.sh BUILD_DIR
#       Runs nm on the uinfer_kernels_neon / uinfer_kernels_avx2 archives found
#       under BUILD_DIR and fails on cblas_/vDSP_/vv*/ggml_ symbols. Fails when
#       neither archive exists (an arm64 or x86_64 build must produce one).
#   scripts/check_no_foreign_kernels.sh --source-only
#       Greps src/kernels/neon and src/kernels/avx2 for the same names and for
#       Accelerate / ggml / llama.h references.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SYMBOL_PATTERN='(^|[[:space:]])_?(cblas_|vDSP_|ggml_|vv[A-Za-z][A-Za-z0-9_]*)'
SOURCE_PATTERN='cblas_|vDSP_|ggml_|llama\.h|Accelerate|(^|[^A-Za-z0-9_])vv[A-Za-z][A-Za-z0-9_]*'

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

check_archive() {
  local archive="$1"
  local hits
  hits="$(nm "$archive" 2>/dev/null | grep -E "$SYMBOL_PATTERN" || true)"
  if [ -n "$hits" ]; then
    echo "$hits" >&2
    fail "foreign symbols in $archive"
  fi
  echo "OK   $archive"
}

case "${1:-}" in
  --source-only)
    hits="$(grep -rnE "$SOURCE_PATTERN" src/kernels/neon src/kernels/avx2 || true)"
    if [ -n "$hits" ]; then
      echo "$hits" >&2
      fail "foreign kernel references in src/kernels/neon or src/kernels/avx2"
    fi
    echo "OK   kernel sources reference no foreign kernels"
    ;;
  "")
    fail "usage: $0 BUILD_DIR | --source-only"
    ;;
  *)
    BUILD_DIR="$1"
    [ -d "$BUILD_DIR" ] || fail "build directory not found: $BUILD_DIR"
    found=0
    while IFS= read -r archive; do
      found=1
      check_archive "$archive"
    done < <(find "$BUILD_DIR" -type f \
      \( -name 'libuinfer_kernels_neon.a' -o -name 'libuinfer_kernels_avx2.a' \) | sort)
    [ "$found" -eq 1 ] || fail "no neon/avx2 kernel archive found under $BUILD_DIR"
    echo "OK"
    ;;
esac
