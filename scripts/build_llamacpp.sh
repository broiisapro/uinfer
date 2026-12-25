#!/usr/bin/env bash
# Build the pinned, CPU-only llama.cpp baseline and convert the pinned HF
# snapshot to GGUF (FR-1.27). Everything lands in the gitignored
# third_party_bench/ directory; nothing here is linked into uinfer.
#
# Usage: scripts/build_llamacpp.sh [--model DIR] [--metal] [--verify-only]
#
#   --model DIR     HF snapshot to convert (default: ${UINFER_MODEL_DIR:-./models}/Qwen2.5-0.5B)
#   --metal         also build the Metal variant, for uinfer-bench --suite metal
#   --verify-only   do not clone, build or convert; just verify what the lock pins
#
# The tag, commit and build flags are hand-pinned in bench/llamacpp.lock; this
# script verifies them, builds:
#
#   third_party_bench/llama.cpp/build-cpu          (CPU-only, Metal/BLAS off)
#   third_party_bench/llama.cpp/build-cpu-kleidiai (same + -DGGML_CPU_KLEIDIAI=ON, labelled)
#   third_party_bench/llama.cpp/build-metal        (same + -DGGML_METAL=ON, with --metal)
#
# and converts the snapshot to third_party_bench/gguf/Qwen2.5-0.5B-{f32,q8_0}.gguf
# with convert_hf_to_gguf.py inside a throwaway uv venv under third_party_bench/
# (the converter's own requirements, never the project's uv.lock). The GGUF
# sha256s are recorded in bench/llamacpp.lock; on later runs a matching hash
# skips reconversion and an existing binary skips rebuilding.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCK="$REPO_ROOT/bench/llamacpp.lock"
BENCH_DIR="${UINFER_BENCH_DIR:-$REPO_ROOT/third_party_bench}"
SRC="$BENCH_DIR/llama.cpp"
BUILD_CPU="$SRC/build-cpu"
BUILD_KLEIDIAI="$SRC/build-cpu-kleidiai"
BUILD_METAL="$SRC/build-metal"
VENV="$BENCH_DIR/venv-convert"
GGUF_DIR="$BENCH_DIR/gguf"
BUILD_JOBS="${UINFER_BUILD_JOBS:-4}"

MODEL_DIR="${UINFER_MODEL_DIR:-$REPO_ROOT/models}"
VERIFY_ONLY=0
METAL=0

usage() {
  echo "usage: $0 [--model DIR] [--metal] [--verify-only]" >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model)
      shift
      MODEL_DIR="${1:-}"
      [ -n "$MODEL_DIR" ] || usage
      ;;
    --metal) METAL=1 ;;
    --verify-only) VERIFY_ONLY=1 ;;
    *) usage ;;
  esac
  shift
done

MODEL="$MODEL_DIR/Qwen2.5-0.5B"
F32_GGUF="$GGUF_DIR/Qwen2.5-0.5B-f32.gguf"
Q8_0_GGUF="$GGUF_DIR/Qwen2.5-0.5B-q8_0.gguf"

[ -f "$LOCK" ] || {
  echo "ERROR: $LOCK not found" >&2
  exit 1
}

lock_get() {
  awk -v key="$1" '$0 ~ "^" key "=" { sub("^[^=]*=", ""); print; exit }' "$LOCK"
}

lock_set() {
  local key="$1" value="$2" tmp
  tmp="$(mktemp "${LOCK}.XXXXXX")"
  awk -v key="$key" -v value="$value" '
    $0 ~ "^" key "=" { print key "=" value; done = 1; next }
    { print }
    END { if (!done) print key "=" value }
  ' "$LOCK" >"$tmp"
  mv "$tmp" "$LOCK"
}

if command -v shasum >/dev/null 2>&1; then
  sha256_of() { shasum -a 256 "$1" | awk '{print $1}'; }
elif command -v sha256sum >/dev/null 2>&1; then
  sha256_of() { sha256sum "$1" | awk '{print $1}'; }
else
  echo "ERROR: shasum or sha256sum is required" >&2
  exit 1
fi

REPO="$(lock_get repo)"
TAG="$(lock_get tag)"
COMMIT="$(lock_get commit)"
CPU_FLAGS="$(lock_get cpu_build_flags)"
KLEIDIAI_FLAGS="$(lock_get kleidiai_build_flags)"
METAL_FLAGS="$(lock_get metal_build_flags)"
for field in REPO TAG COMMIT CPU_FLAGS METAL_FLAGS; do
  [ -n "${!field}" ] || {
    echo "ERROR: bench/llamacpp.lock is missing $field" >&2
    exit 1
  }
done

verify_commit() {
  local actual
  actual="$(git -C "$SRC" rev-parse HEAD 2>/dev/null || true)"
  if [ "$actual" != "$COMMIT" ]; then
    echo "ERROR: $SRC is at ${actual:-no commit}, pinned to $COMMIT" >&2
    return 1
  fi
  local tag_commit
  tag_commit="$(git -C "$SRC" rev-parse "refs/tags/$TAG^{commit}" 2>/dev/null || true)"
  if [ "$tag_commit" != "$COMMIT" ]; then
    echo "ERROR: tag $TAG resolves to ${tag_commit:-nothing}, pinned to $COMMIT" >&2
    return 1
  fi
  return 0
}

clone_pinned() {
  if [ -d "$SRC/.git" ]; then
    git -C "$SRC" fetch --quiet --force --depth 1 origin "refs/tags/$TAG:refs/tags/$TAG"
    git -C "$SRC" checkout --quiet --detach "$COMMIT"
    return 0
  fi
  if [ -e "$SRC" ]; then
    echo "ERROR: $SRC exists but is not a git clone; move it away and rerun" >&2
    exit 1
  fi
  echo "CLONE $REPO @ $TAG"
  mkdir -p "$BENCH_DIR"
  git clone --quiet --branch "$TAG" --depth 1 "$REPO" "$SRC"
  git -C "$SRC" fetch --quiet --force --depth 1 origin "refs/tags/$TAG:refs/tags/$TAG"
  git -C "$SRC" checkout --quiet --detach "$COMMIT"
}

build_variant() {
  local build_dir="$1" label="$2"
  shift 2
  if [ -x "$build_dir/bin/llama-bench" ] && [ -x "$build_dir/bin/llama-perplexity" ] &&
    [ "$(cat "$build_dir/uinfer_llamacpp_commit" 2>/dev/null || true)" = "$COMMIT" ]; then
    echo "SKIP build ($label): $build_dir/bin/llama-bench exists"
    return 0
  fi
  echo "BUILD $label -> $build_dir"
  cmake -S "$SRC" -B "$build_dir" -G Ninja $CPU_FLAGS "$@"
  cmake --build "$build_dir" --target llama-bench llama-perplexity --parallel "$BUILD_JOBS"
  printf '%s\n' "$COMMIT" >"$build_dir/uinfer_llamacpp_commit"
}

ensure_converter_env() {
  if [ ! -x "$VENV/bin/python" ]; then
    echo "VENV $VENV (throwaway converter environment)"
    uv venv --python 3.12 "$VENV"
  fi
  if ! "$VENV/bin/python" -c "import torch, gguf, transformers" >/dev/null 2>&1; then
    echo "INSTALL converter requirements (llama.cpp's own, not uinfer's uv.lock)"
    uv pip install --python "$VENV/bin/python" \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r "$SRC/requirements/requirements-convert_hf_to_gguf.txt"
  fi
}

convert() {
  local outtype="$1" outfile="$2" lock_key="$3"
  local pinned
  pinned="$(lock_get "$lock_key")"
  if [ -f "$outfile" ] && [ -n "$pinned" ] && [ "$(sha256_of "$outfile")" = "$pinned" ]; then
    echo "VERIFY $outfile (sha256 ok)"
    return 0
  fi
  ensure_converter_env
  echo "CONVERT $MODEL -> $outfile ($outtype)"
  mkdir -p "$GGUF_DIR"
  "$VENV/bin/python" "$SRC/convert_hf_to_gguf.py" "$MODEL" --outtype "$outtype" --outfile "$outfile"
  lock_set "$lock_key" "$(sha256_of "$outfile")"
}

verify_only() {
  local status=0
  if ! verify_commit; then
    status=1
  else
    echo "OK llama.cpp $TAG @ $COMMIT"
  fi
  local binaries=("$BUILD_CPU/bin/llama-bench" "$BUILD_CPU/bin/llama-perplexity")
  if [ "$METAL" = 1 ]; then
    binaries+=("$BUILD_METAL/bin/llama-bench")
  fi
  for binary in "${binaries[@]}"; do
    [ -x "$binary" ] && echo "OK $binary" || {
      echo "MISSING $binary"
      status=1
    }
  done
  for pair in "$F32_GGUF:f32_gguf_sha256" "$Q8_0_GGUF:q8_0_gguf_sha256"; do
    local file="${pair%%:*}" key="${pair##*:}" pinned
    pinned="$(lock_get "$key")"
    if [ -f "$file" ] && [ -n "$pinned" ] && [ "$(sha256_of "$file")" = "$pinned" ]; then
      echo "OK $file"
    else
      echo "MISSING or stale $file"
      status=1
    fi
  done
  return "$status"
}

if [ "$VERIFY_ONLY" = 1 ]; then
  if verify_only; then
    echo "build_llamacpp: baseline verified"
    exit 0
  fi
  echo "build_llamacpp: baseline is not built/converted; run without --verify-only" >&2
  exit 1
fi

[ -f "$MODEL/config.json" ] || {
  echo "ERROR: $MODEL/config.json not found; run scripts/fetch_model.sh first" >&2
  exit 1
}

clone_pinned
if ! verify_commit; then
  echo "ERROR: clone verification failed" >&2
  exit 1
fi
echo "OK llama.cpp $TAG @ $COMMIT"

build_variant "$BUILD_CPU" "cpu-only"
lock_set cpu_status ok

KLEIDIAI_STATUS=unavailable
if grep -q "option(GGML_CPU_KLEIDIAI" "$SRC/ggml/CMakeLists.txt"; then
  if build_variant "$BUILD_KLEIDIAI" "cpu-only+kleidiai" $KLEIDIAI_FLAGS; then
    KLEIDIAI_STATUS=ok
  else
    KLEIDIAI_STATUS=failed
    echo "WARNING: KleidiAI variant did not build; continuing with the plain CPU build" >&2
  fi
fi
lock_set kleidiai_status "$KLEIDIAI_STATUS"
echo "KleidiAI variant: $KLEIDIAI_STATUS"

if [ "$METAL" = 1 ]; then
  # Later flags win over the CPU build's -DGGML_METAL=OFF.
  build_variant "$BUILD_METAL" "metal" $METAL_FLAGS
fi

convert f32 "$F32_GGUF" f32_gguf_sha256
convert q8_0 "$Q8_0_GGUF" q8_0_gguf_sha256

echo "build_llamacpp: done"
echo "  llama-bench:      $BUILD_CPU/bin/llama-bench"
echo "  kleidiai bench:   $BUILD_KLEIDIAI/bin/llama-bench ($KLEIDIAI_STATUS)"
if [ "$METAL" = 1 ]; then
  echo "  metal bench:      $BUILD_METAL/bin/llama-bench"
fi
echo "  f32 gguf:         $F32_GGUF ($(lock_get f32_gguf_sha256))"
echo "  q8_0 gguf:        $Q8_0_GGUF ($(lock_get q8_0_gguf_sha256))"
