#!/usr/bin/env bash
# Profile one uinfer workload and summarize its self time.
#
# Usage: scripts/profile.sh <quant> <threads> [--model DIR] [--target bench|micro]
#
#   quant     weight format passed to the workload (f32 or int8)
#   threads   thread count passed to the workload
#   --model   model directory for the bench target (default:
#             $UINFER_MODEL_DIR/Qwen2.5-0.5B)
#   --target  bench (default): build/release/bin/uinfer bench --model <dir>
#                              --tg 256 --quant <quant> --threads <threads>
#             micro:            build/release/bin/uinfer_micro_bench
#                              --benchmark_filter=gemv_<quant>
#
# Recording uses Instruments ("Time Profiler" template) through
# `xcrun xctrace record` and exports the time-profile table for
# python/uinfer_validate/trace_top.py. When xctrace is unavailable or lacks
# the Developer Tools permission, the script falls back to `sample` and parses
# that output with the same tool. Outputs land in profiles/ (gitignored):
#   <quant>-t<threads>.trace       Instruments trace (xctrace path only)
#   <quant>-t<threads>.xml         exported time-profile table
#   <quant>-t<threads>.sample.txt  sample fallback capture
#   <quant>-t<threads>.top.txt     top self-time symbols with percentages
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${UINFER_BUILD_DIR:-$REPO_ROOT/build/release}"
BIN_DIR="$BUILD_DIR/bin"
PROFILE_DIR="$REPO_ROOT/profiles"

usage() {
  echo "usage: $0 <quant> <threads> [--model DIR] [--target bench|micro]" >&2
  exit 2
}

if [ "$#" -lt 2 ]; then
  usage
fi
quant="$1"
threads="$2"
shift 2
target="bench"
model="${UINFER_MODEL_DIR:+$UINFER_MODEL_DIR/Qwen2.5-0.5B}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --model)
      [ "$#" -ge 2 ] || usage
      model="$2"
      shift 2
      ;;
    --target)
      [ "$#" -ge 2 ] || usage
      target="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage
      ;;
  esac
done
case "$target" in
  bench | micro) ;;
  *)
    echo "unknown target: $target (expected bench or micro)" >&2
    usage
    ;;
esac

if [ "$target" = "bench" ]; then
  if [ -z "$model" ]; then
    echo "error: no model directory: pass --model DIR or set UINFER_MODEL_DIR" >&2
    exit 1
  fi
  if [ ! -d "$model" ]; then
    echo "error: model directory not found: $model" >&2
    echo "pass --model DIR or set UINFER_MODEL_DIR to the directory containing Qwen2.5-0.5B" >&2
    exit 1
  fi
  if [ ! -f "$model/config.json" ] || [ ! -f "$model/model.safetensors" ]; then
    echo "error: '$model' is not a model directory (config.json and model.safetensors are required)" >&2
    exit 1
  fi
  workload=("$BIN_DIR/uinfer" bench --model "$model" --tg 256 --quant "$quant" --threads "$threads")
  label="uinfer bench --model $model --tg 256 --quant $quant --threads $threads"
else
  workload=("$BIN_DIR/uinfer_micro_bench" "--benchmark_filter=gemv_$quant")
  label="uinfer_micro_bench --benchmark_filter=gemv_$quant"
fi

if [ ! -x "${workload[0]}" ]; then
  echo "error: ${workload[0]} is missing or not executable" >&2
  echo "build it first, e.g.: cmake --build --preset release" >&2
  exit 1
fi

run_python() {
  if command -v uv >/dev/null 2>&1; then
    uv run --project "$REPO_ROOT/python" python "$REPO_ROOT/python/uinfer_validate/trace_top.py" "$@"
  else
    python3 "$REPO_ROOT/python/uinfer_validate/trace_top.py" "$@"
  fi
}

mkdir -p "$PROFILE_DIR"
stem="$PROFILE_DIR/${quant}-t${threads}"
echo "profiling ($label)"

record_with_xctrace() {
  command -v xcrun >/dev/null 2>&1 || {
    echo "xcrun not found" >&2
    return 1
  }
  xcrun xctrace list templates >/dev/null 2>&1 || {
    echo "xctrace is not usable" >&2
    return 1
  }
  rm -rf "$stem.trace"
  # Reaching --time-limit makes xctrace exit non-zero on some versions even
  # though the trace was saved correctly, so the saved trace decides.
  xcrun xctrace record --template 'Time Profiler' --time-limit 60s \
    --output "$stem.trace" --launch -- "${workload[@]}" || true
  if [ ! -e "$stem.trace" ]; then
    echo "xctrace record produced no trace" >&2
    return 1
  fi
  sleep 1
  if ! xcrun xctrace export --input "$stem.trace" \
    --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]' \
    > "$stem.xml" 2>/dev/null; then
    echo "xctrace export failed" >&2
    return 1
  fi
  if ! run_python --format xctrace --input "$stem.xml" --output "$stem.top.txt"; then
    echo "trace_top.py failed on $stem.xml" >&2
    return 1
  fi
  echo "wrote $stem.top.txt (xctrace)"
}

record_with_sample() {
  "${workload[@]}" >/dev/null 2>&1 &
  local pid=$!
  sleep 1
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "error: workload exited before sampling; use a longer-running target" >&2
    wait "$pid" 2>/dev/null || true
    return 1
  fi
  sample "$pid" 10 -file "$stem.sample.txt" >/dev/null 2>&1 || {
    echo "error: sample failed for pid $pid" >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    return 1
  }
  wait "$pid" 2>/dev/null || true
  run_python --format sample --input "$stem.sample.txt" --output "$stem.top.txt"
  echo "wrote $stem.top.txt (sample)"
}

if record_with_xctrace; then
  exit 0
fi
echo "note: xctrace unavailable or not permitted; falling back to sample" >&2
record_with_sample
