#!/usr/bin/env bash
# Runs one fuzz target for a while and fails when it finds a bug.
#
#   tests/fuzz/run.sh <target> [seconds]
#
# Targets: safetensors, config, tokenizer, uinfer, npy, server. The programs must
# be built: cmake --preset linux-fuzz && cmake --build --preset linux-fuzz
#
# UINFER_FUZZ_BUILD  build folder (default: build/linux-fuzz)
# UINFER_FUZZ_OUT    where the grown corpus and the inputs that break something
#                    go (default: <build folder>/fuzz)
# UINFER_FUZZ_JOBS   processes at the same time (default: one per core)
set -euo pipefail

TARGET="${1:?usage: tests/fuzz/run.sh <target> [seconds]}"
SECONDS_TO_RUN="${2:-600}"

FUZZ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="${UINFER_FUZZ_BUILD:-$FUZZ_DIR/../../build/linux-fuzz}"
OUT="${UINFER_FUZZ_OUT:-$BUILD/fuzz}"
PROGRAM="$BUILD/bin/uinfer_fuzz_$TARGET"
if [ ! -x "$PROGRAM" ]; then
  echo "error: $PROGRAM does not exist; build the preset linux-fuzz first" >&2
  exit 1
fi
FINDINGS="$OUT/findings/$TARGET"
mkdir -p "$OUT/corpus/$TARGET" "$FINDINGS"
rm -f "$FINDINGS"/* "$OUT/$TARGET"-*.log

# Big enough for the largest starting file and some growth.
case "$TARGET" in
  tokenizer) MAX_LEN=8192 ;;
  uinfer) MAX_LEN=32768 ;;
  *) MAX_LEN=2048 ;;
esac

export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1${UBSAN_OPTIONS:+:$UBSAN_OPTIONS}"

# A small file must not make a reader use much memory (512 MB for one allocation,
# 2 GB in all) or time (10 s).
#
# The processes share the grown corpus. libFuzzer's own -fork mode is not used: it
# reports success when a starting file breaks the target.
JOBS="${UINFER_FUZZ_JOBS:-$(getconf _NPROCESSORS_ONLN)}"
pids=()
for ((job = 0; job < JOBS; ++job)); do
  "$PROGRAM" \
    -max_total_time="$SECONDS_TO_RUN" -max_len="$MAX_LEN" -reload=5 -print_final_stats=1 \
    -timeout=10 -malloc_limit_mb=512 -rss_limit_mb=2048 \
    -dict="$FUZZ_DIR/dictionaries/$TARGET.dict" -artifact_prefix="$FINDINGS/" \
    "$OUT/corpus/$TARGET" "$FUZZ_DIR/corpus/$TARGET" > "$OUT/$TARGET-$job.log" 2>&1 &
  pids+=("$!")
done

broken=0
for ((job = 0; job < JOBS; ++job)); do
  if ! wait "${pids[$job]}"; then
    broken=1
    echo "---- $TARGET, process $job: the end of its log" >&2
    tail -n 80 "$OUT/$TARGET-$job.log" >&2
  fi
done
echo "$TARGET: $(cat "$OUT/$TARGET"-*.log | awk '/number_of_executed_units/ {n += $2} END {print n + 0}') inputs in $JOBS processes, $(find "$OUT/corpus/$TARGET" -type f | wc -l | tr -d ' ') in the grown corpus"

found="$(find "$FINDINGS" -type f)"
if [ "$broken" -ne 0 ] || [ -n "$found" ]; then
  echo "error: $TARGET broke. Run a saved input again with: $PROGRAM <file>" >&2
  echo "$found" >&2
  exit 1
fi
