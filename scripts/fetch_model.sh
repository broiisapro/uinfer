#!/usr/bin/env bash
# Download and verify the pinned model files listed in scripts/models.lock.
#
# Usage: [UINFER_MODEL_DIR=<dir>] scripts/fetch_model.sh [--with 1.5b|vibevoice-rt]
#
# Files land in <dir>/<repo name>/ (default ./models). Files whose sha256
# already matches the lock are skipped, partial downloads resume, and every
# file is verified with shasum -a 256 (macOS) or sha256sum (Linux).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK="$SCRIPT_DIR/models.lock"
MODEL_DIR="${UINFER_MODEL_DIR:-./models}"
MODEL_REPOS=("Qwen/Qwen2.5-0.5B" "Qwen/Qwen2.5-0.5B-Instruct")

usage() {
  echo "usage: $0 [--with 1.5b|vibevoice-rt]" >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --with)
      shift
      case "${1:-}" in
        1.5b | vibevoice-rt)
          echo "not pinned yet" >&2
          exit 2
          ;;
        *) usage ;;
      esac
      ;;
    *) usage ;;
  esac
done

[ -f "$LOCK" ] || {
  echo "ERROR: $LOCK not found" >&2
  exit 1
}
command -v curl >/dev/null 2>&1 || {
  echo "ERROR: curl is required" >&2
  exit 1
}

if command -v shasum >/dev/null 2>&1; then
  sha256_of() { shasum -a 256 "$1" | awk '{print $1}'; }
elif command -v sha256sum >/dev/null 2>&1; then
  sha256_of() { sha256sum "$1" | awk '{print $1}'; }
else
  echo "ERROR: shasum or sha256sum is required" >&2
  exit 1
fi

file_size() { wc -c <"$1" | tr -d ' '; }

fetch_one() {
  local repo="$1" revision="$2" file="$3" want_sha="$4" want_bytes="$5"
  local dir="$MODEL_DIR/${repo##*/}"
  local out="$dir/$file"
  local url="https://huggingface.co/$repo/resolve/$revision/$file"
  mkdir -p "$dir"

  if [ -f "$out" ] && [ "$(file_size "$out")" = "$want_bytes" ] &&
    [ "$(sha256_of "$out")" = "$want_sha" ]; then
    printf 'SKIP %s/%s (sha256 ok)\n' "$repo" "$file"
    return 0
  fi

  printf 'FETCH %s/%s\n' "$repo" "$file"
  if ! curl --fail --location --retry 3 --retry-delay 2 --continue-at - --output "$out" "$url"; then
    rm -f "$out"
    curl --fail --location --retry 3 --retry-delay 2 --output "$out" "$url"
  fi

  local got_sha got_bytes
  got_sha="$(sha256_of "$out")"
  got_bytes="$(file_size "$out")"
  if [ "$got_sha" != "$want_sha" ] || [ "$got_bytes" != "$want_bytes" ]; then
    echo "ERROR: $out failed verification (sha256=$got_sha bytes=$got_bytes)" >&2
    exit 1
  fi
  printf 'OK   %s/%s (%s bytes)\n' "$repo" "$file" "$got_bytes"
}

revisions=()
for repo in "${MODEL_REPOS[@]}"; do
  revision="$(awk -F'|' -v r="$repo" '!/^#/ && NF >= 5 && $1 == r { print $2; exit }' "$LOCK")"
  if [ -z "$revision" ]; then
    echo "ERROR: no lock record for $repo" >&2
    exit 1
  fi
  revisions+=("$revision")
done

for index in "${!MODEL_REPOS[@]}"; do
  repo="${MODEL_REPOS[$index]}"
  found=0
  while IFS='|' read -r r revision file sha bytes; do
    case "$r" in \#* | "") continue ;; esac
    [ "$r" = "$repo" ] || continue
    [ -n "${sha:-}" ] && [ -n "${bytes:-}" ] || continue
    found=1
    fetch_one "$r" "$revision" "$file" "$sha" "$bytes"
  done <"$LOCK"
  if [ "$found" != 1 ]; then
    echo "ERROR: no lock records for $repo" >&2
    exit 1
  fi
done

printf 'OK %s@%s OK %s@%s\n' \
  "${MODEL_REPOS[0]}" "${revisions[0]}" \
  "${MODEL_REPOS[1]}" "${revisions[1]}"
