#!/usr/bin/env bash
# Packs a built uinfer binary into uinfer-LABEL-PLATFORM.tar.gz, holding one
# directory of the same name with the program, LICENSE and README.md.
#
# Usage: pack-release.sh BINARY LABEL PLATFORM OUT_DIR
#
# A missing LICENSE or README.md is an error, except when LABEL starts with
# dry-run-: then it is a warning and the archive holds what exists.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [ "$#" -ne 4 ]; then
  echo "usage: $0 BINARY LABEL PLATFORM OUT_DIR" >&2
  exit 2
fi
binary="$1"
label="$2"
platform="$3"
out_dir="$4"

if [[ ! "$label" =~ ^[0-9A-Za-z][0-9A-Za-z.-]*$ ]]; then
  echo "::error::the label may only hold letters, digits, dots and dashes" >&2
  exit 1
fi
case "$platform" in
  macos-arm64 | linux-x64) ;;
  *)
    echo "::error::unknown platform: $platform" >&2
    exit 1
    ;;
esac
if [ ! -f "$binary" ] || [ ! -x "$binary" ]; then
  echo "::error::no executable at $binary" >&2
  exit 1
fi

name="uinfer-$label-$platform"
staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
mkdir "$staging/$name"
cp "$binary" "$staging/$name/uinfer"
chmod 755 "$staging/$name/uinfer"

missing=()
for file in LICENSE README.md; do
  if [ -f "$REPO_ROOT/$file" ]; then
    cp "$REPO_ROOT/$file" "$staging/$name/$file"
    chmod 644 "$staging/$name/$file"
  else
    missing+=("$file")
  fi
done
if [ "${#missing[@]}" -gt 0 ]; then
  if [[ "$label" == dry-run-* ]]; then
    echo "::warning::$name is packed without: ${missing[*]}"
  else
    echo "::error::cannot pack $name, missing from the repository: ${missing[*]}" >&2
    exit 1
  fi
fi

mkdir -p "$out_dir"
# Keep macOS extended attributes and ._ files out of the archive.
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$out_dir/$name.tar.gz" -C "$staging" "$name"
echo "$out_dir/$name.tar.gz"
tar -tzf "$out_dir/$name.tar.gz"
