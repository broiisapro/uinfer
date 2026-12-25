#!/usr/bin/env bash
# Packs a built uinfer binary into uinfer-LABEL-PLATFORM.tar.gz, holding one
# directory of the same name with the program, LICENSE, README.md and
# THIRD_PARTY_LICENSES, the notices of the libraries inside the program.
#
# Usage: pack-release.sh BINARY LABEL PLATFORM OUT_DIR
#
# BINARY is BUILD_DIR/bin/uinfer: BUILD_DIR/CMakeCache.txt tells where the
# sources of the libraries are. A library this script doesn't know is an error.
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

# The libraries come from the build itself, so the notices belong to the exact
# versions inside the program.
cache="$(dirname "$binary")/../CMakeCache.txt"
if [ ! -f "$cache" ]; then
  echo "::error::no CMakeCache.txt in the build directory of $binary" >&2
  exit 1
fi
if grep -q '^UINFER_METAL:BOOL=ON$' "$cache"; then
  echo "::error::metal-cpp is in this build, and its license is not packed" >&2
  exit 1
fi
notices="$staging/$name/THIRD_PARTY_LICENSES"
echo "The uinfer program contains the following libraries." >"$notices"
packed=" "
while IFS='=' read -r entry source; do
  library="${entry%_SOURCE_DIR:STATIC}"
  case "$library" in
    uinfer | gtest | gmock | googletest-distribution | benchmark) continue ;; # Not in the program.
    nlohmann_json) license=LICENSE.MIT ;;
    utf8proc) license=LICENSE.md ;;
    httplib) license=LICENSE ;;
    *)
      echo "::error::unknown library $library: add its license to $0" >&2
      exit 1
      ;;
  esac
  if [ ! -s "$source/$license" ]; then
    echo "::error::no license of $library at $source/$license" >&2
    exit 1
  fi
  printf '\n==== %s ====\n\n' "$library" >>"$notices"
  cat "$source/$license" >>"$notices"
  packed+="$library "
done < <(grep '_SOURCE_DIR:STATIC=' "$cache")
for library in nlohmann_json utf8proc httplib; do
  if [[ "$packed" != *" $library "* ]]; then
    echo "::error::$library is not in $cache, so its license is missing" >&2
    exit 1
  fi
done
chmod 644 "$notices"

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
