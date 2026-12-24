#!/usr/bin/env bash
# Prints what a built binary needs from the machine it runs on: its shared
# libraries, and the oldest system versions able to load it.
#
# Usage: binary-deps.sh BINARY
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 BINARY" >&2
  exit 2
fi
binary="$1"

case "$(uname -s)" in
  Darwin)
    otool -L "$binary"
    echo "minimum macOS version:"
    otool -l "$binary" | awk '$1 == "cmd" { found = ($2 == "LC_BUILD_VERSION") }
      found && $1 == "minos" { print "  " $2 }'
    ;;
  Linux)
    ldd "$binary"
    echo "newest symbol version needed from each runtime:"
    symbols="$(objdump -T "$binary")"
    for prefix in GLIBC GLIBCXX CXXABI GCC; do
      newest="$(grep -oE "\b${prefix}_[0-9]+(\.[0-9]+)*" <<<"$symbols" | sort -uV | tail -n 1 || true)"
      echo "  ${newest:-$prefix: none}"
    done
    ;;
  *)
    echo "unsupported system: $(uname -s)" >&2
    exit 1
    ;;
esac
