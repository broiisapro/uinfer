#!/usr/bin/env bash
# Installs what clang needs for sanitizer builds on Ubuntu: the runtime
# libraries, which the clang package only recommends, and llvm-symbolizer, which
# turns addresses in a report into function names and lines.
set -euo pipefail

VERSION="$(clang -dumpversion | cut -d. -f1)"
sudo apt-get install -y --no-install-recommends "libclang-rt-$VERSION-dev" "llvm-$VERSION"
sudo ln -sf "/usr/bin/llvm-symbolizer-$VERSION" /usr/local/bin/llvm-symbolizer
