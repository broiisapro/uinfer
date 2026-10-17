#!/usr/bin/env bash
# python job: frozen sync and the pytest suite (no model downloads).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

uv sync --project python --frozen
uv run --project python pytest python/tests -q
