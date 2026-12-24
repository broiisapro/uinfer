"""The real CLI's ``bench --json`` record passes the harness validator.

The ``python`` CI job does not build C++, so this test skips when no built
``uinfer`` binary is present. Locally it runs the tiny fixture only (the real
model is never loaded by this test).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from uinfer_validate import bench_runner

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"
BINARY_CANDIDATES = (
    REPO_ROOT / "build" / "release" / "bin" / "uinfer",
    REPO_ROOT / "build" / "debug" / "bin" / "uinfer",
    REPO_ROOT / "build" / "asan" / "bin" / "uinfer",
)


def engine() -> Path:
    override = os.environ.get("UINFER_BIN")
    candidates = (Path(override),) if override else BINARY_CANDIDATES
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    pytest.skip("no built uinfer binary; the python CI job does not build C++")


def test_tiny_fixture_bench_json_is_a_valid_record():
    result = subprocess.run(
        [
            str(engine()),
            "bench",
            "--model",
            str(MODEL),
            "--backend",
            "ref",
            "--quant",
            "f32",
            "--threads",
            "1",
            "--pp",
            "8",
            "--tg",
            "8",
            "--max-seq",
            "64",
            "--reps",
            "1",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, result.stdout

    record = json.loads(lines[0])
    bench_runner.validate_record(record)
    assert record["engine"] == "uinfer"
    assert record["variant"] == "f32"
    assert record["backend"] == "ref"
    assert record["threads"] == 1
    assert record["threads_e"] == 0
    assert record["schedule"] == "static"
    assert record["pp"] == 8
    assert record["tg"] == 8
    for key in ("pp_tps", "tg_tps"):
        assert record[key]["min"] <= record[key]["median"] <= record[key]["max"]
    assert record["machine"]["cpu"]
    assert record["machine"]["compiler"]
    assert record["machine"]["os"]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", record["timestamp"])
    assert record["engine_version"]


def test_bench_json_rejects_impossible_max_seq():
    result = subprocess.run(
        [
            str(engine()),
            "bench",
            "--model",
            str(MODEL),
            "--backend",
            "ref",
            "--pp",
            "16",
            "--tg",
            "16",
            "--max-seq",
            "8",
            "--reps",
            "1",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode != 0
    assert result.stderr.strip()
