"""Tests for the thresholds source of truth and its generated C++ header."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = REPO_ROOT / "scripts" / "gen_thresholds.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_thresholds", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_generator(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(GENERATOR_PATH), *args],
        capture_output=True,
        text=True,
    )


def test_extract_finds_every_constant_in_order():
    gen = _load_generator()
    entries = gen.extract(gen.DEFAULT_SOURCE.read_text(encoding="utf-8"))
    assert entries, "no thresholds parsed"
    names = [entry.name for entry in entries]
    assert names == sorted(names, key=names.index), "order must follow the file"
    assert len(names) == len(set(names)), "threshold names must be unique"


def test_parsed_values_match_the_imported_module():
    gen = _load_generator()
    entries = gen.extract(gen.DEFAULT_SOURCE.read_text(encoding="utf-8"))
    imported = importlib.import_module("uinfer_validate.thresholds")
    for entry in entries:
        assert getattr(imported, entry.name) == entry.value, entry.name


def test_values_round_trip_through_their_literals():
    gen = _load_generator()
    entries = gen.extract(gen.DEFAULT_SOURCE.read_text(encoding="utf-8"))
    for entry in entries:
        literal = repr(entry.value)
        assert float(literal) == entry.value, entry.name
        # The C++ literal must be identical to the Python repr() string.
        assert entry.cpp_line() == (
            f"inline constexpr double {entry.name} = {literal};"
        ), entry.name


def test_committed_header_matches_the_source_byte_for_byte():
    gen = _load_generator()
    entries = gen.extract(gen.DEFAULT_SOURCE.read_text(encoding="utf-8"))
    rendered = gen.render(entries)
    assert gen.DEFAULT_HEADER.read_text(encoding="utf-8") == rendered
    assert "namespace uinfer::thresholds" in rendered
    assert rendered.startswith(gen.HEADER_BANNER)


def test_check_passes_on_the_committed_header():
    result = _run_generator("--check")
    assert result.returncode == 0, result.stderr
    assert "thresholds.h up to date" in result.stdout


def test_check_fails_on_a_stale_header(tmp_path: Path):
    stale = tmp_path / "thresholds.h"
    stale.write_text("// stale\n", encoding="utf-8")
    result = _run_generator("--check", "--header", str(stale))
    assert result.returncode == 1
    assert "---" in result.stdout and "+++" in result.stdout


def test_write_then_check_round_trip(tmp_path: Path):
    header = tmp_path / "thresholds.h"
    wrote = _run_generator("--header", str(header))
    assert wrote.returncode == 0, wrote.stderr
    checked = _run_generator("--check", "--header", str(header))
    assert checked.returncode == 0, checked.stderr


def test_missing_source_fails_cleanly(tmp_path: Path):
    result = _run_generator("--check", "--source", str(tmp_path / "nope.py"))
    assert result.returncode == 1
    assert "gen_thresholds:" in result.stderr
