"""Tests for the Python reference stream behind tests/fixtures/runtime/rng_reference.json."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from uinfer_validate import rng_reference

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "python" / "uinfer_validate" / "rng_reference.py"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "runtime" / "rng_reference.json"


def test_matches_the_cpp_contract_values():
    # The same four values are checked in tests/contract/rng_test.cpp (seed 12345).
    rng = rng_reference.Rng(12345)
    assert [rng.next_u64() for _ in range(4)] == [
        13720838825685603483,
        2398916695208396998,
        17770384849984869256,
        891717726879801395,
    ]


def test_next_double_is_the_shifted_u64_stream():
    words = rng_reference.Rng(99)
    doubles = rng_reference.Rng(99)
    for _ in range(32):
        u64 = words.next_u64()
        assert doubles.next_double() == (u64 >> 11) * 2.0**-53


def test_fixture_is_byte_identical_to_a_fresh_build():
    assert FIXTURE.read_text(encoding="utf-8") == rng_reference.render(
        rng_reference.build_fixture()
    )


def test_fixture_has_the_documented_seeds_and_count():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert fixture["count"] == 1000
    assert [int(sequence["seed"]) for sequence in fixture["sequences"]] == [
        0,
        1,
        42,
        2**63 + 5,
    ]
    for sequence in fixture["sequences"]:
        assert len(sequence["u64"]) == 1000
        assert len(sequence["doubles"]) == 1000
        assert all(0 <= value < 2**64 for value in sequence["u64"])
        assert all(0.0 <= value < 1.0 for value in sequence["doubles"])


def test_check_passes_on_the_committed_fixture():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "up to date" in result.stdout


def test_regeneration_is_byte_identical(tmp_path: Path):
    output = tmp_path / "rng_reference.json"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.read_text(encoding="utf-8") == FIXTURE.read_text(encoding="utf-8")


def test_check_detects_a_stale_fixture(tmp_path: Path):
    stale = tmp_path / "rng_reference.json"
    stale.write_text("{}", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--output", str(stale)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "differs" in result.stdout
