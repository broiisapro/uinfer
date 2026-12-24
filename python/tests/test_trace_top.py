"""Tests for the trace self-time summarizer and its fixtures."""

from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from uinfer_validate import trace_top

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "python" / "uinfer_validate" / "trace_top.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace"


def read_fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_xctrace_self_time_comes_from_the_leaf_frame():
    weights, total = trace_top.parse_xctrace(read_fixture("time_profile_small.xml"))
    assert total == 11_000_000.0
    by_keyword = {
        keyword: sum(value for symbol, value in weights.items() if keyword in symbol)
        for keyword in ("RefGemvF32", "NeonGemvF32", "_M_fill_insert", "main")
    }
    assert by_keyword == {
        "RefGemvF32": 5_000_000.0,
        "NeonGemvF32": 3_000_000.0,
        "_M_fill_insert": 2_000_000.0,
        "main": 1_000_000.0,
    }
    assert "<unknown>" not in weights


def test_sample_self_time_comes_from_the_sorted_section():
    weights, total = trace_top.parse_sample(read_fixture("sample_small.txt"))
    assert total == 100.0
    assert weights["uinfer::RefGemvF32  (in uinfer_micro_bench)"] == 60.0
    assert weights["uinfer::NeonGemvF32  (in uinfer_micro_bench)"] == 30.0
    assert weights["std::vector<float, std::allocator<float> >::_M_fill_insert  (in libc++)"] == 10.0


def test_render_top_orders_by_self_time_with_percentages():
    text = trace_top.render_top(Counter({"hot": 3.0, "warm": 1.0}), 4.0, top=15)
    lines = text.splitlines()
    assert len(lines) == 2
    assert "75.00%" in lines[0] and lines[0].endswith("hot")
    assert "25.00%" in lines[1] and lines[1].endswith("warm")


def test_render_top_applies_the_limit():
    weights = Counter({f"symbol_{i}": float(20 - i) for i in range(20)})
    text = trace_top.render_top(weights, float(sum(weights.values())), top=15)
    assert len(text.splitlines()) == 15


def test_sample_output_without_the_sorted_section_is_rejected():
    with pytest.raises(ValueError):
        trace_top.parse_sample("Analysis of sampling foo\nCall graph:\n")


def test_render_top_rejects_an_empty_capture():
    with pytest.raises(ValueError):
        trace_top.render_top(Counter(), 0.0, top=15)


def test_cli_writes_the_summary_file(tmp_path: Path):
    output = tmp_path / "top.txt"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--format",
            "xctrace",
            "--input",
            str(FIXTURES / "time_profile_small.xml"),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert output.read_text(encoding="utf-8") == result.stdout
    assert "RefGemvF32" in result.stdout.splitlines()[0]


def test_cli_accepts_the_sample_format(tmp_path: Path):
    output = tmp_path / "top.txt"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--format",
            "sample",
            "--input",
            str(FIXTURES / "sample_small.txt"),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "60.00%" in output.read_text(encoding="utf-8")


def test_frames_without_a_name_and_rows_without_a_weight_still_count():
    text = """<r>
      <row><weight id="w">3</weight><backtrace><frame addr="0x10"/></backtrace></row>
      <row><weight ref="w"/><tagged-backtrace><frame><symbol>Inner</symbol></frame></tagged-backtrace></row>
      <row><backtrace><frame/></backtrace></row>
      <row><weight>9</weight></row>
      <row><weight>9</weight><backtrace/></row>
    </r>"""
    weights, total = trace_top.parse_xctrace(text)
    assert weights == Counter({"0x10": 3.0, "Inner": 3.0, "<unknown>": 1.0})
    assert total == 7.0
