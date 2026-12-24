"""Report renderer tests: latest.md, the PNG, the README block and --check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from uinfer_validate import report


def make_record(engine: str, variant: str, backend: str, threads: int, pp: float, tg: float) -> dict:
    return {
        "schema": 1,
        "engine": engine,
        "variant": variant,
        "backend": backend,
        "threads": threads,
        "pp": 128,
        "tg": 128,
        "pp_tps": {"median": pp, "min": pp - 1, "max": pp + 1},
        "tg_tps": {"median": tg, "min": tg - 1, "max": tg + 1},
        "engine_version": "test",
        "machine": {
            "cpu": "Apple M5",
            "p_cores": 4,
            "e_cores": 6,
            "os": "macOS 27.0.1",
            "compiler": "Apple clang 21",
        },
        "timestamp": "2026-10-18T00:00:00+00:00",
    }


@pytest.fixture()
def results_file(tmp_path: Path) -> Path:
    records = [
        make_record("uinfer", "f32", "neon", 4, 900.0, 30.0),
        make_record("uinfer", "int8", "neon", 4, 1200.0, 80.0),
        make_record("llama.cpp", "q8_0", "cpu", 4, 500.0, 60.0),
        make_record("llama.cpp", "f32-gguf", "cpu", 4, 200.0, 20.0),
    ]
    path = tmp_path / "20261018-testhost.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return path


def test_render_latest_and_png(tmp_path, results_file, capsys):
    latest = tmp_path / "latest.md"
    png = tmp_path / "img" / "bench.png"
    assert report.main(["--results", str(results_file), "--latest", str(latest), "--png", str(png)]) == 0
    text = latest.read_text(encoding="utf-8")
    assert "Source: `bench/results/20261018-testhost.jsonl`" in text
    assert "Apple M5, 4 P + 6 E cores" in text
    assert "| uinfer | int8 | neon | 4 | 1200.0 | 80.0 | 79.0 | 81.0 |" in text
    assert "| llama.cpp | q8_0 | cpu | 4 | 500.0 | 60.0 | 59.0 | 61.0 |" in text
    assert png.is_file() and png.stat().st_size > 1000
    assert "wrote" in capsys.readouterr().out


def test_newest_results_picks_the_latest(tmp_path):
    older = tmp_path / "20260101-host.jsonl"
    newer = tmp_path / "20261018-host.jsonl"
    older.write_text("{}\n", encoding="utf-8")
    newer.write_text("{}\n", encoding="utf-8")
    assert report.newest_results(tmp_path) == newer


def test_no_results_is_usage_error(tmp_path, capsys):
    assert report.main(["--results-dir", str(tmp_path / "empty")]) == 2
    assert "no benchmark results" in capsys.readouterr().err


def test_readme_rewrite_only_touches_the_block(tmp_path, results_file):
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Title\n\nbefore\n<!-- bench:start -->\nold table\n<!-- bench:end -->\nafter\n",
        encoding="utf-8",
    )
    assert (
        report.main(
            [
                "--results",
                str(results_file),
                "--latest",
                str(tmp_path / "latest.md"),
                "--png",
                str(tmp_path / "bench.png"),
                "--readme",
                "--readme-path",
                str(readme),
            ]
        )
        == 0
    )
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Title\n\nbefore\n")
    assert text.endswith("after\n")
    assert "old table" not in text
    assert "| uinfer | int8 | neon | 4 | 1200.0 | 80.0 |" in text
    assert "Produced by `uinfer-report --readme`" in text


def test_check_passes_then_fails_when_stale(tmp_path, results_file, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- bench:start -->\nstale\n<!-- bench:end -->\ny\n", encoding="utf-8")
    args = [
        "--results",
        str(results_file),
        "--latest",
        str(tmp_path / "latest.md"),
        "--png",
        str(tmp_path / "bench.png"),
        "--readme-path",
        str(readme),
    ]
    assert report.main([*args, "--check"]) == 1
    assert "stale" in capsys.readouterr().err

    assert report.main([*args, "--readme"]) == 0
    assert report.main([*args, "--check"]) == 0
    assert "up to date" in capsys.readouterr().out

    readme.write_text(readme.read_text(encoding="utf-8").replace("| uinfer |", "| tampered |"), encoding="utf-8")
    assert report.main([*args, "--check"]) == 1


def test_check_without_a_block_passes(tmp_path, results_file, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("# no markers here\n", encoding="utf-8")
    assert report.main(["--results", str(results_file), "--readme-path", str(readme), "--check"]) == 0
    assert "nothing to check" in capsys.readouterr().out
    # The block and the first results arrive together, so neither is needed yet.
    empty = str(tmp_path / "empty")
    assert report.main(["--results-dir", empty, "--readme-path", str(readme), "--check"]) == 0


def test_check_with_a_block_needs_results(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("<!-- bench:start -->\n1.0\n<!-- bench:end -->\n", encoding="utf-8")
    empty = str(tmp_path / "empty")
    assert report.main(["--results-dir", empty, "--readme-path", str(readme), "--check"]) == 2
    assert "no benchmark results" in capsys.readouterr().err


def test_check_fails_when_the_readme_is_missing(tmp_path, results_file, capsys):
    missing = str(tmp_path / "README.md")
    assert report.main(["--results", str(results_file), "--readme-path", missing, "--check"]) == 1
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [
        "<!-- bench:start -->\n1.0\n",
        "1.0\n<!-- bench:end -->\n",
        "<!-- bench:end -->\n1.0\n<!-- bench:start -->\n",
        "<!-- bench:start -->\n1\n<!-- bench:end -->\n<!-- bench:start -->\n2\n<!-- bench:end -->\n",
    ],
    ids=["only-start", "only-end", "reversed", "two-blocks"],
)
def test_broken_markers_fail(tmp_path, results_file, capsys, text):
    readme = tmp_path / "README.md"
    readme.write_text(text, encoding="utf-8")
    args = ["--results", str(results_file), "--readme-path", str(readme)]
    assert report.main([*args, "--check"]) == 1
    assert "exactly one" in capsys.readouterr().err
    outputs = ["--latest", str(tmp_path / "latest.md"), "--png", str(tmp_path / "bench.png")]
    with pytest.raises(SystemExit):
        report.main([*args, *outputs, "--readme"])
    assert readme.read_text(encoding="utf-8") == text


def test_percent_of_llamacpp_is_in_the_block_and_checked(tmp_path, results_file, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("<!-- bench:start -->\n<!-- bench:end -->\n", encoding="utf-8")
    latest = tmp_path / "latest.md"
    args = [
        "--results",
        str(results_file),
        "--latest",
        str(latest),
        "--png",
        str(tmp_path / "bench.png"),
        "--readme-path",
        str(readme),
    ]
    assert report.main([*args, "--readme"]) == 0
    text = readme.read_text(encoding="utf-8")
    # 80.0 tok/s for int8 against 60.0 tok/s for llama.cpp Q8_0.
    assert "**133.3%** of llama.cpp Q8_0" in text
    assert "**133.3%** of llama.cpp Q8_0" in latest.read_text(encoding="utf-8")
    assert report.main([*args, "--check"]) == 0

    for shown, edited in (("133.3%", "143.3%"), ("| 80.0 |", "| 90.0 |")):
        assert shown in text
        readme.write_text(text.replace(shown, edited, 1), encoding="utf-8")
        capsys.readouterr()
        assert report.main([*args, "--check"]) == 1
        assert "stale" in capsys.readouterr().err


def test_percent_compares_only_matching_records():
    int8 = make_record("uinfer", "int8", "neon", 4, 1200.0, 45.0)
    q8 = make_record("llama.cpp", "q8_0", "cpu", 4, 500.0, 60.0)
    others = [
        make_record("uinfer", "int8", "neon", 10, 1.0, 1.0),
        make_record("uinfer", "int8", "ref", 4, 1.0, 1.0),
        make_record("llama.cpp", "q8_0", "cpu", 10, 1.0, 1.0),
        make_record("llama.cpp", "f32-gguf", "cpu", 4, 1.0, 1.0),
    ]
    assert report.llamacpp_line([*others, int8, q8]) == (
        "μInfer int8 decodes at **75.0%** of llama.cpp Q8_0 (tg128, 4 threads)."
    )
    assert report.llamacpp_line([*others, int8]) is None
    assert report.llamacpp_line([*others, q8]) is None


def test_readme_without_markers_is_an_error(tmp_path, results_file):
    readme = tmp_path / "README.md"
    readme.write_text("# no markers here\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        report.main(
            [
                "--results",
                str(results_file),
                "--latest",
                str(tmp_path / "latest.md"),
                "--png",
                str(tmp_path / "bench.png"),
                "--readme",
                "--readme-path",
                str(readme),
            ]
        )


def test_mixed_core_rows_are_named_and_left_out_of_the_comparison():
    plain = make_record("uinfer", "int8", "neon", 10, 1200.0, 80.0)
    static = {**plain, "threads_e": 6, "schedule": "static"}
    dynamic = {**plain, "threads_e": 6, "schedule": "dynamic"}
    table = report.render_table([plain, static, dynamic])
    assert "| uinfer | int8 | neon | 10 |" in table
    assert "| uinfer | int8 (6 E-core, static) | neon | 10 |" in table
    assert "| uinfer | int8 (6 E-core, dynamic) | neon | 10 |" in table
    mixed = {**static, "threads": 4, "threads_e": 2}
    q8 = make_record("llama.cpp", "q8_0", "cpu", 4, 500.0, 60.0)
    assert report.llamacpp_line([mixed, q8]) is None
