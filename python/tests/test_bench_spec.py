"""``uinfer-bench --suite spec`` with a stand-in engine; no real benchmark runs."""

from __future__ import annotations

import json
import re
import sys
from types import SimpleNamespace

import pytest

from uinfer_validate import bench_runner, bench_spec, report
from uinfer_validate.thresholds import SPEC_SPEEDUP_MIN

# Target alone: 40 tok/s. With a draft: SPEEDUPS[k] times that.
ENGINE = '''
import json, os, sys

arguments = sys.argv[1:]
options = dict(zip(arguments[1:-1], arguments[2:]))
with open(LOG, "a") as log:
    log.write(json.dumps({**options, "prompt_lines": open(options["--prompts"]).read().splitlines()}) + "\\n")
k = int(options.get("--spec-k", 0))
assert bool(k) == ("--draft" in options) == ("--draft-quant" in options)
assert "--pp" not in options  # an error together with --prompts
speed = 40.0 * (json.loads(os.environ["SPEEDUPS"])[str(k)] if k else 1.0)
rate = {"median": speed, "min": speed, "max": speed}
record = {
    "schema": 1, "engine": "uinfer", "variant": options["--quant"], "backend": options["--backend"],
    "threads": int(options["--threads"]), "pp": 23, "tg": int(options["--tg"]),
    "pp_tps": rate, "tg_tps": rate, "engine_version": "fake", "machine": {}, "timestamp": "now",
    "spec_k": k, "prompts": int(os.environ.get("PROMPT_COUNT", 8)),
}
if k:
    record.update(acceptance_rate=float(os.environ.get("ACCEPT", 0.75)), draft=options["--draft-quant"])
if os.environ.get("DROP"):
    del record[os.environ["DROP"]]
print(json.dumps(record))
'''
SPEEDUPS = {1: 1.05, 2: 1.1, 3: 1.2, 4: 1.45, 5: 1.4, 6: 1.3, 7: 1.0, 8: 0.9}


@pytest.fixture()
def workspace(tmp_path, monkeypatch) -> SimpleNamespace:
    models = tmp_path / "models"
    for name in ("Qwen2.5-1.5B-Instruct", "Qwen2.5-0.5B-Instruct"):
        (models / name).mkdir(parents=True)
    log = tmp_path / "engine.log"
    script = tmp_path / "engine.py"
    script.write_text(f"LOG = {str(log)!r}\n{ENGINE}", encoding="utf-8")
    engine = tmp_path / "engine"
    engine.write_text(f"#!/bin/sh\nexec {sys.executable!r} {str(script)!r} \"$@\"\n", encoding="utf-8")
    engine.chmod(0o755)
    monkeypatch.setattr(bench_runner, "detect_busy", lambda: [])
    monkeypatch.setenv("SPEEDUPS", json.dumps(SPEEDUPS))
    return SimpleNamespace(
        target=models / "Qwen2.5-1.5B-Instruct", draft=models / "Qwen2.5-0.5B-Instruct",
        engine=engine, log=log, results=tmp_path / "results",
    )


def run(workspace, *extra: str) -> int:
    return bench_runner.main([
        "--suite", "spec", "--model", str(workspace.target), "--engine", str(workspace.engine),
        "--results-dir", str(workspace.results), *extra,
    ])


def records_in(workspace) -> list[dict]:
    (path,) = workspace.results.glob("*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_spec_suite_runs_the_target_and_every_k(workspace, capsys):
    assert run(workspace, "--check-gates") == 0
    assert [record["spec_k"] for record in records_in(workspace)] == [0, 2, 3, 4, 5, 6, 7, 8]
    calls = [json.loads(line) for line in workspace.log.read_text(encoding="utf-8").splitlines()]
    assert "--draft" not in calls[0]
    assert all(call["--draft"] == str(workspace.draft) for call in calls[1:])
    assert all(call["--draft-quant"] == "int8" for call in calls[1:])
    # The same work everywhere, or the speedup means nothing.
    for key in ("--model", "--quant", "--backend", "--threads", "--tg", "--reps", "prompt_lines"):
        assert len({str(call[key]) for call in calls}) == 1, key
    assert calls[0]["prompt_lines"] == list(bench_spec.PROMPTS)
    output = capsys.readouterr().out
    assert re.search(r"^SPEC k=4 acceptance=75\.0% speedup=1\.45$", output, re.M)
    assert re.search(r"^GATE PASS spec_speedup_best_k=1\.45 \(>=1\.30\) k=4$", output, re.M)
    assert "int8_tg128_t4" not in output


@pytest.mark.parametrize(
    ("best", "status"), [(SPEC_SPEEDUP_MIN + 0.001, "PASS"), (SPEC_SPEEDUP_MIN - 0.001, "FAIL")]
)
def test_spec_gate_limit(workspace, capsys, monkeypatch, best, status):
    monkeypatch.setenv("SPEEDUPS", json.dumps({**dict.fromkeys(range(2, 9), 1.0), 6: best}))
    assert run(workspace, "--check-gates") == (0 if status == "PASS" else 1)
    assert re.search(rf"^GATE {status} spec_speedup_best_k=1\.30 .* k=6$", capsys.readouterr().out, re.M)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_spec_gate_refuses_broken_numbers(value):
    def record(k: int, speed: float) -> dict:
        return {"spec_k": k, "acceptance_rate": 0.5, "tg_tps": {"median": speed}}

    ok, lines = bench_spec.evaluate_gate([record(0, 40.0), record(2, value)])
    assert not ok and lines[-1].startswith("GATE FAIL spec_speedup_best_k=")
    ok, lines = bench_spec.evaluate_gate([record(0, 0.0), record(2, 40.0)])
    assert not ok and lines[-1].startswith("GATE FAIL spec_speedup_best_k=")


@pytest.mark.parametrize("key", ["spec_k", "acceptance_rate"])
def test_an_engine_that_ignores_the_draft_is_refused(workspace, capsys, monkeypatch, key):
    monkeypatch.setenv("DROP", key)
    assert run(workspace) == 2
    assert key in capsys.readouterr().err
    assert not workspace.results.exists()


def test_acceptance_rate_must_be_a_rate(workspace, capsys, monkeypatch):
    monkeypatch.setenv("ACCEPT", "75")
    assert run(workspace) == 2
    assert "acceptance_rate" in capsys.readouterr().err


@pytest.mark.parametrize("count", [0, 7])
def test_every_prompt_must_have_run(workspace, capsys, monkeypatch, count):
    monkeypatch.setenv("PROMPT_COUNT", str(count))
    assert run(workspace) == 2
    assert f"prompts={count}, expected 8" in capsys.readouterr().err


def test_the_numbers_of_tokens_and_the_format_can_be_chosen(workspace, capsys):
    assert run(workspace, "--spec-k", "1,3", "--spec-quant", "int8-dot", "--check-gates") == 1
    records = records_in(workspace)
    assert [(record["spec_k"], record["variant"]) for record in records] == [
        (0, "int8-dot"), (1, "int8-dot"), (3, "int8-dot"),
    ]
    assert [record.get("draft") for record in records] == [None, "int8-dot", "int8-dot"]
    assert "GATE FAIL spec_speedup_best_k=1.20 (>=1.30) k=3" in capsys.readouterr().out
    assert "| int8-dot | 3 | 75.0% | 48.0 | 1.20 |" in report.render_results(records)


@pytest.mark.parametrize("value", ["", "0", "2,x", "-1", "2,,3"])
def test_spec_k_takes_positive_numbers_only(workspace, capsys, value):
    with pytest.raises(SystemExit) as stopped:
        run(workspace, f"--spec-k={value}")
    assert stopped.value.code == 2
    assert "--spec-k" in capsys.readouterr().err
    assert not workspace.log.exists()


@pytest.mark.parametrize("option", [("--spec-k", "2"), ("--spec-quant", "int8")])
def test_other_suites_do_not_take_the_spec_options(workspace, capsys, option):
    assert bench_runner.main([
        "--suite", "quick", "--model", str(workspace.target), "--engine", str(workspace.engine), *option,
    ]) == 2
    assert "--suite spec" in capsys.readouterr().err


def test_missing_draft_is_a_usage_error(workspace, capsys):
    assert run(workspace, "--draft", str(workspace.draft / "nope")) == 2
    assert "draft model" in capsys.readouterr().err
    assert not workspace.log.exists()


def test_other_suites_do_not_take_a_draft(workspace, capsys):
    assert bench_runner.main([
        "--suite", "quick", "--model", str(workspace.target), "--engine", str(workspace.engine),
        "--draft", str(workspace.draft),
    ]) == 2
    assert "--suite spec" in capsys.readouterr().err


def test_spec_rows_never_stand_in_for_the_ordinary_ones(workspace):
    assert run(workspace) == 0
    records = records_in(workspace)
    assert bench_runner.find_record(records, "int8", "neon", 4) is None
    text = report.render_results(records)
    assert report.TABLE_HEADER not in text
    assert "| int8 | 0 (target alone) | n/a | 40.0 | 1.00 |" in text
    assert "| int8 | 4 | 75.0% | 58.0 | 1.45 |" in text


def test_each_run_in_a_file_is_compared_with_its_own_baseline():
    # Results files grow: a second run on the same day lands in the same file.
    def record(k: int, speed: float) -> dict:
        return {"spec_k": k, "acceptance_rate": 0.5, "tg_tps": {"median": speed}}

    records = [record(0, 40.0), record(4, 60.0), record(0, 50.0), record(4, 60.0)]
    assert [bench_spec.speedup(r, records) for r in records] == pytest.approx([1.0, 1.5, 1.0, 1.2])
