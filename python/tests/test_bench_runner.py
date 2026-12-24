"""Benchmark harness tests with fake ``uinfer`` and fake ``llama-bench``.

No real benchmark runs: the fakes are committed under
``python/tests/fixtures/`` and driven through executable wrappers in a unique
temporary directory. Gate values are injected through environment variables.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from uinfer_validate import bench_runner

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE_UINFER = REPO_ROOT / "python" / "tests" / "fixtures" / "fake_uinfer_bench.py"
FAKE_LLAMA = REPO_ROOT / "python" / "tests" / "fixtures" / "fake_llama_bench.py"


def make_executable(path: Path, script: Path) -> Path:
    path.write_text(f"#!/bin/sh\nexec {sys.executable!r} {str(script)!r} \"$@\"\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.fixture()
def workspace(tmp_path: Path) -> SimpleNamespace:
    model = tmp_path / "model" / "Qwen2.5-0.5B"
    model.mkdir(parents=True)
    results = tmp_path / "results"
    results.mkdir()
    gguf = tmp_path / "gguf"
    gguf.mkdir()
    (gguf / "Qwen2.5-0.5B-f32.gguf").write_text("stub", encoding="utf-8")
    (gguf / "Qwen2.5-0.5B-q8_0.gguf").write_text("stub", encoding="utf-8")
    return SimpleNamespace(
        tmp=tmp_path,
        model=model,
        results=results,
        gguf=gguf,
        engine=make_executable(tmp_path / "fake_uinfer", FAKE_UINFER),
        llama_bench=make_executable(tmp_path / "fake_llama_bench", FAKE_LLAMA),
        uinfer_log=tmp_path / "uinfer.log",
        llama_log=tmp_path / "llama.log",
    )


@pytest.fixture(autouse=True)
def quiet_machine(monkeypatch):
    monkeypatch.setattr(bench_runner, "detect_busy", lambda: [])


def run_bench(workspace: SimpleNamespace, *args: str) -> int:
    return bench_runner.main(
        [
            "--model",
            str(workspace.model),
            "--engine",
            str(workspace.engine),
            "--llama-bench",
            str(workspace.llama_bench),
            "--gguf-dir",
            str(workspace.gguf),
            "--results-dir",
            str(workspace.results),
            "--gap-seconds",
            "0",
            "--allow-noisy",
            *args,
        ]
    )


def records_in(workspace: SimpleNamespace) -> list[dict]:
    files = sorted(workspace.results.glob("*.jsonl"))
    assert len(files) == 1
    return [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]


def test_quick_suite_records_and_gates_pass(workspace, capsys):
    assert run_bench(workspace, "--suite", "quick", "--check-gates") == 0
    output = capsys.readouterr().out
    assert re.search(r"^GATE PASS int8_tg128_t4=80\.0 tok/s \(>=50\)$", output, re.M)
    assert re.search(r"^GATE PASS int8_over_f32=2\.67 \(>=2\.0\)$", output, re.M)
    assert re.search(r"^RESULTS .* \(3 records\)$", output, re.M)

    records = records_in(workspace)
    assert len(records) == 3
    assert {(record["variant"], record["backend"]) for record in records} == {
        ("f32", "neon"),
        ("int8", "neon"),
        ("f32", "accelerate"),
    }
    for record in records:
        bench_runner.validate_record(record)
        assert record["engine"] == "uinfer"
        assert record["threads"] == 4
        assert record["pp"] == 128 and record["tg"] == 128
        assert record["machine"]["cpu"] == "Fake CPU"


def test_gate_fails_on_slow_int8(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_BENCH_TG_INT8", "40")
    assert run_bench(workspace, "--suite", "quick", "--check-gates") == 1
    output = capsys.readouterr().out
    assert re.search(r"^GATE FAIL int8_tg128_t4=40\.0 tok/s \(>=50\)$", output, re.M)
    assert re.search(r"^GATE FAIL int8_over_f32=1\.33 \(>=2\.0\)$", output, re.M)


def test_gate_fails_on_ratio(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_BENCH_TG_INT8", "55")
    monkeypatch.setenv("FAKE_BENCH_TG_F32", "30")
    assert run_bench(workspace, "--suite", "quick", "--check-gates") == 1
    output = capsys.readouterr().out
    assert re.search(r"^GATE PASS int8_tg128_t4=55\.0 tok/s \(>=50\)$", output, re.M)
    assert re.search(r"^GATE FAIL int8_over_f32=1\.83 \(>=2\.0\)$", output, re.M)


def test_llamacpp_engine_and_info_line(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(workspace.llama_log))
    assert run_bench(workspace, "--suite", "quick", "--engines", "uinfer,llama.cpp", "--check-gates") == 0
    output = capsys.readouterr().out
    assert re.search(r"^INFO uinfer_int8 vs llama\.cpp_q8_0 tg128 t4 = 133\.3%$", output, re.M)

    records = records_in(workspace)
    variants = {(record["engine"], record["variant"]) for record in records}
    assert ("llama.cpp", "q8_0") in variants
    assert ("llama.cpp", "f32-gguf") in variants
    assert all(record["engine_version"].startswith("llama.cpp v0.7.0") for record in records if record["engine"] == "llama.cpp")

    invocations = workspace.llama_log.read_text(encoding="utf-8").splitlines()
    assert len(invocations) == 2
    for invocation in invocations:
        assert "-p 128" in invocation and "-n 128" in invocation
        assert "-t 4" in invocation and "-ngl 0" in invocation and "-r 1" in invocation
        assert "-o json" in invocation


def test_full_suite_uses_all_threads_and_repetitions(workspace, monkeypatch):
    monkeypatch.setenv("FAKE_BENCH_LOG", str(workspace.uinfer_log))
    assert run_bench(workspace, "--suite", "full", "--engines", "uinfer") == 0
    records = records_in(workspace)
    assert len(records) == 9
    assert {record["threads"] for record in records} == {1, 4, 10}
    invocations = workspace.uinfer_log.read_text(encoding="utf-8").splitlines()
    assert len(invocations) == 9
    assert all("--reps 5" in invocation for invocation in invocations)
    assert all("--json" in invocation for invocation in invocations)


def test_refuses_when_busy(workspace, capsys, monkeypatch):
    monkeypatch.setattr(
        bench_runner, "detect_busy", lambda: ["pid=42 cpu=99.0% runsvc run"]
    )
    assert (
        bench_runner.main(
            [
                "--model",
                str(workspace.model),
                "--engine",
                str(workspace.engine),
                "--results-dir",
                str(workspace.results),
                "--suite",
                "quick",
            ]
        )
        == 2
    )
    output = capsys.readouterr().out
    assert "refusing to run" in output
    assert "pid=42 cpu=99.0% runsvc run" in output
    assert not list(workspace.results.glob("*.jsonl"))


def test_busy_processes_detection():
    ps_text = (
        "  PID %CPU COMMAND\n"
        "    1  95.0 /usr/local/bin/runsvc run\n"
        "  123   0.5 /usr/bin/true\n"
        "  456  50.0 /usr/bin/cmake --build x\n"
        "  789  90.0 /usr/bin/python3 unrelated-script\n"
        "  999  99.0 Runner.Listener run --startuptype service\n"
    )
    found = bench_runner.busy_processes(ps_text, own_pids={999})
    assert len(found) == 2
    assert any("runsvc" in line for line in found)
    assert any("cmake" in line for line in found)


def test_load_is_busy_thresholds():
    assert bench_runner.load_is_busy(load=3.0, cpu_count=10) is None
    overloaded = bench_runner.load_is_busy(load=40.0, cpu_count=10)
    assert overloaded == "load average 40.0 > 10 CPUs"


def test_unknown_engine_is_usage_error(workspace, capsys):
    assert run_bench(workspace, "--suite", "quick", "--engines", "bogus") == 2
    assert "unknown engine" in capsys.readouterr().err


def test_check_gates_requires_uinfer(workspace, capsys):
    assert run_bench(workspace, "--suite", "quick", "--engines", "llama.cpp", "--check-gates") == 2
    assert "needs uinfer records" in capsys.readouterr().err
    assert not list(workspace.results.glob("*.jsonl"))


def test_missing_gguf_fails_cleanly(workspace, capsys):
    (workspace.gguf / "Qwen2.5-0.5B-q8_0.gguf").unlink()
    (workspace.gguf / "Qwen2.5-0.5B-f32.gguf").unlink()
    assert run_bench(workspace, "--suite", "quick", "--engines", "llama.cpp") == 2
    assert "run scripts/build_llamacpp.sh first" in capsys.readouterr().err


def test_console_scripts_are_wired():
    for name in ("uinfer-bench", "uinfer-report"):
        executable = shutil.which(name)
        if executable is None:
            pytest.skip(f"{name} console script is not on PATH")
        result = subprocess.run([executable, "--help"], capture_output=True, text=True)
        assert result.returncode == 0


# Phase 2 ------------------------------------------------------------------

# The shared stand-in does not know the thread options; this one answers like an
# engine that does: threads is the total, with threads_e and schedule added.
MIX_ENGINE = '''
import json, os, subprocess, sys

arguments = sys.argv[1:]
result = subprocess.run([sys.executable, FAKE, *arguments], capture_output=True, text=True)
sys.stderr.write(result.stderr)
if result.returncode:
    sys.exit(result.returncode)
record = json.loads(result.stdout)
options = dict(zip(arguments[1:], arguments[2:]))
extra = int(options.get("--threads-e", 0))
if extra and not os.environ.get("MIX_UNREPORTED"):
    record["threads"] += extra
    record["threads_e"] = extra
    record["schedule"] = options.get("--schedule", "dynamic")
print(json.dumps(record))
'''


@pytest.fixture()
def phase2(workspace, monkeypatch):
    script = workspace.tmp / "mix_engine.py"
    script.write_text(f"FAKE = {str(FAKE_UINFER)!r}\n{MIX_ENGINE}", encoding="utf-8")
    make_executable(workspace.engine, script)
    monkeypatch.setattr(
        bench_runner, "machine", lambda: {"cpu": "Fake CPU", "p_cores": 3, "e_cores": 5}
    )
    monkeypatch.setenv("FAKE_BENCH_LOG", str(workspace.uinfer_log))
    return workspace


def make_record(variant="f32", threads=4, pp=1000.0, tg=30.0, **extra) -> dict:
    return {
        "schema": 1,
        "engine": "uinfer",
        "variant": variant,
        "backend": "neon",
        "threads": threads,
        "pp": 128,
        "tg": 128,
        "pp_tps": {"median": pp, "min": pp, "max": pp},
        "tg_tps": {"median": tg, "min": tg, "max": tg},
        "engine_version": "test",
        "machine": {"cpu": "Fake CPU"},
        "timestamp": "2026-12-01T00:00:00+00:00",
        **extra,
    }


def test_phase1_is_the_default_and_adds_nothing(phase2, capsys):
    assert run_bench(phase2, "--suite", "quick", "--check-gates") == 0
    output = capsys.readouterr().out
    assert [line.split("=")[0] for line in output.splitlines() if line.startswith("GATE")] == [
        "GATE PASS int8_tg128_t4",
        "GATE PASS int8_over_f32",
    ]
    assert len(records_in(phase2)) == 3
    log = phase2.uinfer_log.read_text(encoding="utf-8")
    for option in ("--threads-e", "--schedule", "int8-dot", "int8-g32", "bf16"):
        assert option not in log


def test_phase2_adds_quant_rows_and_thread_mixes(phase2):
    assert run_bench(phase2, "--suite", "quick", "--phase", "2") == 0
    records = records_in(phase2)
    assert [(r["variant"], r["threads"]) for r in records[3:6]] == [
        ("int8-dot", 4),
        ("int8-g32", 4),
        ("bf16", 4),
    ]
    assert [
        (r["variant"], r["threads"], r.get("threads_e"), r.get("schedule")) for r in records[6:]
    ] == [("int8", 3, None, None), ("int8", 8, 5, "static"), ("int8", 8, 5, "dynamic")]
    log = phase2.uinfer_log.read_text(encoding="utf-8").splitlines()
    assert [line.split("--threads ")[1].split(" --pp")[0] for line in log[6:]] == [
        "3",
        "3 --threads-e 5 --schedule static",
        "3 --threads-e 5",
    ]


def test_performance_core_row_is_not_run_twice(phase2, monkeypatch):
    monkeypatch.setattr(bench_runner, "machine", lambda: {"p_cores": 4, "e_cores": 6})
    assert run_bench(phase2, "--suite", "quick", "--phase", "2") == 0
    keys = [
        (r["variant"], r["backend"], r["threads"], r.get("schedule")) for r in records_in(phase2)
    ]
    assert len(keys) == len(set(keys)) == 8


def test_unknown_core_counts_skip_the_mixes(phase2, capsys, monkeypatch):
    monkeypatch.setattr(bench_runner, "machine", lambda: {"p_cores": 0, "e_cores": 0})
    assert run_bench(phase2, "--suite", "quick", "--phase", "2") == 0
    assert "thread mixes skipped" in capsys.readouterr().out
    assert len(records_in(phase2)) == 6


def test_engine_that_does_not_report_the_mix_is_refused(phase2, capsys, monkeypatch):
    monkeypatch.setenv("MIX_UNREPORTED", "1")
    assert run_bench(phase2, "--suite", "quick", "--phase", "2") == 2
    assert "thread mix" in capsys.readouterr().err


def test_records_differing_only_in_schedule_are_told_apart():
    static = make_record("int8", 10, tg=1.0, threads_e=6, schedule="static")
    dynamic = make_record("int8", 10, tg=2.0, threads_e=6, schedule="dynamic")
    plain = make_record("int8", 10, tg=3.0)
    records = [static, dynamic, plain]
    find = bench_runner.find_record
    assert find(records, "int8", "neon", 10, schedule="static") is static
    assert find(records, "int8", "neon", 10, schedule="dynamic") is dynamic
    assert find(records, "int8", "neon", 10) is plain
    assert find([static, dynamic], "int8", "neon", 10) is None


def test_gates_never_take_a_mixed_core_record():
    mixed = [
        make_record(quant, 4, tg=999.0, threads_e=2, schedule=schedule)
        for quant in ("int8", "f32")
        for schedule in ("static", "dynamic")
    ]
    llama = {**make_record("q8_0", 4, tg=100.0), "engine": "llama.cpp", "backend": "cpu"}
    assert bench_runner.percent_of_llamacpp([*mixed, llama]) is None
    ok, lines = bench_runner.evaluate_gates([*mixed, llama])
    assert not ok and all("=missing" in line for line in lines)
    plain = [make_record("int8", 4, tg=80.0), make_record("f32", 4, tg=30.0)]
    assert bench_runner.percent_of_llamacpp([*mixed, *plain, llama]) == pytest.approx(80.0)
    assert bench_runner.evaluate_gates([*mixed, *plain])[1] == [
        "GATE PASS int8_tg128_t4=80.0 tok/s (>=50)",
        "GATE PASS int8_over_f32=2.67 (>=2.0)",
    ]
