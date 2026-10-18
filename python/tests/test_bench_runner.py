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
        bench_runner, "detect_busy", lambda: ["pid=42 cpu=99.0% build-runner run"]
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
    assert "pid=42 cpu=99.0% build-runner run" in output
    assert not list(workspace.results.glob("*.jsonl"))


def test_busy_processes_detection():
    ps_text = (
        "  PID %CPU COMMAND\n"
        "    1  95.0 /usr/local/bin/build-runner run\n"
        "  123   0.5 /usr/bin/true\n"
        "  456  50.0 /usr/bin/cmake --build x\n"
        "  789  90.0 /usr/bin/python3 unrelated-script\n"
        "  999  99.0 Runner.Listener run --startuptype service\n"
    )
    found = bench_runner.busy_processes(ps_text, own_pids={999})
    assert len(found) == 2
    assert any("build-runner" in line for line in found)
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
