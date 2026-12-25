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
from uinfer_validate.thresholds import (
    GATE2_INT8_VS_LLAMACPP_Q8_PCT,
    PP128_F32_SPEEDUP_MIN,
    ROOFLINE_FRACTION_INT8_T4,
)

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

MODEL_CONFIG = REPO_ROOT / "tests" / "fixtures" / "qwen2.5-0.5b-config" / "config.json"
# Qwen2.5-0.5B: 493,961,216 weights, one byte each, and a 4-byte scale for each
# of the 456,064 output rows.
INT8_BYTES_PER_TOKEN = 493_961_216 + 4 * 456_064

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
    shutil.copy(MODEL_CONFIG, workspace.model / "config.json")
    return workspace


def write_bandwidth(workspace, bytes_per_second: float) -> Path:
    path = workspace.tmp / "bandwidth.json"
    entry = {"name": "bandwidth/t4", "run_type": "iteration", "bytes_per_second": bytes_per_second}
    path.write_text(json.dumps({"benchmarks": [entry]}), encoding="utf-8")
    return path


def bandwidth_for(workspace, fraction: float) -> Path:
    """A bandwidth at which the fake's 80 tok/s int8 reads ``fraction`` of it."""
    return write_bandwidth(workspace, 80.0 * INT8_BYTES_PER_TOKEN / fraction)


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


def write_baseline(workspace, *records) -> Path:
    path = workspace.tmp / "phase1.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def run_phase2(workspace, *args: str) -> int:
    return run_bench(
        workspace, "--suite", "quick", "--engines", "uinfer,llama.cpp", "--phase", "2",
        "--check-gates", *args,
    )


def gate_line(output: str, name: str) -> str:
    lines = [line for line in output.splitlines() if re.match(rf"GATE (PASS|FAIL) {name}=", line)]
    assert len(lines) == 1, output
    return lines[0]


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


def test_phase2_gates_all_pass(phase2, capsys):
    baseline = write_baseline(phase2, make_record(pp=600.0))
    bandwidth = bandwidth_for(phase2, 0.65)
    assert run_phase2(phase2, "--pp128-baseline", str(baseline), "--bandwidth", str(bandwidth)) == 0
    output = capsys.readouterr().out
    assert [line for line in output.splitlines() if line.startswith("GATE")] == [
        "GATE PASS int8_tg128_t4=80.0 tok/s (>=50)",
        "GATE PASS int8_over_f32=2.67 (>=2.0)",
        "GATE PASS int8_vs_llamacpp_q8_0_tg128_t4=133.3% (>=70%)",
        "GATE PASS pp128_f32_speedup=1.67 (>=1.5)",
        "GATE PASS roofline_fraction_int8_t4=0.65 (>=0.60)",
    ]


def test_phase2_without_the_data_fails(phase2, capsys):
    assert run_bench(phase2, "--suite", "quick", "--phase", "2", "--check-gates") == 1
    output = capsys.readouterr().out
    assert [line for line in output.splitlines() if line.startswith("GATE FAIL")] == [
        "GATE FAIL int8_vs_llamacpp_q8_0_tg128_t4=missing (>=70%)",
        "GATE FAIL pp128_f32_speedup=missing (>=1.5)",
        "GATE FAIL roofline_fraction_int8_t4=missing (>=0.60)",
    ]


@pytest.mark.parametrize(("factor", "status"), [(1.001, "PASS"), (0.999, "FAIL"), (None, "FAIL")])
def test_llamacpp_gate_limit(phase2, capsys, monkeypatch, factor, status):
    percent = GATE2_INT8_VS_LLAMACPP_Q8_PCT
    speed = "nan" if factor is None else str(80.0 / (percent * factor / 100.0))
    monkeypatch.setenv("FAKE_LLAMA_TG", speed)
    assert run_phase2(phase2) == 1
    line = gate_line(capsys.readouterr().out, "int8_vs_llamacpp_q8_0_tg128_t4")
    assert line.startswith(f"GATE {status} ")


@pytest.mark.parametrize(("factor", "status"), [(1.001, "PASS"), (0.999, "FAIL")])
def test_pp128_gate_limit(phase2, capsys, factor, status):
    baseline = write_baseline(phase2, make_record(pp=1000.0 / (PP128_F32_SPEEDUP_MIN * factor)))
    run_phase2(phase2, "--pp128-baseline", str(baseline))
    line = gate_line(capsys.readouterr().out, "pp128_f32_speedup")
    assert line.startswith(f"GATE {status} ")


@pytest.mark.parametrize(
    ("record", "value"),
    [
        (make_record(pp=float("nan")), "nan"),
        (make_record(pp=float("inf")), "0.00"),
        (make_record(pp=0.0), "missing"),
        (make_record("int8", pp=100.0), "missing"),
        (make_record(threads=10, pp=100.0), "missing"),
        (make_record(pp=100.0, threads_e=2, schedule="dynamic"), "missing"),
        ({**make_record(pp=100.0), "pp": 64}, "missing"),
    ],
    ids=["nan", "inf", "zero", "other-quant", "other-threads", "mixed-cores", "other-pp"],
)
def test_pp128_gate_bad_baseline_fails(phase2, capsys, record, value):
    baseline = write_baseline(phase2, record)
    assert run_phase2(phase2, "--pp128-baseline", str(baseline)) == 1
    line = gate_line(capsys.readouterr().out, "pp128_f32_speedup")
    assert line == f"GATE FAIL pp128_f32_speedup={value} (>=1.5)"


@pytest.mark.parametrize("speed", ["nan", "inf"])
def test_pp128_gate_current_value_must_be_finite(phase2, capsys, monkeypatch, speed):
    monkeypatch.setenv("FAKE_BENCH_PP", speed)
    baseline = write_baseline(phase2, make_record(pp=100.0))
    assert run_phase2(phase2, "--pp128-baseline", str(baseline)) == 1
    line = gate_line(capsys.readouterr().out, "pp128_f32_speedup")
    assert line == f"GATE FAIL pp128_f32_speedup={speed} (>=1.5)"


@pytest.mark.parametrize(("factor", "status"), [(1.001, "PASS"), (0.999, "FAIL")])
def test_roofline_gate_limit(phase2, capsys, factor, status):
    bandwidth = bandwidth_for(phase2, ROOFLINE_FRACTION_INT8_T4 * factor)
    run_phase2(phase2, "--bandwidth", str(bandwidth))
    line = gate_line(capsys.readouterr().out, "roofline_fraction_int8_t4")
    assert line.startswith(f"GATE {status} ")


def test_roofline_gate_nan_bandwidth_fails(phase2, capsys):
    bandwidth = write_bandwidth(phase2, float("nan"))
    assert run_phase2(phase2, "--bandwidth", str(bandwidth)) == 1
    line = gate_line(capsys.readouterr().out, "roofline_fraction_int8_t4")
    assert line == "GATE FAIL roofline_fraction_int8_t4=nan (>=0.60)"


def test_roofline_gate_needs_the_model_config(phase2, capsys):
    (phase2.model / "config.json").unlink()
    assert run_phase2(phase2, "--bandwidth", str(bandwidth_for(phase2, 0.9))) == 1
    line = gate_line(capsys.readouterr().out, "roofline_fraction_int8_t4")
    assert line == "GATE FAIL roofline_fraction_int8_t4=missing (>=0.60)"


@pytest.mark.parametrize("option", ["--pp128-baseline", "--bandwidth"])
def test_unreadable_phase2_input_is_a_usage_error(phase2, capsys, option):
    assert run_phase2(phase2, option, str(phase2.tmp / "absent")) == 2
    assert "absent" in capsys.readouterr().err
    assert not list(phase2.results.glob("*.jsonl"))


# Phase 3 ------------------------------------------------------------------


@pytest.fixture()
def phase3(phase2):
    (phase2.model / "model-int4.uinfer").write_text("stub", encoding="utf-8")
    return phase2


def test_phase3_adds_the_int4_row(phase3, capsys):
    assert run_bench(phase3, "--suite", "quick", "--phase", "3") == 0
    rows = [(r["variant"], r["backend"], r["threads"]) for r in records_in(phase3)]
    assert rows == [
        ("f32", "neon", 4), ("int8", "neon", 4), ("f32", "accelerate", 4), ("int4", "neon", 4),
    ]
    for line in phase3.uinfer_log.read_text(encoding="utf-8").splitlines():
        assert ("model-int4.uinfer" in line) == ("int4" in line.split("--quant")[1])


def test_phase3_uses_the_given_file(phase3, capsys):
    other = phase3.tmp / "other.uinfer"
    assert run_bench(phase3, "--suite", "quick", "--phase", "3", "--int4-model", str(other)) == 2
    assert f"no int4 model at {other}" in capsys.readouterr().err
    assert not phase3.uinfer_log.exists()  # said before any benchmark ran
    other.write_text("stub", encoding="utf-8")
    assert run_bench(phase3, "--suite", "quick", "--phase", "3", "--int4-model", str(other)) == 0
    assert "other.uinfer" in phase3.uinfer_log.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("int4", "int8", "status"),
    [
        (80.1, 80.0, "PASS"),
        (80.0, 80.0, "FAIL"),
        (79.9, 80.0, "FAIL"),
        (float("nan"), 80.0, "FAIL"),
        (float("inf"), 80.0, "FAIL"),
        (80.0, 0.0, "FAIL"),
    ],
)
def test_int4_gate(int4, int8, status):
    records = [make_record("int8", tg=int8), make_record("int4", tg=int4)]
    ok, lines = bench_runner.evaluate_phase3_gates(records)
    assert ok == (status == "PASS")
    assert len(lines) == 1
    assert re.fullmatch(rf"GATE {status} int4_tg_over_int8_tg=\S+ \(>1\.0\)", lines[0])


@pytest.mark.parametrize("present", ["int8", "int4"])
def test_int4_gate_without_a_record_fails(present):
    ok, lines = bench_runner.evaluate_phase3_gates([make_record(present)])
    assert not ok and lines == ["GATE FAIL int4_tg_over_int8_tg=missing (>1.0)"]


def test_phase3_gate_decides_the_exit_code(phase3, capsys, monkeypatch):
    monkeypatch.setattr(
        bench_runner, "evaluate_phase3_gates", lambda records: (False, ["GATE FAIL int4"])
    )
    assert run_bench(phase3, "--suite", "quick", "--phase", "3", "--check-gates") == 1
    output = capsys.readouterr().out
    assert "GATE PASS int8_tg128_t4=" in output and "GATE FAIL int4" in output
    assert "pp128_f32_speedup" not in output


# Metal suite --------------------------------------------------------------


@pytest.fixture()
def metal(workspace, monkeypatch):
    monkeypatch.setenv("FAKE_LLAMA_BACKENDS", "MTL,CPU")
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(workspace.llama_log))
    monkeypatch.setenv("FAKE_BENCH_LOG", str(workspace.uinfer_log))

    def fake_pytorch(model, variant, threads, repetitions, **_):
        return make_record(variant, threads=0, engine="pytorch", backend="mps"), []

    monkeypatch.setattr(bench_runner, "run_pytorch", fake_pytorch)
    return workspace


def test_metal_suite_writes_the_three_engines(metal):
    assert run_bench(
        metal, "--suite", "metal", "--gap-seconds", "0", "--llama-bench", str(metal.llama_bench)
    ) == 0
    rows = [(r["engine"], r["variant"], r["backend"]) for r in records_in(metal)]
    assert rows == [
        ("uinfer", "f32", "metal"),
        ("uinfer", "int8", "metal"),
        ("llama.cpp", "f32-gguf", "metal"),
        ("llama.cpp", "q8_0", "metal"),
        ("pytorch", "mps-bf16", "mps"),
    ]
    assert all("--backend metal" in line for line in metal.uinfer_log.read_text().splitlines())
    assert all("-ngl 99" in line for line in metal.llama_log.read_text().splitlines())


@pytest.mark.parametrize("suite", ["quick", "metal"])
def test_repetitions_replace_those_of_the_suite(metal, suite):
    options = ("--gap-seconds", "0", "--llama-bench", str(metal.llama_bench), "--engines", "uinfer,llama.cpp")
    assert run_bench(metal, "--suite", suite, "--repetitions", "3", *options) == 0
    assert all("--reps 3" in line for line in metal.uinfer_log.read_text().splitlines())
    assert all("-r 3" in line for line in metal.llama_log.read_text().splitlines())


def test_repetitions_must_be_positive(metal, capsys):
    assert run_bench(metal, "--repetitions", "0") == 2
    assert "--repetitions must be at least 1" in capsys.readouterr().err
    assert not metal.uinfer_log.exists()


def test_metal_suite_refuses_a_cpu_only_llama_bench(metal, capsys, monkeypatch):
    # Such a build ignores -ngl, so its numbers would be labelled wrongly.
    monkeypatch.setenv("FAKE_LLAMA_BACKENDS", "CPU")
    assert run_bench(
        metal, "--suite", "metal", "--gap-seconds", "0", "--llama-bench", str(metal.llama_bench)
    ) == 2
    assert "built without Metal" in capsys.readouterr().err
    assert list(metal.results.iterdir()) == []


def test_metal_suite_has_no_gates_and_no_phases(metal, capsys):
    for option in (("--check-gates",), ("--phase", "2")):
        assert run_bench(metal, "--suite", "metal", *option) == 2
        assert "--suite metal" in capsys.readouterr().err


def test_llamacpp_percentage_ignores_metal_rows():
    records = [
        make_record("int8", tg=40.0),
        make_record("q8_0", tg=200.0, engine="llama.cpp", backend="metal"),
        make_record("q8_0", tg=80.0, engine="llama.cpp", backend="cpu"),
    ]
    assert bench_runner.percent_of_llamacpp(records) == pytest.approx(50.0)
    assert bench_runner.percent_of_llamacpp(records[:2]) is None


def test_a_record_without_a_key_or_of_another_schema_is_refused():
    record = make_record()
    bench_runner.validate_record(record)
    with pytest.raises(ValueError, match="tg_tps"):
        bench_runner.validate_record({key: value for key, value in record.items() if key != "tg_tps"})
    with pytest.raises(ValueError, match="schema 2"):
        bench_runner.validate_record({**record, "schema": 2})


def fake_run(monkeypatch, stdout: str, returncode: int = 0) -> list[list[str]]:
    commands = []

    def run(command, **options):
        commands.append(command)
        return SimpleNamespace(stdout=stdout, stderr="the reason", returncode=returncode)

    monkeypatch.setattr(bench_runner.subprocess, "run", run)
    return commands


@pytest.mark.parametrize("runner", ["uinfer", "pytorch"])
def test_only_one_good_record_is_accepted(monkeypatch, runner):
    def run():
        if runner == "uinfer":
            return bench_runner.run_uinfer(Path("engine"), Path("model"), "int8", "neon", 4, 5)
        return bench_runner.run_pytorch(Path("model"), "cpu-f32", 4, 5)

    line = json.dumps(make_record())
    commands = fake_run(monkeypatch, f"\n{line}\n")
    assert run()[0] == make_record()
    options = dict(zip(commands[0], commands[0][1:]))
    assert (options["--threads"], options["--reps"]) == ("4", "5")
    assert (options["--pp"], options["--tg"]) == (str(bench_runner.PP), str(bench_runner.TG))
    for stdout in ("", f"{line}\n{line}\n"):
        fake_run(monkeypatch, stdout)
        with pytest.raises(RuntimeError, match="exactly one JSON record"):
            run()
    fake_run(monkeypatch, line, returncode=1)
    with pytest.raises(RuntimeError, match="exit 1.*the reason"):
        run()


# Taken when the module loads, before the fixture above replaces it.
REAL_DETECT_BUSY = bench_runner.detect_busy


def test_detect_busy_reports_processes_and_load(monkeypatch):
    pattern = bench_runner.BUSY_PATTERNS[0]
    fake_run(monkeypatch, f"  PID  %CPU COMMAND\n 99999  95.0 {pattern} x\n 99998 bad {pattern}\n")
    monkeypatch.setattr(bench_runner.os, "getloadavg", lambda: (1000.0, 0.0, 0.0))
    found = REAL_DETECT_BUSY()
    assert len(found) == 2
    assert found[0].startswith("pid=99999")
    assert found[1].startswith("load average 1000.0")

    def no_ps(*args, **options):
        raise OSError("no ps")

    monkeypatch.setattr(bench_runner.subprocess, "run", no_ps)
    monkeypatch.setattr(bench_runner.os, "getloadavg", lambda: (0.0, 0.0, 0.0))
    assert REAL_DETECT_BUSY() == []
