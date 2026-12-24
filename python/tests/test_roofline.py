"""Roofline tests with example bandwidth files and records (no benchmark runs)."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "bench" / "roofline.py"
CONFIG_DIR = REPO_ROOT / "tests" / "fixtures" / "qwen2.5-0.5b-config"

spec = importlib.util.spec_from_file_location("roofline", SCRIPT)
roofline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(roofline)

# Qwen2.5-0.5B, counted by hand: the layer matrices and the LM head.
WEIGHTS = 493_961_216
OUTPUT_ROWS = 456_064


def bench_entry(name: str, rate: float, **extra) -> dict:
    return {"name": name, "run_type": "iteration", "bytes_per_second": rate, **extra}


def write_bandwidth(tmp_path: Path, *entries: dict) -> Path:
    path = tmp_path / "bandwidth.json"
    path.write_text(json.dumps({"context": {}, "benchmarks": list(entries)}), encoding="utf-8")
    return path


def make_record(variant="int8", threads=4, tg=80.0, **extra) -> dict:
    return {
        "engine": "uinfer",
        "variant": variant,
        "backend": "neon",
        "threads": threads,
        "tg": 128,
        "tg_tps": {"median": tg, "min": tg, "max": tg},
        **extra,
    }


@pytest.mark.parametrize(
    ("name", "threads"),
    [
        ("bandwidth/t4", 4),
        ("bandwidth_triad/threads:10", 10),
        ("bandwidth/64MiB/t1/real_time", 1),
        ("bandwidth/4096", None),
        ("bandwidth", None),
    ],
)
def test_thread_count_in_the_benchmark_name(name, threads):
    assert roofline.threads_in_name(name) == threads


def test_bandwidth_per_thread_count(tmp_path):
    path = write_bandwidth(
        tmp_path,
        bench_entry("bandwidth_read/t4", 90.0),
        bench_entry("bandwidth_read/t4", 100.0),
        bench_entry("bandwidth_read/t4", 98.0),
        bench_entry("bandwidth_triad/t4", 80.0),
        bench_entry("bandwidth_read/t1", 40.0),
        bench_entry("gemv_f32/neon/896x896/t4", 999.0),
        bench_entry("bandwidth_read/t10", 7.0, error_occurred=True),
    )
    # The median of the repetitions, then the best of the bandwidth benchmarks.
    assert roofline.read_bandwidth(path) == {1: 40.0, 4: 98.0}


def test_bandwidth_prefers_the_reported_median(tmp_path):
    def aggregate(kind: str, rate: float) -> dict:
        return bench_entry(
            f"bandwidth/t4_{kind}", rate, run_type="aggregate",
            aggregate_name=kind, run_name="bandwidth/t4",
        )

    path = write_bandwidth(
        tmp_path,
        bench_entry("bandwidth/t4", 10.0),
        aggregate("mean", 20.0),
        aggregate("median", 30.0),
        aggregate("stddev", 500.0),
    )
    assert roofline.read_bandwidth(path) == {4: 30.0}


def test_gpu_rows_have_no_place_under_a_cpu_roof():
    config = roofline.read_model_config(CONFIG_DIR)
    points, skipped = roofline.decode_points([make_record(backend="metal")], {4: 1e11}, config)
    assert points == []
    assert skipped == ["int8 metal t4: the bandwidth is the CPU's"]


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), 0.0, -1.0, None])
def test_bad_bandwidth_is_not_hidden_by_a_good_one(tmp_path, rate):
    bad = bench_entry("bandwidth_a/t4", rate)
    if rate is None:
        del bad["bytes_per_second"]
    path = write_bandwidth(tmp_path, bench_entry("bandwidth_b/t4", 100.0), bad)
    assert math.isnan(roofline.read_bandwidth(path)[4])


def test_bandwidth_file_without_a_usable_entry_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no bandwidth benchmark"):
        roofline.read_bandwidth(write_bandwidth(tmp_path, bench_entry("gemv/t4", 1.0)))
    broken = tmp_path / "broken.json"
    broken.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        roofline.read_bandwidth(broken)


@pytest.mark.parametrize(
    ("quant", "expected"),
    [
        ("f32", 4 * WEIGHTS),
        ("bf16", 2 * WEIGHTS),
        ("int8", WEIGHTS + 4 * OUTPUT_ROWS),
        ("int8-dot", WEIGHTS + 4 * OUTPUT_ROWS),
        ("int8-g32", WEIGHTS + 4 * (WEIGHTS // 32)),
        ("int8-g64", WEIGHTS + 4 * (WEIGHTS // 64)),
        ("int8-g128", WEIGHTS + 4 * (WEIGHTS // 128)),
    ],
)
def test_weight_bytes_per_token(quant, expected):
    config = roofline.read_model_config(CONFIG_DIR)
    assert roofline.weight_bytes_per_token(config, quant) == expected


def test_unknown_quant_and_missing_config(tmp_path):
    assert roofline.weight_bytes_per_token(roofline.read_model_config(CONFIG_DIR), "int4") is None
    assert roofline.read_model_config(tmp_path) is None
    (tmp_path / "config.json").write_text('{"hidden_size": 8}', encoding="utf-8")
    assert roofline.read_model_config(tmp_path) is None


def test_points_use_the_total_thread_count_and_name_the_mix():
    config = roofline.read_model_config(CONFIG_DIR)
    rate = 80.0 * roofline.weight_bytes_per_token(config, "int8")
    records = [
        make_record(),
        make_record(threads=10, threads_e=6, schedule="static"),
        make_record(threads=10, threads_e=6, schedule="dynamic", tg=40.0),
        make_record("int4"),
        make_record(threads=7),
        {**make_record(), "engine": "llama.cpp", "variant": "q8_0"},
    ]
    points, skipped = roofline.decode_points(records, {4: 2 * rate, 10: 4 * rate}, config)
    assert [(point["label"], point["fraction"]) for point in points] == [
        ("int8 neon t4", pytest.approx(0.5)),
        ("int8 neon t10 (6 E-core, static)", pytest.approx(0.25)),
        ("int8 neon t10 (6 E-core, dynamic)", pytest.approx(0.125)),
    ]
    assert skipped == [
        "int4 neon t4: no byte count for this format",
        "int8 neon t7: no bandwidth for 7 threads",
    ]


def write_results(tmp_path: Path, *records: dict) -> Path:
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_main_draws_the_chart(tmp_path, capsys):
    results = write_results(tmp_path, make_record(), make_record("f32", tg=30.0))
    bandwidth = write_bandwidth(tmp_path, bench_entry("bandwidth/t4", 1e11))
    out = tmp_path / "img" / "roofline.png"
    args = ["--results", str(results), "--bandwidth", str(bandwidth), "--model", str(CONFIG_DIR)]
    assert roofline.main([*args, "--out", str(out)]) == 0
    assert out.read_bytes().startswith(b"\x89PNG")
    output = capsys.readouterr().out
    # 80 tok/s of 495,785,472 bytes each, against 100 GB/s.
    assert "ROOFLINE int8 neon t4: 39.7 of 100.0 GB/s, fraction=0.40" in output


@pytest.mark.parametrize("broken", ["--results", "--bandwidth", "--model", "nothing-to-plot"])
def test_main_without_usable_input(tmp_path, capsys, broken):
    threads = 7 if broken == "nothing-to-plot" else 4
    options = {
        "--results": write_results(tmp_path, make_record(threads=threads)),
        "--bandwidth": write_bandwidth(tmp_path, bench_entry("bandwidth/t4", 1e11)),
        "--model": CONFIG_DIR,
    }
    if broken in options:
        options[broken] = tmp_path / "absent"
    out = tmp_path / "roofline.png"
    args = [str(item) for pair in options.items() for item in pair]
    assert roofline.main([*args, "--out", str(out)]) == 2
    assert "roofline:" in capsys.readouterr().err
    assert not out.exists()


def test_script_runs_from_the_command_line():
    result = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "docs/img/roofline.png" in result.stdout.replace("\n", "").replace(" ", "")


def test_the_best_pass_is_the_roof(tmp_path):
    # Other programs slow the average down, and a low roof makes the gate easy.
    # A real row of uinfer_micro_bench on a busy machine:
    entry = bench_entry("bandwidth/read/t4/real_time", 49325402478.8, **{"GB/s": 49.3, "best_GB/s": 94.8})
    assert roofline.read_bandwidth(write_bandwidth(tmp_path, entry)) == {4: pytest.approx(94.8e9)}


@pytest.mark.parametrize("best", [0.0, float("nan"), "fast"])
def test_a_bad_best_pass_is_not_replaced_by_the_average(tmp_path, best):
    entry = bench_entry("bandwidth/read/t4/real_time", 5e10, **{"best_GB/s": best})
    assert math.isnan(roofline.read_bandwidth(write_bandwidth(tmp_path, entry))[4])
