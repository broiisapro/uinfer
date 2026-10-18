"""Tests for the llama.cpp output parser (no llama.cpp binary required)."""

from __future__ import annotations

import json

import pytest

from uinfer_validate.bench_llamacpp import (
    entries_to_records,
    machine_description,
    parse_llama_bench_json,
    variant_from_filename,
)

PP_ENTRY = {
    "build_commit": "620d2225cc436ab0b001e3200e590e3b286ef9ab",
    "build_number": 1234,
    "model_filename": "Qwen2.5-0.5B-q8_0.gguf",
    "model_type": "qwen2 0.5B Q8_0",
    "n_threads": 4,
    "n_gpu_layers": 0,
    "n_prompt": 16,
    "n_gen": 0,
    "avg_ts": 100.0,
    "stddev_ts": 1.0,
    "samples_ts": [90.0, 100.0, 110.0],
}
TG_ENTRY = {
    "build_commit": "620d2225cc436ab0b001e3200e590e3b286ef9ab",
    "build_number": 1234,
    "model_filename": "Qwen2.5-0.5B-q8_0.gguf",
    "model_type": "qwen2 0.5B Q8_0",
    "n_threads": 4,
    "n_gpu_layers": 0,
    "n_prompt": 0,
    "n_gen": 16,
    "avg_ts": 50.0,
    "stddev_ts": 2.0,
    "samples_ts": [40.0, 50.0, 60.0],
}


def test_parse_llama_bench_json_accepts_an_array():
    entries = parse_llama_bench_json(json.dumps([PP_ENTRY, TG_ENTRY]))
    assert len(entries) == 2


@pytest.mark.parametrize("payload", ["{}", '"text"', "[1, 2]", "not json"])
def test_parse_llama_bench_json_rejects_bad_shapes(payload):
    with pytest.raises(ValueError):
        parse_llama_bench_json(payload)


def test_entries_to_records_merges_pp_and_tg():
    records = entries_to_records(
        [PP_ENTRY, TG_ENTRY],
        engine_version="llama.cpp v0.7.0 @ deadbeef",
        machine={"cpu": "test"},
        timestamp="2026-01-01T00:00:00+00:00",
    )
    assert len(records) == 1
    record = records[0]
    assert record["schema"] == 1
    assert record["engine"] == "llama.cpp"
    assert record["variant"] == "q8_0"
    assert record["backend"] == "cpu"
    assert record["threads"] == 4
    assert record["pp"] == 16
    assert record["tg"] == 16
    assert record["pp_tps"] == {"median": 100.0, "min": 90.0, "max": 110.0}
    assert record["tg_tps"] == {"median": 50.0, "min": 40.0, "max": 60.0}
    assert record["engine_version"] == "llama.cpp v0.7.0 @ deadbeef"
    assert record["machine"] == {"cpu": "test"}
    assert record["timestamp"] == "2026-01-01T00:00:00+00:00"


def test_entries_to_records_falls_back_to_avg_ts():
    entry = dict(TG_ENTRY)
    entry["samples_ts"] = []
    records = entries_to_records([entry], machine={}, timestamp="t")
    assert records[0]["tg_tps"] == {"median": 50.0, "min": 50.0, "max": 50.0}
    assert records[0]["pp_tps"] == {"median": 0.0, "min": 0.0, "max": 0.0}


def test_entries_to_records_groups_by_model_and_threads():
    other_threads = dict(TG_ENTRY, n_threads=1, samples_ts=[10.0])
    other_model = dict(TG_ENTRY, model_filename="Qwen2.5-0.5B-f32.gguf", samples_ts=[5.0])
    records = entries_to_records([TG_ENTRY, other_threads, other_model], machine={}, timestamp="t")
    assert sorted((record["variant"], record["threads"]) for record in records) == [
        ("f32-gguf", 4),
        ("q8_0", 1),
        ("q8_0", 4),
    ]


def test_entries_to_records_default_version_uses_the_lock():
    records = entries_to_records([TG_ENTRY], machine={}, timestamp="t")
    assert records[0]["engine_version"].startswith("llama.cpp v0.7.0 @ 620d2225")


def test_entries_to_records_falls_back_to_build_fields(monkeypatch):
    import uinfer_validate.bench_llamacpp as bench_llamacpp

    monkeypatch.setattr(bench_llamacpp, "locked_version", lambda: bench_llamacpp.ENGINE)
    records = entries_to_records([TG_ENTRY], machine={}, timestamp="t")
    assert records[0]["engine_version"] == (
        "llama.cpp build 1234 @ 620d2225cc436ab0b001e3200e590e3b286ef9ab"
    )


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("Qwen2.5-0.5B-q8_0.gguf", "q8_0"),
        ("Qwen2.5-0.5B-f32.gguf", "f32-gguf"),
        ("/tmp/models/Qwen2.5-0.5B-q8_0.gguf", "q8_0"),
        ("model-f16.gguf", "model-f16"),
    ],
)
def test_variant_from_filename(filename, expected):
    assert variant_from_filename(filename) == expected


def test_machine_description_has_the_prd_fields():
    machine = machine_description()
    assert set(machine) == {"cpu", "p_cores", "e_cores", "os", "compiler"}
    assert isinstance(machine["p_cores"], int)
    assert isinstance(machine["e_cores"], int)
