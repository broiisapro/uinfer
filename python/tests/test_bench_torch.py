"""Pure-helper tests for the PyTorch benchmark row (no torch import, no model)."""

from __future__ import annotations

from uinfer_validate import bench_torch


def test_summarize_reports_median_min_max():
    summary = bench_torch.summarize([3.0, 1.0, 2.0])
    assert summary == {"median": 2.0, "min": 1.0, "max": 3.0}
    assert bench_torch.summarize([5.0]) == {"median": 5.0, "min": 5.0, "max": 5.0}


def test_build_record_matches_the_prd_schema():
    machine = {"cpu": "Apple M5", "p_cores": 4, "e_cores": 6, "os": "macOS 27", "compiler": "clang"}
    record = bench_torch.build_record(
        "cpu-f32", 4, 128, 128, [900.0, 910.0], [30.0, 32.0], "torch test", machine
    )
    assert record["schema"] == 1
    assert record["engine"] == "pytorch"
    assert record["variant"] == "cpu-f32"
    assert record["backend"] == "cpu"
    assert record["threads"] == 4
    assert record["pp_tps"] == {"median": 905.0, "min": 900.0, "max": 910.0}
    assert record["tg_tps"] == {"median": 31.0, "min": 30.0, "max": 32.0}
    assert record["machine"] == machine
    assert record["timestamp"].endswith("+00:00")


def test_mps_record_maps_to_the_mps_backend_and_zero_threads():
    record = bench_torch.build_record(
        "mps-bf16", 0, 128, 128, [1.0], [2.0], "torch test", {"cpu": "x"}
    )
    assert record["backend"] == "mps"
    assert record["variant"] == "mps-bf16"
    assert record["threads"] == 0


def test_module_import_does_not_pull_in_torch():
    import subprocess
    import sys

    code = (
        "import uinfer_validate.bench_torch as bench_torch, sys;"
        "assert 'torch' not in sys.modules, 'bench_torch must import torch lazily';"
        "assert bench_torch.summarize([1.0])['median'] == 1.0"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_every_timed_run_generates_the_full_length(tmp_path, monkeypatch):
    """A model that wants to stop must not shorten a run: the speed divides by tg."""
    import json
    import shutil
    from pathlib import Path

    import torch
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    fixture = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "tiny-qwen2"
    for name in ("config.json", "model.safetensors"):
        shutil.copy(fixture / name, tmp_path / name)
    ids = [5, 90, 17, 300]
    model = Qwen2ForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)
    greedy = model.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=3)[0, len(ids):].tolist()
    # The end token of this model is one it generates within three tokens.
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": greedy[1]}), encoding="utf-8")

    lengths = []
    generate = Qwen2ForCausalLM.generate

    def recording(self, input_ids, **options):
        output = generate(self, input_ids, **options)
        lengths.append((options["max_new_tokens"], output.shape[1] - input_ids.shape[1]))
        return output

    monkeypatch.setattr(Qwen2ForCausalLM, "generate", recording)
    monkeypatch.setattr(bench_torch, "prompt_ids", lambda model_dir, length: ids[:length])
    record = bench_torch.benchmark_variant(tmp_path, "cpu-f32", pp=4, tg=8, repetitions=2, threads=1)
    assert lengths == [(1, 1), (9, 9), (1, 1), (9, 9), (1, 1)]
    assert record["pp_tps"]["median"] > 0
    assert (record["pp"], record["tg"], record["threads"]) == (4, 8, 1)
