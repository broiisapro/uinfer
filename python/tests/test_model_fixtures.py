"""Tests for the corrupted tiny-model fixtures used by the loader error paths."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from uinfer_validate import model_fixtures

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "model"
SOURCE = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"


def test_missing_tensor_fixture_removes_exactly_one_tensor():
    source = load_file(str(SOURCE / "model.safetensors"))
    missing = load_file(str(FIXTURES / "missing-tensor" / "model.safetensors"))
    assert set(source) - set(missing) == {model_fixtures.REMOVED_TENSOR}
    assert set(missing) <= set(source)
    for name, tensor in missing.items():
        assert torch.equal(tensor, source[name]), name


def test_unexpected_tensor_fixture_adds_exactly_one_tensor():
    source = load_file(str(SOURCE / "model.safetensors"))
    unexpected = load_file(str(FIXTURES / "unexpected-tensor" / "model.safetensors"))
    assert set(unexpected) - set(source) == {model_fixtures.EXTRA_TENSOR}
    assert set(source) <= set(unexpected)
    for name, tensor in source.items():
        assert torch.equal(unexpected[name], tensor), name
    extra = unexpected[model_fixtures.EXTRA_TENSOR]
    assert extra.dtype == torch.bfloat16
    assert tuple(extra.shape) == model_fixtures.EXTRA_SHAPE


def test_fixtures_copy_the_tiny_config_byte_for_byte():
    expected = (SOURCE / "config.json").read_bytes()
    for name in ("missing-tensor", "unexpected-tensor"):
        assert (FIXTURES / name / "config.json").read_bytes() == expected


def test_check_regenerates_the_committed_fixtures_byte_identically():
    assert model_fixtures.main(["--out", str(FIXTURES), "--check"]) == 0


def test_generate_into_a_temporary_directory(tmp_path):
    out = tmp_path / "model"
    assert model_fixtures.main(["--out", str(out)]) == 0
    differences = model_fixtures.compare_directories(FIXTURES, out)
    assert differences == []
