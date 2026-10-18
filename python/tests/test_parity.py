"""Parity harness tests against the fake engine (no C++, no real model).

The fake engine (``python/tests/fixtures/fake_uinfer.py``) serves the committed
HF summaries and synthetic golden arrays created per test in a unique temporary
directory, so every PASS and FAIL path runs hermetically.
"""

from __future__ import annotations

import json
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uinfer_validate import parity

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "qwen-parity"
FAKE = REPO_ROOT / "python" / "tests" / "fixtures" / "fake_uinfer.py"

VOCAB = 8
HIDDEN = 8
N_LAYERS = 25
MODEL_NAME = "Qwen2.5-0.5B"


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.model = root / "model" / MODEL_NAME
        self.goldens = root / "model" / "goldens"
        self.engine = root / "engine"
        self.prompts = json.loads((FIXTURES / "prompts.json").read_text(encoding="utf-8"))[
            "prompts"
        ]


@pytest.fixture()
def workspace(tmp_path: Path) -> Workspace:
    workspace = Workspace(tmp_path)
    workspace.model.mkdir(parents=True)
    summary = json.loads((FIXTURES / "goldens_summary.json").read_text(encoding="utf-8"))
    goldens = workspace.goldens / f"{MODEL_NAME}@{summary['model']['config_sha256']}"
    goldens.mkdir(parents=True)
    for prompt in workspace.prompts:
        length = len(prompt["ids"])
        rng = np.random.default_rng(7)
        np.save(goldens / f"{prompt['name']}.npy", rng.normal(size=(length, VOCAB)).astype(np.float32))
        np.save(
            goldens / f"{prompt['name']}.hidden.npy",
            rng.normal(size=(N_LAYERS, length, HIDDEN)).astype(np.float32),
        )
    workspace.engine.write_text(
        f"#!/bin/sh\nexec {sys.executable!r} {str(FAKE)!r} \"$@\"\n", encoding="utf-8"
    )
    workspace.engine.chmod(workspace.engine.stat().st_mode | stat.S_IXUSR)
    return workspace


def run_parity(
    workspace: Workspace,
    checks: str = "logits,greedy,ppl,int8",
    backends: str = "ref",
    extra: tuple[str, ...] = (),
) -> int:
    return parity.main(
        [
            "--model",
            str(workspace.model),
            "--engine",
            str(workspace.engine),
            "--check",
            checks,
            "--backends",
            backends,
            *extra,
        ]
    )


def test_all_checks_pass(workspace, capsys):
    assert run_parity(workspace) == 0
    output = capsys.readouterr().out
    assert re.search(
        r"^PARITY PASS backend=ref dtype=f32 max_abs_diff=0 top1=100\.00%$", output, re.M
    )
    assert re.search(
        r"^PARITY DETAIL backend=ref mean_abs_diff=0 kl_hf_uinfer=0$", output, re.M
    )
    assert re.search(r"^GREEDY PASS prompts=3 tokens=32 identical=3$", output, re.M)
    assert re.search(r"^PPL PASS uinfer=20\.2867 hf=20\.2867 rel=0$", output, re.M)
    assert re.search(
        r"^INT8 PASS ppl_f32=20\.2867 ppl_int8=20\.4896 ratio=1\.0100 top1_vs_f32=99\.50%$",
        output,
        re.M,
    )


def test_logit_noise_fails(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_UINFER_MODE", "noise:0.01")
    assert run_parity(workspace) == 1
    output = capsys.readouterr().out
    assert re.search(r"^PARITY FAIL backend=ref dtype=f32 max_abs_diff=", output, re.M)
    assert re.search(r"^PARITY DETAIL backend=ref mean_abs_diff=", output, re.M)
    assert re.search(r"^GREEDY PASS prompts=3 tokens=32 identical=3$", output, re.M)


def test_wrong_rope_fails(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_UINFER_MODE", "wrong-rope")
    assert run_parity(workspace, checks="logits") == 1
    assert re.search(r"^PARITY FAIL backend=ref", capsys.readouterr().out, re.M)


def test_wrong_greedy_token_fails(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_UINFER_MODE", "greedy-wrong")
    assert run_parity(workspace) == 1
    output = capsys.readouterr().out
    assert re.search(r"^GREEDY FAIL prompts=3 tokens=32 identical=0 diverged=3", output, re.M)
    assert re.search(r"^GREEDY DETAIL step=0 margin=", output, re.M)


def test_ppl_drift_fails(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_UINFER_MODE", "ppl-drift")
    assert run_parity(workspace) == 1
    output = capsys.readouterr().out
    assert re.search(r"^PPL FAIL uinfer=20\.4896 hf=20\.2867 rel=0\.01$", output, re.M)


def test_int8_ratio_fails(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_UINFER_MODE", "int8-bad")
    assert run_parity(workspace) == 1
    output = capsys.readouterr().out
    assert re.search(
        r"^INT8 FAIL ppl_f32=20\.2867 ppl_int8=21\.3011 ratio=1\.0500 top1_vs_f32=90\.00%$",
        output,
        re.M,
    )


def test_dump_hidden_clean_reports_no_jump(workspace, capsys):
    assert run_parity(workspace, checks="logits", extra=("--dump-hidden",)) == 0
    output = capsys.readouterr().out
    assert re.search(
        r"^HIDDEN REPORT prompt=prose layers=25 first_jump=none max_abs_diff=0$", output, re.M
    )


def test_dump_hidden_reports_first_jump(workspace, capsys, monkeypatch):
    monkeypatch.setenv("FAKE_UINFER_MODE", "hidden-jump")
    assert run_parity(workspace, checks="logits", extra=("--dump-hidden",)) == 0
    output = capsys.readouterr().out
    assert re.search(r"^HIDDEN REPORT prompt=prose layers=25 first_jump=12 ", output, re.M)
    assert re.search(r"^HIDDEN DETAIL prompt=prose layer=12 max_abs_diff=0\.5 ", output, re.M)


def test_multiple_backends_print_one_line_each(workspace, capsys):
    assert run_parity(workspace, checks="logits", backends="ref,neon") == 0
    output = capsys.readouterr().out
    assert re.search(r"^PARITY PASS backend=ref ", output, re.M)
    assert re.search(r"^PARITY PASS backend=neon ", output, re.M)


def test_auto_backends_query_info(workspace, capsys):
    assert run_parity(workspace, checks="logits", backends="auto") == 0
    output = capsys.readouterr().out
    for backend in ("ref", "neon", "accelerate"):
        assert re.search(rf"^PARITY PASS backend={backend} ", output, re.M)


def test_engine_error_fails(workspace, capsys, tmp_path):
    broken = tmp_path / "broken_engine"
    broken.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    broken.chmod(broken.stat().st_mode | stat.S_IXUSR)
    code = parity.main(
        [
            "--model",
            str(workspace.model),
            "--engine",
            str(broken),
            "--check",
            "logits",
        ]
    )
    assert code == 1
    assert re.search(r"^PARITY FAIL backend=ref dtype=f32 error=engine \(exit 3", capsys.readouterr().out, re.M)


def test_missing_engine_is_usage_error(workspace, capsys):
    assert (
        parity.main(
            [
                "--model",
                str(workspace.model),
                "--engine",
                str(workspace.root / "nope"),
                "--check",
                "logits",
            ]
        )
        == 2
    )


def test_unknown_check_is_rejected():
    with pytest.raises(SystemExit) as excinfo:
        parity.main(["--model", ".", "--engine", ".", "--check", "bogus"])
    assert excinfo.value.code == 2


def test_console_entry_point_is_wired(workspace):
    executable = shutil.which("uinfer-parity")
    if executable is None:
        pytest.skip("uinfer-parity console script is not on PATH")
    result = subprocess.run(
        [
            executable,
            "--model",
            str(workspace.model),
            "--engine",
            str(workspace.engine),
            "--check",
            "logits",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "PARITY PASS backend=ref" in result.stdout


def test_fake_dump_logits_without_all_writes_last_position(workspace, tmp_path):
    prompt = workspace.prompts[0]
    out = tmp_path / "one.npy"
    subprocess.run(
        [
            str(workspace.engine),
            "dump-logits",
            "--model",
            str(workspace.model),
            "--ids",
            ",".join(str(token) for token in prompt["ids"]),
            "--out",
            str(out),
        ],
        check=True,
    )
    assert np.load(out).shape == (1, VOCAB)


def test_greedy_margin_exception_allows_divergence():
    allowed = [
        {"identical": True, "step": None, "margin": None},
        {"identical": True, "step": None, "margin": None},
        {"identical": False, "step": 0, "margin": 1e-4},
    ]
    ok, lines = parity.evaluate_greedy(3, 32, allowed)
    assert ok
    assert lines[0].startswith("GREEDY PASS prompts=3 tokens=32 identical=2 allowed_divergence=1")
    disallowed = [
        {"identical": True, "step": None, "margin": None},
        {"identical": True, "step": None, "margin": None},
        {"identical": False, "step": 0, "margin": 1e-2},
    ]
    ok, lines = parity.evaluate_greedy(3, 32, disallowed)
    assert not ok
    assert lines[0].startswith("GREEDY FAIL prompts=3 tokens=32 identical=2 diverged=1")


def test_logits_report_math():
    hf = np.zeros((2, 4), dtype=np.float32)
    got = np.zeros((2, 4), dtype=np.float32)
    report = parity.logits_report(hf, got)
    assert report == {"max_abs_diff": 0.0, "mean_abs_diff": 0.0, "top1_pct": 100.0, "kl": 0.0}
    got[0, 0] = 0.5
    report = parity.logits_report(hf, got)
    assert report["max_abs_diff"] == pytest.approx(0.5)
    assert report["mean_abs_diff"] == pytest.approx(0.5 / 8)
    assert report["top1_pct"] == 100.0
    assert report["kl"] > 0.0
    with pytest.raises(parity.EngineError):
        parity.logits_report(hf, np.zeros((3, 4), dtype=np.float32))


def test_parse_ppl_output_accepts_json_and_text():
    parsed = parity.parse_ppl_output('{"ppl": 1.5, "n_scored": 10, "top1_vs_f32": 99.5}')
    assert parsed == {"ppl": 1.5, "n_scored": 10, "top1_vs_f32": 99.5}
    parsed = parity.parse_ppl_output("ppl=2.5 n_scored=20")
    assert parsed == {"ppl": 2.5, "n_scored": 20, "top1_vs_f32": None}
    with pytest.raises(parity.EngineError):
        parity.parse_ppl_output("nothing useful")
