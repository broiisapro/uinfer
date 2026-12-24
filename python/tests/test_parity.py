"""Parity harness tests against the fake engine (no C++, no real model).

The fake engine (``python/tests/fixtures/fake_uinfer.py``) serves the committed
HF summaries and synthetic golden arrays created per test in a unique temporary
directory, so every PASS and FAIL path runs hermetically.
"""

from __future__ import annotations

import hashlib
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
from uinfer_validate.thresholds import (
    BF16_MAX_ABS,
    BF16_TOP1_PCT,
    GPTQ_INT4_PPL_RATIO,
    INT8DOT_PPL_RATIO,
    METAL_MAX_ABS,
)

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


# A second stand-in in front of the shared one: it gives the int8-dot perplexity
# a chosen ratio and edits the dumped logits, both set from the environment.
EDITING_ENGINE = '''
import json, os, subprocess, sys

import numpy as np

arguments = sys.argv[1:]
options = dict(zip(arguments[1:], arguments[2:]))
quant = options.get("--quant")
if quant == "int8-dot" and arguments[0] == "ppl":
    ratio = os.environ.get("EDIT_DOT_RATIO", "1.01")
    if ratio == "error":
        sys.exit("int8-dot is not available")
    record = json.load(open(PPL_PATH))
    ppl = float(record["value"]) * float(ratio)
    print(json.dumps({"ppl": ppl, "n_scored": record["n_scored"]}))
    sys.exit(0)
if quant in ("int4", "int4-rtn") and arguments[0] == "ppl":
    # Like the engine: GPTQ weights come from a file, plain rounding from the folder.
    if options["--model"].endswith(".uinfer") != (quant == "int4"):
        sys.exit("wrong model for " + quant)
    ratio = os.environ.get("EDIT_GPTQ_RATIO" if quant == "int4" else "EDIT_RTN_RATIO")
    if ratio == "error":
        sys.exit(quant + " is not available")
    record = json.load(open(PPL_PATH))
    ppl = float(record["value"]) * float(ratio or (1.05 if quant == "int4" else 1.2))
    print(json.dumps({"ppl": ppl, "n_scored": record["n_scored"]}))
    sys.exit(0)
code = subprocess.run([sys.executable, FAKE, *arguments]).returncode
edit = os.environ.get("EDIT_LOGITS", "")
if code == 0 and arguments[0] == "dump-logits" and edit:
    quant_wanted, _, change = edit.partition(":")
    if quant == quant_wanted:
        logits = np.load(options["--out"])
        if change == "nan":
            # At the top-1 position, so the top-1 agreement stays perfect.
            logits[0, logits[0].argmax()] = np.nan
        else:
            logits = logits + np.float32(float(change))
        np.save(options["--out"], logits)
sys.exit(code)
'''


@pytest.fixture()
def editing(workspace):
    script = workspace.root / "editing_engine.py"
    script.write_text(
        f"FAKE = {str(FAKE)!r}\nPPL_PATH = {str(FIXTURES / 'hf_ppl.json')!r}\n{EDITING_ENGINE}",
        encoding="utf-8",
    )
    workspace.engine.write_text(
        f"#!/bin/sh\nexec {sys.executable!r} {str(script)!r} \"$@\"\n", encoding="utf-8"
    )
    return workspace


def test_int8dot_and_bf16_pass(editing, capsys):
    assert run_parity(editing, checks="int8-dot,bf16") == 0
    output = capsys.readouterr().out
    assert re.search(
        r"^INT8DOT PASS ratio=1\.0100 ppl_f32=20\.2867 ppl_int8dot=20\.4896$", output, re.M
    )
    assert re.search(r"^BF16 PASS max_abs_diff=0 top1=100\.00% backend=ref$", output, re.M)
    assert "PARITY" not in output


@pytest.mark.parametrize(
    ("ratio", "status"),
    [(INT8DOT_PPL_RATIO - 0.0005, "PASS"), (INT8DOT_PPL_RATIO + 0.0005, "FAIL"), ("nan", "FAIL")],
)
def test_int8dot_ratio_limit(editing, capsys, monkeypatch, ratio, status):
    monkeypatch.setenv("EDIT_DOT_RATIO", str(ratio))
    assert run_parity(editing, checks="int8-dot") == (0 if status == "PASS" else 1)
    assert re.search(rf"^INT8DOT {status} ratio=", capsys.readouterr().out, re.M)


def test_int8dot_engine_error_fails(editing, capsys, monkeypatch):
    monkeypatch.setenv("EDIT_DOT_RATIO", "error")
    assert run_parity(editing, checks="int8-dot") == 1
    assert re.search(
        r"^INT8DOT FAIL ratio=<error> ppl_f32=20\.2867 ppl_int8dot=<error> engine \(exit 1: ",
        capsys.readouterr().out,
        re.M,
    )


def test_int8dot_evaluation_edges():
    ok, lines = parity.evaluate_int8dot(1.0, INT8DOT_PPL_RATIO)
    assert ok and lines[0].startswith("INT8DOT PASS ratio=")
    for ppl_f32, ppl_dot in (
        (1.0, INT8DOT_PPL_RATIO + 1e-9),
        (0.0, 1.0),
        (float("inf"), 20.0),
        (float("nan"), 20.0),
        (20.0, float("nan")),
        (20.0, 0.0),
    ):
        ok, lines = parity.evaluate_int8dot(ppl_f32, ppl_dot)
        assert not ok and lines[0].startswith("INT8DOT FAIL ratio="), (ppl_f32, ppl_dot)


@pytest.mark.parametrize(
    ("change", "status"),
    [(str(BF16_MAX_ABS * 0.99), "PASS"), (str(BF16_MAX_ABS * 1.01), "FAIL"), ("nan", "FAIL")],
)
def test_bf16_logit_limit(editing, capsys, monkeypatch, change, status):
    monkeypatch.setenv("EDIT_LOGITS", f"bf16:{change}")
    assert run_parity(editing, checks="bf16") == (0 if status == "PASS" else 1)
    assert re.search(
        rf"^BF16 {status} max_abs_diff=\S+ top1=100\.00% backend=ref$",
        capsys.readouterr().out,
        re.M,
    )


def test_bf16_top1_limit():
    report = {"max_abs_diff": 0.0, "mean_abs_diff": 0.0, "top1_pct": BF16_TOP1_PCT, "kl": 0.0}
    ok, lines = parity.evaluate_bf16("ref", report)
    assert ok and lines == [f"BF16 PASS max_abs_diff=0 top1={BF16_TOP1_PCT:.2f}% backend=ref"]
    for top1 in (BF16_TOP1_PCT - 0.01, float("nan")):
        ok, lines = parity.evaluate_bf16("ref", {**report, "top1_pct": top1})
        assert not ok and lines[0].startswith("BF16 FAIL max_abs_diff=0 top1=")


def test_bf16_skips_backends_without_it(editing, capsys):
    assert run_parity(editing, checks="bf16", backends="accelerate,metal,sme,neon") == 0
    assert capsys.readouterr().out.splitlines() == [
        "BF16 PASS max_abs_diff=0 top1=100.00% backend=neon"
    ]
    for check, label in (("bf16", "BF16"), ("int8-dot", "INT8DOT")):
        assert run_parity(editing, checks=check, backends="accelerate,metal,sme") == 1
        assert capsys.readouterr().out.startswith(f"{label} FAIL no ")


def test_bf16_missing_golden_fails(editing, capsys):
    next(editing.goldens.glob("*/prose.npy")).unlink()
    assert run_parity(editing, checks="bf16") == 1
    assert re.search(r"^BF16 FAIL backend=ref error=", capsys.readouterr().out, re.M)


def test_bf16_without_goldens_fails(editing, capsys):
    shutil.rmtree(editing.goldens)
    assert run_parity(editing, checks="bf16") == 1
    assert "golden logits not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "status"),
    [(str(METAL_MAX_ABS * 0.99), "PASS"), (str(METAL_MAX_ABS * 1.01), "FAIL"), ("nan", "FAIL")],
)
def test_metal_uses_its_own_limit(editing, capsys, monkeypatch, change, status):
    monkeypatch.setenv("EDIT_LOGITS", f"f32:{change}")
    assert run_parity(editing, checks="logits", backends="metal") == (0 if status == "PASS" else 1)
    assert re.search(
        rf"^PARITY {status} backend=metal dtype=f32 max_abs_diff=", capsys.readouterr().out, re.M
    )


def test_other_backends_keep_the_f32_limit(editing, capsys, monkeypatch):
    monkeypatch.setenv("EDIT_LOGITS", f"f32:{METAL_MAX_ABS * 0.99}")
    assert run_parity(editing, checks="logits", backends="neon") == 1
    assert "PARITY FAIL backend=neon" in capsys.readouterr().out


def test_nan_logits_fail_f32_parity(editing, capsys, monkeypatch):
    monkeypatch.setenv("EDIT_LOGITS", "f32:nan")
    assert run_parity(editing, checks="logits") == 1
    assert re.search(
        r"^PARITY FAIL backend=ref dtype=f32 max_abs_diff=nan ", capsys.readouterr().out, re.M
    )


def test_int4_passes(editing, capsys):
    (editing.model / "model-int4.uinfer").write_text("stub", encoding="utf-8")
    assert run_parity(editing, checks="int4", backends="accelerate,metal,sme,ref") == 0
    assert capsys.readouterr().out.splitlines() == [
        "INT4 PASS gptq_ratio=1.0500 gptq_ppl=21.3011 rtn_ppl=24.3441"
    ]


def test_int4_reads_the_given_file(editing, capsys, tmp_path):
    other = tmp_path / "other.uinfer"
    assert run_parity(editing, checks="int4", extra=("--int4-model", str(other))) == 1
    output = capsys.readouterr().out
    assert output.startswith(f"INT4 FAIL no int4 model at {other}")
    assert "uinfer-gptq" in output
    other.write_text("stub", encoding="utf-8")
    assert run_parity(editing, checks="int4", extra=("--int4-model", str(other))) == 0


@pytest.mark.parametrize(
    ("gptq", "rtn", "status"),
    [
        (GPTQ_INT4_PPL_RATIO - 0.0005, 1.2, "PASS"),
        (GPTQ_INT4_PPL_RATIO + 0.0005, 1.2, "FAIL"),
        (1.05, 1.0501, "PASS"),
        (1.05, 1.05, "FAIL"),
        (1.05, 1.04, "FAIL"),
        ("nan", 1.2, "FAIL"),
        (1.05, "nan", "FAIL"),
        (1.05, "inf", "FAIL"),
    ],
)
def test_int4_limits(editing, capsys, monkeypatch, gptq, rtn, status):
    (editing.model / "model-int4.uinfer").write_text("stub", encoding="utf-8")
    monkeypatch.setenv("EDIT_GPTQ_RATIO", str(gptq))
    monkeypatch.setenv("EDIT_RTN_RATIO", str(rtn))
    assert run_parity(editing, checks="int4") == (0 if status == "PASS" else 1)
    assert re.search(
        rf"^INT4 {status} gptq_ratio=\S+ gptq_ppl=\S+ rtn_ppl=\S+$", capsys.readouterr().out, re.M
    )


@pytest.mark.parametrize("variable", ["EDIT_GPTQ_RATIO", "EDIT_RTN_RATIO"])
def test_int4_engine_error_fails(editing, capsys, monkeypatch, variable):
    (editing.model / "model-int4.uinfer").write_text("stub", encoding="utf-8")
    monkeypatch.setenv(variable, "error")
    assert run_parity(editing, checks="int4") == 1
    assert re.search(r"^INT4 FAIL .*engine \(exit 1: ", capsys.readouterr().out, re.M)


def test_int4_needs_a_backend_that_has_it(editing, capsys):
    assert run_parity(editing, checks="int4", backends="accelerate,metal,sme") == 1
    assert capsys.readouterr().out.startswith("INT4 FAIL no ")


def add_other_model(workspace, monkeypatch) -> Path:
    """A second model with goldens and a summary of its own; returns their folder."""
    other = workspace.root / "model" / "Qwen2.5-1.5B-Instruct"
    other.mkdir()
    (other / "config.json").write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(b"{}").hexdigest()
    (first,) = workspace.goldens.iterdir()
    goldens = workspace.goldens / f"{other.name}@{digest}"
    shutil.copytree(first, goldens)
    summary = json.loads((FIXTURES / "goldens_summary.json").read_text(encoding="utf-8"))
    summary["model"]["config_sha256"] = digest
    (goldens / "goldens_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    # Its goldens only: finding the first model's would be a wrong comparison.
    shutil.rmtree(first)
    workspace.model = other
    return goldens


def test_another_model_uses_its_own_goldens_and_summary(workspace, capsys, monkeypatch):
    goldens = add_other_model(workspace, monkeypatch)
    assert run_parity(workspace, checks="logits,greedy") == 0
    assert re.search(r"^GREEDY PASS prompts=3 tokens=32 identical=3$", capsys.readouterr().out, re.M)

    path = goldens / "goldens_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    for prompt in summary["prompts"]:
        prompt["greedy32"][0] += 1
        prompt["greedy_top2_margin"][0] = 1.0
    path.write_text(json.dumps(summary), encoding="utf-8")
    assert run_parity(workspace, checks="greedy") == 1


def test_another_model_without_a_summary_is_refused(workspace, capsys, monkeypatch):
    goldens = add_other_model(workspace, monkeypatch)
    (goldens / "goldens_summary.json").unlink()
    assert run_parity(workspace, checks="greedy") == 1
    assert "golden_logits.py" in capsys.readouterr().err


def test_another_model_has_no_perplexity_reference(workspace, capsys, monkeypatch):
    add_other_model(workspace, monkeypatch)
    assert run_parity(workspace, checks="logits,ppl") == 2
    assert "ppl" in capsys.readouterr().err


def fake_engine(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\nimport sys\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.mark.parametrize(
    "check,line",
    [
        ("logits", "PARITY FAIL backend=ref dtype=f32 error=engine"),
        ("greedy", "GREEDY FAIL prompts=3 tokens=32 error=engine"),
        ("ppl", "PPL FAIL uinfer=<error>"),
        ("int8", "INT8 FAIL f32 ppl unavailable"),
        ("int8-dot", "INT8DOT FAIL f32 ppl unavailable"),
        ("bf16", "BF16 FAIL backend=ref error=engine"),
    ],
)
@pytest.mark.parametrize("body", ["sys.exit(3)", "print('no numbers here')"])
def test_every_check_fails_when_the_engine_is_broken(workspace, capsys, check, line, body):
    workspace.engine = fake_engine(workspace.root / "broken", body)
    assert run_parity(workspace, checks=check) == 1
    output = capsys.readouterr().out
    # Without an output file the logits checks report the output, not the engine.
    assert line in output.replace("error=output", "error=engine")
    assert "PASS" not in output


def test_int8_run_that_breaks_after_f32_fails(workspace, capsys):
    body = """
if "int8" in sys.argv:
    sys.exit("out of memory")
print('{"ppl": 20.2867, "n_scored": 8176}')
"""
    workspace.engine = fake_engine(workspace.root / "half", body)
    assert run_parity(workspace, checks="int8") == 1
    assert "INT8 FAIL ppl_f32=20.2867 ppl_int8=<error> ratio=<error> engine (exit 1: out of memory)" in capsys.readouterr().out


def test_ppl_over_the_wrong_number_of_tokens_fails():
    reference = {"value": 20.0, "n_scored": 8176}
    assert parity.evaluate_ppl(20.0, 8176, reference)[0]
    ok, lines = parity.evaluate_ppl(20.0, 8175, reference)
    assert not ok
    assert lines[0].startswith("PPL FAIL")
    assert lines[1] == "PPL DETAIL n_scored=8175 expected=8176"


@pytest.mark.parametrize(
    "ppl_f32,ppl_int8",
    [(20.0, 0.0), (20.0, -1.0), (float("inf"), 20.0), (0.0, 20.0), (20.0, float("nan")), (float("nan"), 20.0)],
)
def test_int8_needs_real_perplexities(ppl_f32, ppl_int8):
    ok, lines = parity.evaluate_int8(ppl_f32, ppl_int8, 100.0)
    assert not ok
    assert lines[0].startswith("INT8 FAIL")


def test_int8_without_top1_fails():
    ok, lines = parity.evaluate_int8(20.0, 20.0, None)
    assert not ok
    assert "no top1_vs_f32" in lines[1]


def test_int8_needs_a_backend_that_can_run_it(workspace, capsys):
    assert run_parity(workspace, checks="int8", backends="accelerate") == 1
    assert capsys.readouterr().out.startswith("INT8 FAIL no int8-capable backend")


@pytest.mark.parametrize("backends", [",", "", "auto"])
def test_no_backend_is_an_error(workspace, capsys, backends):
    workspace.engine = fake_engine(workspace.root / "none", """print('{"backends": []}')""")
    assert run_parity(workspace, checks="logits", backends=backends) == 2
    assert "no backend" in capsys.readouterr().err


def test_engine_that_hangs_or_cannot_start_is_an_engine_error(tmp_path):
    slow = fake_engine(tmp_path / "slow", "import time; time.sleep(30)")
    with pytest.raises(parity.EngineError, match="timed out after"):
        parity.run_engine(slow, [], timeout=0.2)
    text = tmp_path / "text"
    text.write_text("not a program", encoding="utf-8")
    with pytest.raises(parity.EngineError, match="cannot run"):
        parity.run_engine(text, [])


def test_arrays_of_another_shape_are_refused():
    with pytest.raises(parity.EngineError, match="hidden shape"):
        parity.hidden_report(np.zeros((2, 3, 4)), np.zeros((2, 3, 5)))
    with pytest.raises(parity.EngineError, match="logits shape"):
        parity.logits_report(np.zeros((3, 4)), np.zeros((1, 4)))
