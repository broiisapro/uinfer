"""``uinfer-parity --check hidden`` with a stand-in engine, and its reference script."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from uinfer_validate import hidden_ref, parity
from uinfer_validate.thresholds import HIDDEN_MAX_ABS

HIDDEN = 8

# Knows the reference: the first decoder answers ids with <prompt>.lm.npy, the
# second answers embeddings with <prompt>.tts.npy, but only for the right input.
ENGINE = '''
import json, os, sys
from pathlib import Path

import numpy as np

arguments = sys.argv[1:]
options = dict(zip(arguments[1::2], arguments[2::2]))
goldens = Path(GOLDENS)
prefix = options["--tensor-prefix"]
if arguments[0] != "dump-hidden" or options["--model"] != MODEL:
    sys.exit("unexpected command")
if os.environ.get("BREAK") == "exit":
    sys.exit("no such tensor prefix")
stage = "lm" if prefix == "model.language_model." else "tts"
if stage == "lm":
    ids = [int(token) for token in options["--ids"].split(",")]
    name = next(p["name"] for p in json.load(open(PROMPTS))["prompts"] if p["ids"] == ids)
else:
    given = np.load(options["--embeddings"])
    assert given.dtype == np.float32
    row = np.load(goldens / "text_type.npy")
    name = next(
        (path.name.split(".")[0] for path in goldens.glob("*.lm.npy")
         if np.load(path).shape == given.shape and np.nanmax(np.abs(np.load(path) + row - given)) < 0.01),
        None,
    )
    if name is None:
        sys.exit("the input is not the first result plus the type vector")
states = np.load(goldens / f"{name}.{stage}.npy")
if os.environ.get("BREAK", "").startswith(stage + ":"):
    _, change, position = os.environ["BREAK"].split(":")
    states[int(position), -1] += np.float32(change)
if os.environ.get("BREAK") == "shape":
    states = states[:-1]
np.save(options["--out"], states)
'''


@pytest.fixture()
def workspace(tmp_path, monkeypatch) -> SimpleNamespace:
    model = tmp_path / "models" / "VibeVoice-Realtime-0.5B"
    model.mkdir(parents=True)
    # As in the real folder: a model without golden logits.
    (model / "config.json").write_text("{}", encoding="utf-8")
    goldens = tmp_path / "models" / "goldens" / f"{model.name}@abc"
    goldens.mkdir(parents=True)
    rng = np.random.Generator(np.random.PCG64(3))
    prompts = json.loads(parity.PROMPTS_PATH.read_text(encoding="utf-8"))["prompts"]
    arrays = {"text_type.npy": rng.normal(size=HIDDEN)}
    for prompt in prompts:
        for stage in ("lm", "tts"):
            arrays[f"{prompt['name']}.{stage}.npy"] = rng.normal(size=(len(prompt["ids"]), HIDDEN))
    files = {}
    for name, array in arrays.items():
        np.save(goldens / name, array.astype(np.float32))
        digest = hashlib.sha256((goldens / name).read_bytes()).hexdigest()
        files[name] = {"shape": list(array.shape), "sha256": digest}
    summary = tmp_path / "hidden_summary.json"
    summary.write_text(json.dumps({"model": {"config_sha256": "abc"}, "files": files}), encoding="utf-8")
    monkeypatch.setattr(parity, "HIDDEN_SUMMARY_PATH", summary)

    script = tmp_path / "engine.py"
    script.write_text(
        f"GOLDENS = {str(goldens)!r}\nMODEL = {str(model)!r}\nPROMPTS = {str(parity.PROMPTS_PATH)!r}\n{ENGINE}",
        encoding="utf-8",
    )
    engine = tmp_path / "engine"
    engine.write_text(f"#!/bin/sh\nexec {sys.executable!r} {str(script)!r} \"$@\"\n", encoding="utf-8")
    engine.chmod(0o755)
    return SimpleNamespace(model=model, goldens=goldens, engine=engine, summary=summary)


def run(workspace, *extra: str) -> int:
    return parity.main(
        ["--model", str(workspace.model), "--engine", str(workspace.engine), "--check", "hidden", *extra]
    )


def test_hidden_passes(workspace, capsys):
    assert run(workspace) == 0
    assert capsys.readouterr().out.splitlines() == [
        "HIDDEN PASS max_abs_diff=0 backend=ref",
        "HIDDEN REPORT first_decoder_position_0=0 backend=ref (no limit)",
    ]


def test_every_backend_is_checked(workspace, capsys):
    assert run(workspace, "--backends", "ref,neon") == 0
    assert capsys.readouterr().out.splitlines() == [
        "HIDDEN PASS max_abs_diff=0 backend=ref",
        "HIDDEN REPORT first_decoder_position_0=0 backend=ref (no limit)",
        "HIDDEN PASS max_abs_diff=0 backend=neon",
        "HIDDEN REPORT first_decoder_position_0=0 backend=neon (no limit)",
    ]


# Everywhere but position 0 after the first decoder.
@pytest.mark.parametrize("where", [("lm", 1), ("lm", -1), ("tts", 0), ("tts", 1), ("tts", -1)])
@pytest.mark.parametrize(
    ("change", "status"),
    [(HIDDEN_MAX_ABS * 0.9, "PASS"), (HIDDEN_MAX_ABS * 1.1, "FAIL"), ("nan", "FAIL")],
)
def test_limit_holds_for_both_decoders(workspace, capsys, monkeypatch, where, change, status):
    stage, position = where
    monkeypatch.setenv("BREAK", f"{stage}:{change}:{position}")
    assert run(workspace) == (0 if status == "PASS" else 1)
    assert capsys.readouterr().out.startswith(f"HIDDEN {status} max_abs_diff=")


def test_position_0_of_the_first_decoder_is_printed_without_a_limit(workspace, capsys, monkeypatch):
    monkeypatch.setenv("BREAK", f"lm:{HIDDEN_MAX_ABS * 5}:0")
    assert run(workspace) == 0
    result, report = capsys.readouterr().out.splitlines()
    assert result == "HIDDEN PASS max_abs_diff=0 backend=ref"
    assert float(report.split("position_0=")[1].split()[0]) == pytest.approx(HIDDEN_MAX_ABS * 5, rel=0.01)


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_position_0_must_still_be_a_number(workspace, capsys, monkeypatch, value):
    monkeypatch.setenv("BREAK", f"lm:{value}:0")
    assert run(workspace) == 1
    assert capsys.readouterr().out.startswith("HIDDEN FAIL")


@pytest.mark.parametrize("broken", ["exit", "shape"])
def test_engine_problems_fail(workspace, capsys, monkeypatch, broken):
    monkeypatch.setenv("BREAK", broken)
    assert run(workspace) == 1
    assert capsys.readouterr().out.startswith("HIDDEN FAIL backend=ref error=engine (")


def test_changed_reference_fails(workspace, capsys):
    path = workspace.goldens / "prose.tts.npy"
    np.save(path, np.load(path) + np.float32(1e-6))
    assert run(workspace) == 1
    assert "prose.tts.npy" in capsys.readouterr().out


def test_missing_reference_fails(workspace, capsys):
    (workspace.goldens / "text_type.npy").unlink()
    assert run(workspace) == 1
    output = capsys.readouterr().out
    assert output.startswith("HIDDEN FAIL") and "hidden_ref.py" in output


def test_reference_refuses_random_language_model_weights():
    hidden_ref.refuse_random_weights(["model.acoustic_tokenizer.encoder.norm.weight"])
    for name in (
        "model.language_model.layers.3.mlp.up_proj.weight",
        "model.tts_language_model.norm.weight",
        "model.tts_input_types.weight",
    ):
        with pytest.raises(SystemExit, match="not in the checkpoint"):
            hidden_ref.refuse_random_weights(["model.acoustic_tokenizer.x", name])


def test_committed_summary_covers_both_decoders_and_is_the_pinned_model():
    summary = json.loads(hidden_ref.SUMMARY_PATH.read_text(encoding="utf-8"))
    prompts = json.loads(parity.PROMPTS_PATH.read_text(encoding="utf-8"))["prompts"]
    shapes = {name: record["shape"] for name, record in summary["files"].items()}
    expected = {f"{p['name']}.{stage}.npy": [len(p["ids"]), 896] for p in prompts for stage in ("lm", "tts")}
    assert shapes == {"text_type.npy": [896], **expected}
    pins = hidden_ref.read_lock()[hidden_ref.REPO]
    assert summary["model"]["weights_sha256"] == pins["model.safetensors"][1]
    assert summary["environment"]["vibevoice_commit"] == hidden_ref.PACKAGE_COMMIT
    assert hidden_ref.PACKAGE_COMMIT in Path(hidden_ref.__file__).read_text(encoding="utf-8").split("# ///")[1]
