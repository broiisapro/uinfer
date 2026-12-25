"""Correctness harness ``uinfer-parity`` (FR-1.17–1.19, FR-1.21, FR-2.1, FR-2.3, FR-3.4).

The harness drives the engine **only through its CLI contract** and
compares against the committed HF fp32 goldens. The contract below is fixed by
this module; the engine implements it in Epic 2 and every harness test runs
against a fake engine that implements the same contract.

Engine CLI contract
-------------------

::

    uinfer dump-logits --model DIR --ids 1,2,3 --out f.npy
                       [--backend B] [--quant f32|int8|int8-dot|bf16] [--threads K]
                       [--all] [--hidden DIR]

Writes ``f.npy`` in NumPy ``.npy`` format: float32, shape ``[n_positions,
vocab]`` with ``--all`` and ``[1, vocab]`` (the final position only) without it.
``--ids`` is a comma-separated list of token ids. With ``--hidden DIR`` the
engine additionally writes ``DIR/hidden_<layer>.npy`` for every layer,
float32 ``[n_positions, hidden]``, layer 0 = embedding output, the last layer =
post-final-norm hidden state (matching HF ``output_hidden_states``). Exit 0 on
success, non-zero on any error.

::

    uinfer ppl --model DIR --file F --ctx 512 --stride 512
               [--backend B] [--quant f32|int8|int8-dot|int4|int4-rtn] [--json]

Non-overlapping ``ctx``-token windows advanced by ``stride``; the first token
of each window is context-only and not scored; natural log, ``exp(mean NLL)``.
Prints ``ppl=<x> n_scored=<n>`` on stdout, or with ``--json`` a single JSON
object ``{"ppl": <x>, "n_scored": <n>}``. With ``--quant int8 --json`` the
object also carries ``"top1_vs_f32": <percent>``, the teacher-forced top-1
agreement with the engine's own f32 run over all scored positions (the excerpt
is far too large to dump logits for, so the engine computes this).

::

    uinfer run --model DIR --ids 1,2,3 --temp 0 -n N --print-ids
               [--backend B] [--threads K]

Greedy continuation of the given ids (``--temp 0``); with ``--print-ids``
prints exactly the N generated ids, comma-separated, on stdout.

::

    uinfer info --json

Prints one JSON object ``{"backends": ["ref", ...], "version": "..."}``.

::

    uinfer dump-hidden --model DIR --tensor-prefix P (--ids 1,2,3 | --embeddings in.npy)
                       --out f.npy [--backend B] [--threads K]

Runs the decoder whose tensors start with ``P`` on token ids, or on float32
``[n_positions, hidden]`` vectors in place of the embedding lookup, and writes
the float32 ``[n_positions, hidden]`` states after its last layer and final norm.

Harness usage
-------------

::

    uinfer-parity --model DIR --engine PATH
                  --check logits,greedy,ppl,int8,int8-dot,bf16,int4,hidden
                  [--backends ref,neon,accelerate,metal,sme] [--dump-hidden]
                  [--threads K] [--goldens-dir DIR] [--int4-model FILE]

``--check`` defaults to ``logits,greedy,ppl``. The logits check runs for every
requested backend and prints, per backend::

    PARITY PASS backend=<b> dtype=f32 max_abs_diff=<x> top1=100.00%
    PARITY DETAIL backend=<b> mean_abs_diff=<x> kl_hf_uinfer=<x>

or the same lines with ``FAIL``. The committed summary is of Qwen2.5-0.5B; any
other model, told apart by its ``config.json``, is compared with the summary that
``golden_logits.py`` left next to its goldens, and has no ppl check. The ``metal`` backend is held to
``METAL_MAX_ABS``, every other backend to ``PARITY_MAX_ABS_F32``. A NaN logit
always fails. Greedy, PPL and INT8 run on the first
requested backend (INT8 skips ``accelerate``, which has no int8 path) and
print::

    GREEDY PASS prompts=3 tokens=32 identical=3
    PPL PASS uinfer=<x> hf=<y> rel=<z>
    INT8 PASS ppl_f32=<a> ppl_int8=<b> ratio=<r> top1_vs_f32=<p>%

INT8DOT runs on the first requested backend that has the path and compares the
``--quant int8-dot`` perplexity with f32. BF16 compares ``--quant bf16`` logits
with the same fp32 goldens as f32, once per requested backend that has the path.
``accelerate``, ``metal`` and ``sme`` have neither. They print, or ``FAIL``::

    INT8DOT PASS ratio=<r> ppl_f32=<a> ppl_int8dot=<b>
    BF16 PASS max_abs_diff=<x> top1=<y>% backend=<b>

INT4 runs on the same backend as INT8DOT. It compares two int4 perplexities:
the GPTQ weights of ``--int4-model`` (default ``model-int4.uinfer`` in the model
directory, written by ``uinfer-gptq``) and ``--quant int4-rtn``, the same
checkpoint with plain rounding. GPTQ must stay within ``GPTQ_INT4_PPL_RATIO``
of f32 and be better than plain rounding::

    INT4 PASS gptq_ratio=<r> gptq_ppl=<a> rtn_ppl=<b>

HIDDEN is for VibeVoice-Realtime and compares with ``hidden_ref.py``. Its
language model is two decoders in a row: the first runs on the prompt's ids, the
second on the first one's states plus the type vector. For every requested
backend the final states must stay within ``HIDDEN_MAX_ABS``, and so must the
first decoder's at every position except 0. A few values there reach 1,700, where
the float32 reference itself is 0.0015 away from a float64 run, so that
difference is printed without a limit; it only has to be a finite number::

    HIDDEN PASS max_abs_diff=<x> backend=<b>
    HIDDEN REPORT first_decoder_position_0=<y> backend=<b> (no limit)

A greedy divergence is allowed only at a step whose HF top-2 margin is below
``thresholds.GREEDY_MARGIN_EXCEPTION``; allowed divergences are reported on the
PASS line (``identical=<i> allowed_divergence=<a>``) and any other divergence
fails. ``--dump-hidden`` compares per-layer hidden states against
``<name>.hidden.npy``, prints one ``HIDDEN REPORT`` line per prompt (layer
count, per-layer max |Δ|, and the first layer whose max |Δ| jumps by more than
10x over the previous layer and above 1e-5), and is diagnostic only.

Every numeric gate comes from ``python/uinfer_validate/thresholds.py``. The
exit code is 0 only if every requested check passed for every requested
backend; 1 on a failed check or engine error; 2 on a usage error. All engine
output is captured; nothing is written outside a private temporary directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from uinfer_validate.thresholds import (
    BF16_MAX_ABS,
    BF16_TOP1_PCT,
    GPTQ_INT4_PPL_RATIO,
    GREEDY_MARGIN_EXCEPTION,
    HIDDEN_MAX_ABS,
    INT8_PPL_RATIO,
    INT8_TOP1_VS_F32_PCT,
    INT8DOT_PPL_RATIO,
    METAL_MAX_ABS,
    PARITY_MAX_ABS_F32,
    PARITY_TOP1_PCT,
    PPL_REL,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "qwen-parity"
PROMPTS_PATH = FIXTURES / "prompts.json"
SUMMARY_PATH = FIXTURES / "goldens_summary.json"
PPL_PATH = FIXTURES / "hf_ppl.json"
HIDDEN_SUMMARY_PATH = REPO_ROOT / "tests" / "fixtures" / "qwen-parity" / "vibevoice_hidden_summary.json"
EXCERPT_PATH = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"

CHECKS = ("logits", "greedy", "ppl", "int8", "int8-dot", "bf16", "int4", "hidden")
# The two decoders of VibeVoice-Realtime's language model, in running order.
HIDDEN_PREFIXES = (("lm", "model.language_model."), ("tts", "model.tts_language_model."))
# Backends without the int8-dot, bf16 and int4 paths.
NO_DOT_BF16_INT4 = ("accelerate", "metal", "sme")
INT4_MODEL_NAME = "model-int4.uinfer"
DEFAULT_CHECKS = "logits,greedy,ppl"
DEFAULT_BACKENDS = "ref"
GREEDY_TOKENS = 32
HIDDEN_JUMP_FACTOR = 10.0
HIDDEN_JUMP_MIN = 1e-5
ENGINE_TIMEOUT_S = 3600.0


def _fmt(value: float) -> str:
    return f"{value:.6g}"


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_check_list(value: str) -> list[str]:
    checks = parse_csv_list(value)
    unknown = [check for check in checks if check not in CHECKS]
    if unknown or not checks:
        raise argparse.ArgumentTypeError(
            f"unknown check(s) {unknown or value!r}; valid: {','.join(CHECKS)}"
        )
    return checks


class EngineError(RuntimeError):
    """A non-zero exit or malformed output from the engine."""


def run_engine(engine: Path, arguments: list[str], timeout: float = ENGINE_TIMEOUT_S) -> str:
    """Run the engine and return stdout, raising EngineError on any failure."""
    command = [str(engine), *arguments]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except OSError as error:
        raise EngineError(f"cannot run {engine}: {error}") from error
    except subprocess.TimeoutExpired as error:
        raise EngineError(f"{' '.join(command)} timed out after {timeout:.0f}s") from error
    if result.returncode != 0:
        stderr = result.stderr.strip().splitlines()
        tail = stderr[-1] if stderr else ""
        raise EngineError(f"exit {result.returncode}: {tail}")
    return result.stdout


def goldens_dir(model: Path, summary: dict, override: Path | None = None) -> Path:
    if override is not None:
        return override
    config_sha = summary["model"]["config_sha256"]
    return model.parent / "goldens" / f"{model.name}@{config_sha}"


def load_summary(model: Path, override: Path | None = None) -> tuple[dict, bool]:
    """The golden summary of a model, and whether it is the committed one.

    ``golden_logits.py`` keeps the summary of any other model next to its goldens.
    """
    committed = load_json(SUMMARY_PATH)
    config = model / "config.json"
    if not config.is_file():
        return committed, True
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    if digest == committed["model"]["config_sha256"]:
        return committed, True
    path = goldens_dir(model, {"model": {"config_sha256": digest}}, override) / SUMMARY_PATH.name
    if not path.is_file():
        raise EngineError(f"no goldens for {model.name}: {path} is missing; run golden_logits.py first")
    return load_json(path), False


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ids(text: str) -> list[int]:
    tokens = [token.strip() for token in text.replace("\n", ",").split(",") if token.strip()]
    try:
        return [int(token) for token in tokens]
    except ValueError as error:
        raise EngineError(f"cannot parse generated ids from {text!r}") from error


def log_softmax(logits: np.ndarray) -> np.ndarray:
    values = logits.astype(np.float64)
    shifted = values - values.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def logits_report(hf: np.ndarray, got: np.ndarray) -> dict:
    """max/mean |Δ|, top-1 agreement and mean KL(HF‖uinfer) over positions."""
    if hf.shape != got.shape:
        raise EngineError(f"logits shape {got.shape} != golden {hf.shape}")
    difference = np.abs(hf.astype(np.float64) - got.astype(np.float64))
    top1 = float((hf.argmax(axis=-1) == got.argmax(axis=-1)).mean() * 100.0)
    hf_log_probs = log_softmax(hf)
    got_log_probs = log_softmax(got)
    kl = float(
        np.mean(np.sum(np.exp(hf_log_probs) * (hf_log_probs - got_log_probs), axis=-1))
    )
    return {
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "top1_pct": top1,
        "kl": kl,
    }


def evaluate_logits(backend: str, report: dict) -> tuple[bool, list[str]]:
    max_abs = METAL_MAX_ABS if backend == "metal" else PARITY_MAX_ABS_F32
    ok = (
        report["max_abs_diff"] <= max_abs
        and report["top1_pct"] >= PARITY_TOP1_PCT
    )
    status = "PASS" if ok else "FAIL"
    lines = [
        f"PARITY {status} backend={backend} dtype=f32 "
        f"max_abs_diff={_fmt(report['max_abs_diff'])} top1={report['top1_pct']:.2f}%",
        f"PARITY DETAIL backend={backend} "
        f"mean_abs_diff={_fmt(report['mean_abs_diff'])} kl_hf_uinfer={_fmt(report['kl'])}",
    ]
    return ok, lines


def evaluate_bf16(backend: str, report: dict) -> tuple[bool, list[str]]:
    ok = report["max_abs_diff"] <= BF16_MAX_ABS and report["top1_pct"] >= BF16_TOP1_PCT
    status = "PASS" if ok else "FAIL"
    return ok, [
        f"BF16 {status} max_abs_diff={_fmt(report['max_abs_diff'])} "
        f"top1={report['top1_pct']:.2f}% backend={backend}"
    ]


def greedy_report(golden_ids: list[int], margins: list[float], got_ids: list[int]) -> dict:
    if got_ids == golden_ids:
        return {"identical": True, "step": None, "margin": None}
    step = next(
        (
            index
            for index, (golden, got) in enumerate(zip(golden_ids, got_ids))
            if golden != got
        ),
        min(len(golden_ids), len(got_ids)),
    )
    margin = margins[step] if step < len(margins) else None
    return {"identical": False, "step": step, "margin": margin}


def evaluate_greedy(prompts: int, tokens: int, reports: list[dict]) -> tuple[bool, list[str]]:
    identical = sum(1 for report in reports if report["identical"])
    diverged = [report for report in reports if not report["identical"]]
    failures = [
        report
        for report in diverged
        if report["margin"] is None or report["margin"] >= GREEDY_MARGIN_EXCEPTION
    ]
    lines = []
    if failures:
        first = failures[0]
        lines.append(
            f"GREEDY FAIL prompts={prompts} tokens={tokens} identical={identical} "
            f"diverged={len(diverged)} margin_at_divergence={_fmt(first['margin'] or 0.0)}"
        )
        for report in failures:
            lines.append(
                f"GREEDY DETAIL step={report['step']} margin={_fmt(report['margin'] or 0.0)} "
                f"(>= {_fmt(GREEDY_MARGIN_EXCEPTION)})"
            )
        return False, lines
    if diverged:
        margins = ",".join(_fmt(report["margin"]) for report in diverged)
        lines.append(
            f"GREEDY PASS prompts={prompts} tokens={tokens} identical={identical} "
            f"allowed_divergence={len(diverged)} margins={margins}"
        )
        return True, lines
    lines.append(f"GREEDY PASS prompts={prompts} tokens={tokens} identical={identical}")
    return True, lines


def parse_ppl_output(stdout: str) -> dict:
    """Parse ``--json`` or the plain ``ppl=<x> n_scored=<n>`` line."""
    text = stdout.strip()
    try:
        data = json.loads(text.splitlines()[-1]) if text else None
        if isinstance(data, dict) and "ppl" in data and "n_scored" in data:
            return {
                "ppl": float(data["ppl"]),
                "n_scored": int(data["n_scored"]),
                "top1_vs_f32": float(data["top1_vs_f32"]) if "top1_vs_f32" in data else None,
            }
    except (json.JSONDecodeError, ValueError):
        pass
    match = re.search(r"ppl=([-\d.eE+]+)\s+n_scored=(\d+)", text)
    if not match:
        raise EngineError(f"cannot parse ppl output from {text!r}")
    return {"ppl": float(match.group(1)), "n_scored": int(match.group(2)), "top1_vs_f32": None}


def evaluate_ppl(uinfer_ppl: float, n_scored: int, hf_record: dict) -> tuple[bool, list[str]]:
    hf_ppl = float(hf_record["value"])
    rel = abs(uinfer_ppl - hf_ppl) / hf_ppl
    ok = rel <= PPL_REL and n_scored == int(hf_record["n_scored"])
    status = "PASS" if ok else "FAIL"
    lines = [f"PPL {status} uinfer={_fmt(uinfer_ppl)} hf={_fmt(hf_ppl)} rel={_fmt(rel)}"]
    if n_scored != int(hf_record["n_scored"]):
        lines.append(f"PPL DETAIL n_scored={n_scored} expected={hf_record['n_scored']}")
    return ok, lines


def ppl_ratio(ppl_f32: float, ppl: float) -> float:
    """``ppl / ppl_f32``, or NaN unless both are possible perplexities.

    A perplexity is finite and positive; anything else must not produce a small
    ratio that passes.
    """
    valid = all(math.isfinite(value) and value > 0 for value in (ppl_f32, ppl))
    return ppl / ppl_f32 if valid else math.nan


def evaluate_int8(ppl_f32: float, ppl_int8: float, top1_vs_f32: float | None) -> tuple[bool, list[str]]:
    ratio = ppl_ratio(ppl_f32, ppl_int8)
    ok = ratio <= INT8_PPL_RATIO and top1_vs_f32 is not None and top1_vs_f32 >= INT8_TOP1_VS_F32_PCT
    status = "PASS" if ok else "FAIL"
    lines = [
        f"INT8 {status} ppl_f32={_fmt(ppl_f32)} ppl_int8={_fmt(ppl_int8)} "
        f"ratio={ratio:.4f} top1_vs_f32={(top1_vs_f32 or 0.0):.2f}%"
    ]
    if top1_vs_f32 is None:
        lines.append("INT8 DETAIL the int8 ppl JSON has no top1_vs_f32 field")
    return ok, lines


def evaluate_int8dot(ppl_f32: float, ppl_dot: float) -> tuple[bool, list[str]]:
    ratio = ppl_ratio(ppl_f32, ppl_dot)
    ok = ratio <= INT8DOT_PPL_RATIO
    status = "PASS" if ok else "FAIL"
    return ok, [
        f"INT8DOT {status} ratio={ratio:.4f} ppl_f32={_fmt(ppl_f32)} ppl_int8dot={_fmt(ppl_dot)}"
    ]


def evaluate_int4(ppl_f32: float, ppl_gptq: float, ppl_rtn: float) -> tuple[bool, list[str]]:
    ratio = ppl_ratio(ppl_f32, ppl_gptq)
    ok = ratio <= GPTQ_INT4_PPL_RATIO and ppl_ratio(ppl_rtn, ppl_gptq) < 1
    status = "PASS" if ok else "FAIL"
    return ok, [
        f"INT4 {status} gptq_ratio={ratio:.4f} gptq_ppl={_fmt(ppl_gptq)} rtn_ppl={_fmt(ppl_rtn)}"
    ]


def hidden_report(golden: np.ndarray, got: np.ndarray) -> tuple[list[float], int | None]:
    if golden.shape != got.shape:
        raise EngineError(f"hidden shape {got.shape} != golden {golden.shape}")
    diffs = [
        float(np.abs(golden[layer].astype(np.float64) - got[layer].astype(np.float64)).max())
        for layer in range(golden.shape[0])
    ]
    jump = None
    for layer in range(1, len(diffs)):
        previous = max(diffs[layer - 1], 1e-12)
        if diffs[layer] > HIDDEN_JUMP_MIN and diffs[layer] > HIDDEN_JUMP_FACTOR * previous:
            jump = layer
            break
    return diffs, jump


def hidden_lines(prompt_name: str, diffs: list[float], jump: int | None) -> list[str]:
    worst = max(diffs) if diffs else 0.0
    jump_text = "none" if jump is None else str(jump)
    lines = [
        f"HIDDEN REPORT prompt={prompt_name} layers={len(diffs)} "
        f"first_jump={jump_text} max_abs_diff={_fmt(worst)}"
    ]
    if jump is not None:
        lines.append(
            f"HIDDEN DETAIL prompt={prompt_name} layer={jump} "
            f"max_abs_diff={_fmt(diffs[jump])} previous={_fmt(diffs[jump - 1])}"
        )
    return lines


def resolve_backends(engine: Path, requested: list[str]) -> list[str]:
    if requested == ["auto"]:
        data = json.loads(run_engine(engine, ["info", "--json"]))
        return list(data["backends"])
    return requested


def check_logits(
    engine: Path,
    model: Path,
    threads: int,
    prompts: list[dict],
    backends: list[str],
    dest: Path,
    want_hidden: bool,
    quant: str = "f32",
) -> tuple[bool, list[str]]:
    """Compare ``--quant f32`` or ``bf16`` logits with the goldens, per backend."""
    bf16 = quant == "bf16"
    error_prefix = "BF16 FAIL backend={}" if bf16 else "PARITY FAIL backend={} dtype=f32"
    ok = True
    lines: list[str] = []
    for backend in backends:
        worst = {"max_abs_diff": 0.0, "mean_abs_diff": 0.0, "top1_pct": 100.0, "kl": 0.0}
        backend_ok = True
        for prompt in prompts:
            with tempfile.TemporaryDirectory(prefix="uinfer-parity-") as tmp:
                out = Path(tmp) / "logits.npy"
                arguments = [
                    "dump-logits",
                    "--model",
                    str(model),
                    "--ids",
                    ",".join(str(token) for token in prompt["ids"]),
                    "--out",
                    str(out),
                    "--backend",
                    backend,
                    "--quant",
                    quant,
                    "--threads",
                    str(threads),
                    "--all",
                ]
                if want_hidden:
                    hidden_dir = Path(tmp) / "hidden"
                    arguments += ["--hidden", str(hidden_dir)]
                try:
                    run_engine(engine, arguments)
                    golden = np.load(dest / f"{prompt['name']}.npy")
                    got = np.load(out)
                    report = logits_report(golden, got)
                except EngineError as error:
                    lines.append(f"{error_prefix.format(backend)} error=engine ({error})")
                    backend_ok = False
                    continue
                except (OSError, ValueError) as error:
                    lines.append(f"{error_prefix.format(backend)} error=output ({error})")
                    backend_ok = False
                    continue
                # max() and min() can drop a NaN; numpy keeps it, so it fails.
                for key, worse in (
                    ("max_abs_diff", np.maximum),
                    ("mean_abs_diff", np.maximum),
                    ("top1_pct", np.minimum),
                    ("kl", np.maximum),
                ):
                    worst[key] = float(worse(worst[key], report[key]))
                if want_hidden:
                    lines += hidden_for_prompt(prompt["name"], dest, hidden_dir)
        if backend_ok:
            evaluate = evaluate_bf16 if bf16 else evaluate_logits
            evaluated_ok, backend_lines = evaluate(backend, worst)
            lines += backend_lines
            backend_ok = evaluated_ok
        ok = ok and backend_ok
    return ok, lines


def hidden_for_prompt(name: str, dest: Path, hidden_dir: Path) -> list[str]:
    golden_path = dest / f"{name}.hidden.npy"
    if not golden_path.is_file():
        return [f"HIDDEN REPORT prompt={name} error=missing golden {golden_path.name}"]
    golden = np.load(golden_path)
    layers = []
    for layer in range(golden.shape[0]):
        layer_path = hidden_dir / f"hidden_{layer:02d}.npy"
        if not layer_path.is_file():
            return [f"HIDDEN REPORT prompt={name} error=missing {layer_path.name} from the engine"]
        layers.append(np.load(layer_path))
    got = np.stack(layers)
    diffs, jump = hidden_report(golden, got)
    return hidden_lines(name, diffs, jump)


def check_greedy(
    engine: Path, model: Path, prompts: list[dict], backend: str, summary: dict
) -> tuple[bool, list[str]]:
    by_name = {prompt["name"]: prompt for prompt in summary["prompts"]}
    reports = []
    lines: list[str] = []
    for prompt in prompts:
        expected = by_name[prompt["name"]]
        try:
            stdout = run_engine(
                engine,
                [
                    "run",
                    "--model",
                    str(model),
                    "--ids",
                    ",".join(str(token) for token in prompt["ids"]),
                    "--temp",
                    "0",
                    "-n",
                    str(GREEDY_TOKENS),
                    "--print-ids",
                    "--backend",
                    backend,
                ],
            )
            got_ids = load_ids(stdout)
        except EngineError as error:
            lines.append(f"GREEDY FAIL prompts={len(prompts)} tokens={GREEDY_TOKENS} error=engine ({error})")
            return False, lines
        reports.append(greedy_report(expected["greedy32"], expected["greedy_top2_margin"], got_ids))
    return evaluate_greedy(len(prompts), GREEDY_TOKENS, reports)


def ppl_arguments(model: Path, backend: str, quant: str) -> list[str]:
    return [
        "ppl",
        "--model",
        str(model),
        "--file",
        str(EXCERPT_PATH),
        "--ctx",
        "512",
        "--stride",
        "512",
        "--backend",
        backend,
        "--quant",
        quant,
        "--json",
    ]


def check_ppl(engine: Path, model: Path, backend: str) -> tuple[bool, list[str], dict]:
    hf_record = load_json(PPL_PATH)
    try:
        stdout = run_engine(engine, ppl_arguments(model, backend, "f32"))
        parsed = parse_ppl_output(stdout)
    except EngineError as error:
        return (
            False,
            [
                f"PPL FAIL uinfer=<error> hf={_fmt(hf_record['value'])} rel=<error>",
                f"PPL DETAIL engine ({error})",
            ],
            {},
        )
    ok, lines = evaluate_ppl(parsed["ppl"], parsed["n_scored"], hf_record)
    return ok, lines, parsed


def check_int8(
    engine: Path, model: Path, backends: list[str], ppl_f32: float | None
) -> tuple[bool, list[str]]:
    backend = next((name for name in backends if name != "accelerate"), None)
    if backend is None:
        return False, ["INT8 FAIL no int8-capable backend requested (accelerate has no int8 path)"]
    if ppl_f32 is None:
        _, lines, parsed = check_ppl(engine, model, backend)
        if not parsed:
            detail = lines[0] if lines else "no output"
            return False, [f"INT8 FAIL f32 ppl unavailable", f"INT8 DETAIL {detail}"]
        ppl_f32 = parsed["ppl"]
    try:
        stdout = run_engine(engine, ppl_arguments(model, backend, "int8"))
        parsed = parse_ppl_output(stdout)
    except EngineError as error:
        return False, [f"INT8 FAIL ppl_f32={_fmt(ppl_f32)} ppl_int8=<error> ratio=<error> engine ({error})"]
    return evaluate_int8(ppl_f32, parsed["ppl"], parsed["top1_vs_f32"])


def check_bf16(
    engine: Path,
    model: Path,
    threads: int,
    prompts: list[dict],
    backends: list[str],
    dest: Path,
) -> tuple[bool, list[str]]:
    capable = [name for name in backends if name not in NO_DOT_BF16_INT4]
    if not capable:
        return False, [f"BF16 FAIL no bf16-capable backend requested (not {', '.join(NO_DOT_BF16_INT4)})"]
    return check_logits(engine, model, threads, prompts, capable, dest, False, quant="bf16")


def check_int8dot(
    engine: Path, model: Path, backends: list[str], ppl_f32: float | None
) -> tuple[bool, list[str]]:
    backend = next((name for name in backends if name not in NO_DOT_BF16_INT4), None)
    if backend is None:
        return False, [
            f"INT8DOT FAIL no int8-dot-capable backend requested (not {', '.join(NO_DOT_BF16_INT4)})"
        ]
    if ppl_f32 is None:
        _, lines, parsed = check_ppl(engine, model, backend)
        if not parsed:
            return False, ["INT8DOT FAIL f32 ppl unavailable", f"INT8DOT DETAIL {lines[-1]}"]
        ppl_f32 = parsed["ppl"]
    try:
        parsed = parse_ppl_output(run_engine(engine, ppl_arguments(model, backend, "int8-dot")))
    except EngineError as error:
        return False, [
            f"INT8DOT FAIL ratio=<error> ppl_f32={_fmt(ppl_f32)} ppl_int8dot=<error> engine ({error})"
        ]
    return evaluate_int8dot(ppl_f32, parsed["ppl"])


def check_int4(
    engine: Path, model: Path, int4_model: Path, backends: list[str], ppl_f32: float | None
) -> tuple[bool, list[str]]:
    backend = next((name for name in backends if name not in NO_DOT_BF16_INT4), None)
    if backend is None:
        return False, [
            f"INT4 FAIL no int4-capable backend requested (not {', '.join(NO_DOT_BF16_INT4)})"
        ]
    if not int4_model.is_file():
        return False, [f"INT4 FAIL no int4 model at {int4_model}; run uinfer-gptq first"]
    if ppl_f32 is None:
        _, lines, parsed = check_ppl(engine, model, backend)
        if not parsed:
            return False, ["INT4 FAIL f32 ppl unavailable", f"INT4 DETAIL {lines[-1]}"]
        ppl_f32 = parsed["ppl"]
    values = []
    for source, quant in ((int4_model, "int4"), (model, "int4-rtn")):
        try:
            parsed = parse_ppl_output(run_engine(engine, ppl_arguments(source, backend, quant)))
        except EngineError as error:
            return False, [f"INT4 FAIL quant={quant} engine ({error})"]
        values.append(parsed["ppl"])
    return evaluate_int4(ppl_f32, *values)


def load_hidden_reference(dest: Path, summary: dict) -> dict[str, np.ndarray]:
    """The arrays of ``hidden_ref.py``, checked against the committed checksums."""
    arrays = {}
    for name, record in summary["files"].items():
        path = dest / name
        if not path.is_file():
            raise EngineError(f"{path} is missing; run hidden_ref.py first")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise EngineError(f"{path} is not the committed reference; run hidden_ref.py again")
        arrays[name] = np.load(path)
    return arrays


def check_hidden(
    engine: Path,
    model: Path,
    threads: int,
    prompts: list[dict],
    backends: list[str],
    goldens_override: Path | None,
) -> tuple[bool, list[str]]:
    summary = load_json(HIDDEN_SUMMARY_PATH)
    try:
        reference = load_hidden_reference(goldens_dir(model, summary, goldens_override), summary)
    except EngineError as error:
        return False, [f"HIDDEN FAIL error=reference ({error})"]

    def run(backend: str, prompt: dict) -> tuple[float, float]:
        """The largest difference the limit covers, and the one it does not."""
        worst = position_0 = 0.0
        with tempfile.TemporaryDirectory(prefix="uinfer-parity-") as tmp:
            given = ["--ids", ",".join(str(token) for token in prompt["ids"])]
            for stage, prefix in HIDDEN_PREFIXES:
                out = Path(tmp) / f"{stage}.npy"
                run_engine(engine, [
                    "dump-hidden", "--model", str(model), "--tensor-prefix", prefix, *given,
                    "--out", str(out), "--backend", backend, "--threads", str(threads),
                ])
                states, wanted = np.load(out), reference[f"{prompt['name']}.{stage}.npy"]
                if states.shape != wanted.shape:
                    raise EngineError(f"{stage} shape {states.shape} != reference {wanted.shape}")
                diffs = np.abs(states - wanted).max(axis=1)
                if stage == "lm":
                    position_0, diffs = float(diffs[0]), diffs[1:]
                worst = float(np.maximum(worst, diffs.max(initial=0.0)))
                # The second decoder gets the engine's own states, as in real use.
                embeddings = Path(tmp) / "embeddings.npy"
                np.save(embeddings, (states + reference["text_type.npy"]).astype(np.float32))
                given = ["--embeddings", str(embeddings)]
        return worst, position_0

    ok = True
    lines = []
    for backend in backends:
        worst = position_0 = 0.0
        try:
            for prompt in prompts:
                # np.maximum keeps a NaN, so it fails below.
                worst, position_0 = np.maximum((worst, position_0), run(backend, prompt)).tolist()
        except (EngineError, OSError, ValueError) as error:
            ok = False
            lines.append(f"HIDDEN FAIL backend={backend} error=engine ({error})")
            continue
        passed = worst <= HIDDEN_MAX_ABS and bool(np.isfinite(position_0))
        ok = ok and passed
        lines += [
            f"HIDDEN {'PASS' if passed else 'FAIL'} max_abs_diff={_fmt(worst)} backend={backend}",
            f"HIDDEN REPORT first_decoder_position_0={_fmt(position_0)} backend={backend} (no limit)",
        ]
    return ok, lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="model directory the engine loads")
    parser.add_argument("--engine", type=Path, required=True, help="uinfer executable (or stand-in)")
    parser.add_argument(
        "--check",
        type=parse_check_list,
        default=parse_check_list(DEFAULT_CHECKS),
        help=f"comma-separated checks (default: {DEFAULT_CHECKS})",
    )
    parser.add_argument(
        "--backends",
        type=parse_csv_list,
        default=parse_csv_list(DEFAULT_BACKENDS),
        help=f"comma-separated backends, or 'auto' (default: {DEFAULT_BACKENDS})",
    )
    parser.add_argument("--threads", type=int, default=4, help="engine thread count (default: %(default)s)")
    parser.add_argument("--int4-model", type=Path, default=None, help=f"GPTQ .uinfer file (default: {INT4_MODEL_NAME} in --model)")
    parser.add_argument("--goldens-dir", type=Path, default=None, help="override the goldens directory")
    parser.add_argument(
        "--dump-hidden",
        action="store_true",
        help="also compare per-layer hidden states (needs the logits check)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.is_dir():
        print(f"uinfer-parity: model directory not found: {args.model}", file=sys.stderr)
        return 2
    if not args.engine.exists():
        print(f"uinfer-parity: engine not found: {args.engine}", file=sys.stderr)
        return 2

    # The hidden check has a reference of its own, and its model has no golden logits.
    summary, committed = {}, False
    if set(args.check) != {"hidden"}:
        try:
            summary, committed = load_summary(args.model, args.goldens_dir)
        except EngineError as error:
            print(f"uinfer-parity: {error}", file=sys.stderr)
            return 1
    if "ppl" in args.check and not committed:
        print(f"uinfer-parity: the ppl check has no reference for {args.model.name}", file=sys.stderr)
        return 2
    prompts = load_json(PROMPTS_PATH)["prompts"]
    dest = goldens_dir(args.model, summary, args.goldens_dir) if summary else None
    backends = resolve_backends(args.engine, args.backends)
    if not backends:
        print("uinfer-parity: no backend to check", file=sys.stderr)
        return 2

    ok = True
    ppl_f32: float | None = None

    if "logits" in args.check or "bf16" in args.check:
        if not any((dest / f"{prompt['name']}.npy").is_file() for prompt in prompts):
            print(
                f"uinfer-parity: golden logits not found in {dest}; run golden_logits.py first",
                file=sys.stderr,
            )
            return 1

    if "logits" in args.check:
        check_ok, lines = check_logits(
            args.engine,
            args.model,
            args.threads,
            prompts,
            backends,
            dest,
            args.dump_hidden,
        )
        ok = ok and check_ok
        print("\n".join(lines))

    if "greedy" in args.check:
        check_ok, lines = check_greedy(args.engine, args.model, prompts, backends[0], summary)
        ok = ok and check_ok
        print("\n".join(lines))

    if "ppl" in args.check:
        check_ok, lines, parsed = check_ppl(args.engine, args.model, backends[0])
        ok = ok and check_ok
        if parsed:
            ppl_f32 = parsed["ppl"]
        print("\n".join(lines))

    if "int8" in args.check:
        check_ok, lines = check_int8(args.engine, args.model, backends, ppl_f32)
        ok = ok and check_ok
        print("\n".join(lines))

    if "int8-dot" in args.check:
        check_ok, lines = check_int8dot(args.engine, args.model, backends, ppl_f32)
        ok = ok and check_ok
        print("\n".join(lines))

    if "int4" in args.check:
        int4_model = args.int4_model or args.model / INT4_MODEL_NAME
        check_ok, lines = check_int4(args.engine, args.model, int4_model, backends, ppl_f32)
        ok = ok and check_ok
        print("\n".join(lines))

    if "hidden" in args.check:
        check_ok, lines = check_hidden(
            args.engine, args.model, args.threads, prompts, backends, args.goldens_dir
        )
        ok = ok and check_ok
        print("\n".join(lines))

    if "bf16" in args.check:
        check_ok, lines = check_bf16(
            args.engine, args.model, args.threads, prompts, backends, dest
        )
        ok = ok and check_ok
        print("\n".join(lines))

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
