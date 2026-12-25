"""Speculative decoding benchmark: ``uinfer-bench --suite spec`` (FR-5.4).

A small draft model proposes ``k`` tokens and the target model checks them in one
pass. This suite measures what that gains on fixed chat prompts, for k from 2 to
8 (``--spec-k``), against the target model decoding the same prompts alone. Both
models use the same weight format Q (``--spec-quant``, default int8). Engine
contract::

    uinfer bench --model TARGET [--draft DRAFT --draft-quant Q --spec-k K] --prompts FILE
                 --backend neon --quant Q --threads 4 --tg 128 --reps R --json

``FILE`` has one user message per line; the engine applies the chat template.
The record is the usual one, with the average prompt length as ``pp``, plus
``spec_k`` (0 without a draft), ``prompts`` (how many ran, 0 in other suites) and, with a draft,
``acceptance_rate`` (accepted over proposed draft tokens, 0 to 1) and ``draft``
(its weight format). Printed per k, and for the best k with
``--check-gates``::

    SPEC k=4 acceptance=<p>% speedup=<x>
    GATE PASS spec_speedup_best_k=<x> (>=<limit>) k=<k>
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from uinfer_validate.thresholds import SPEC_SPEEDUP_MIN

DRAFT_NAME = "Qwen2.5-0.5B-Instruct"
QUANTS = ("int8", "int8-dot")
BACKEND, THREADS = "neon", 4
TG = 128
SPEC_KS = tuple(range(2, 9))

# Explanations, lists, code and rewriting: how often a draft is right depends on
# the kind of text, so the set stays the same for every k and every run.
PROMPTS = (
    "Explain how a hash table works and when it becomes slow.",
    "Write a Python function that merges two sorted lists.",
    "Describe the water cycle for a ten-year-old.",
    "List the planets of the solar system with one fact about each.",
    "What are the main differences between TCP and UDP?",
    "Write a short story about a lighthouse keeper who finds a letter.",
    "Rewrite this politely: send me the report now, I am tired of waiting.",
    "Give me step-by-step instructions for making a tomato soup.",
)


def parse_ks(text: str) -> tuple[int, ...]:
    """The ``--spec-k`` list: numbers of draft tokens, at least 1 each."""
    parts = text.split(",")
    if not all(part.strip().isdecimal() and int(part) > 0 for part in parts):
        raise argparse.ArgumentTypeError(f"expected positive numbers like 2,4,8, got {text!r}")
    return tuple(int(part) for part in parts)


def is_spec(record: dict) -> bool:
    """Whether a record comes from this suite, the target-only one included.

    Every record of the engine has ``spec_k`` and ``prompts``; outside this suite
    both are 0.
    """
    return record.get("prompts", 0) > 0


def check_record(record: dict, k: int) -> None:
    if record.get("spec_k") != k:
        raise ValueError(f"uinfer bench reported spec_k={record.get('spec_k')}, expected {k}")
    if record.get("prompts") != len(PROMPTS):
        raise ValueError(f"uinfer bench reported prompts={record.get('prompts')}, expected {len(PROMPTS)}")
    if k:
        rate = record.get("acceptance_rate")
        if not isinstance(rate, (int, float)) or not 0.0 <= rate <= 1.0:
            raise ValueError(f"uinfer bench reported acceptance_rate={rate}, expected 0 to 1")


def run(
    engine: Path,
    target: Path,
    draft: Path,
    repetitions: int,
    ks: Sequence[int] = SPEC_KS,
    quant: str = QUANTS[0],
    timeout: float = 3600.0,
) -> list[dict]:
    """The target alone, then with the draft for every k."""
    records = []
    with tempfile.TemporaryDirectory(prefix="uinfer-spec-") as tmp:
        prompts = Path(tmp) / "prompts.txt"
        prompts.write_text("".join(f"{prompt}\n" for prompt in PROMPTS), encoding="utf-8")
        for k in (0, *ks):
            command = [
                str(engine), "bench", "--model", str(target),
                *(["--draft", str(draft), "--draft-quant", quant, "--spec-k", str(k)] if k else []),
                "--prompts", str(prompts), "--backend", BACKEND, "--quant", quant,
                "--threads", str(THREADS), "--tg", str(TG), "--reps", str(repetitions), "--json",
            ]
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
            if result.returncode != 0:
                raise RuntimeError(
                    f"uinfer bench failed (exit {result.returncode}): {result.stderr.strip()[-2000:]}"
                )
            record = json.loads(result.stdout)
            check_record(record, k)
            records.append(record)
            if k == 0:
                print(f"SPEC target alone: tg={record['tg_tps']['median']:.1f} tok/s")
            else:
                print(
                    f"SPEC k={k} acceptance={record['acceptance_rate'] * 100:.1f}% "
                    f"speedup={speedup(record, records):.2f}"
                )
    return records


def speedup(record: dict, records: list[dict]) -> float:
    """Decode speed over the target's alone; NaN when either is not a real speed.

    The target alone is the last such record up to this one, i.e. of its own run.
    """
    alone = math.nan
    for other in records:
        if other["spec_k"] == 0:
            alone = other["tg_tps"]["median"]
        if other is record:
            break
    speed = record["tg_tps"]["median"]
    if not all(math.isfinite(value) and value > 0 for value in (alone, speed)):
        return math.nan
    return speed / alone


def evaluate_gate(records: list[dict]) -> tuple[bool, list[str]]:
    speedups = [(speedup(record, records), record["spec_k"]) for record in records if record["spec_k"]]
    # A broken measurement fails the gate; max() could skip over a NaN.
    if not speedups or any(math.isnan(value) for value, _ in speedups):
        return False, [f"GATE FAIL spec_speedup_best_k=missing (>={SPEC_SPEEDUP_MIN:.2f})"]
    best, k = max(speedups)
    ok = best >= SPEC_SPEEDUP_MIN
    status = "PASS" if ok else "FAIL"
    return ok, [f"GATE {status} spec_speedup_best_k={best:.2f} (>={SPEC_SPEEDUP_MIN:.2f}) k={k}"]
