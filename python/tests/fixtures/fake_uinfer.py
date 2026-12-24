"""Stand-in engine implementing the ``uinfer`` parity CLI contract from goldens.

The parity harness (``python/uinfer_validate/parity.py``) talks to the engine
only through its CLI. This script implements that contract from the committed
HF goldens (``tests/fixtures/qwen-parity/``) and the golden ``.npy`` files in
``<model>/../goldens/<model>@<config sha256>/``, so every PASS and FAIL path of
the harness is testable without C++ or the real model.

Behaviour is selected with ``FAKE_UINFER_MODE``:

- ``clean`` (default): exact goldens, ppl ratio 1.01 and top1_vs_f32 99.5.
- ``noise:<sigma>``: adds seeded gaussian noise to the dumped logits.
- ``wrong-rope``: adds a fixed position-dependent perturbation to the logits.
- ``greedy-wrong``: flips the first greedy token.
- ``ppl-drift``: multiplies the f32 perplexity by 1.01.
- ``int8-bad``: int8 ppl ratio 1.05 and top1_vs_f32 90.0.
- ``hidden-jump``: adds 0.5 to hidden layer 12 (logits stay clean).

The script is meant to be run by an executable wrapper (tests create one that
execs it with the test interpreter); it has no third-party imports beyond numpy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "qwen-parity"
SUMMARY_PATH = FIXTURES / "goldens_summary.json"
PROMPTS_PATH = FIXTURES / "prompts.json"
PPL_PATH = FIXTURES / "hf_ppl.json"

HIDDEN_JUMP_LAYER = 12
HIDDEN_JUMP_DELTA = 0.5
VOCAB = 151936


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def mode() -> tuple[str, float]:
    raw = os.environ.get("FAKE_UINFER_MODE", "clean")
    kind, _, parameter = raw.partition(":")
    try:
        value = float(parameter) if parameter else 0.0
    except ValueError:
        value = 0.0
    return kind, value


def find_prompt(ids: list[int]) -> dict:
    for prompt in load_json(PROMPTS_PATH)["prompts"]:
        if prompt["ids"] == ids:
            return prompt
    raise SystemExit(f"fake_uinfer: no committed prompt matches ids {ids[:8]}...")


def goldens_dir(model: Path) -> Path:
    config = model / "config.json"
    if config.is_file():
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
    else:
        digest = load_json(SUMMARY_PATH)["model"]["config_sha256"]
    return model.parent / "goldens" / f"{model.name}@{digest}"


def perturb_logits(logits: np.ndarray, kind: str, sigma: float) -> np.ndarray:
    if kind == "noise" and sigma > 0:
        rng = np.random.default_rng(1234)
        return (logits.astype(np.float64) + rng.normal(scale=sigma, size=logits.shape)).astype(np.float32)
    if kind == "wrong-rope":
        positions = np.arange(1, logits.shape[0] + 1, dtype=np.float64)[:, None]
        offset = 0.05 * positions / logits.shape[0]
        return (logits.astype(np.float64) + offset).astype(np.float32)
    return logits.astype(np.float32)


def command_dump_logits(args: argparse.Namespace) -> int:
    kind, sigma = mode()
    ids = [int(token) for token in args.ids.split(",") if token.strip()]
    prompt = find_prompt(ids)
    destination = goldens_dir(args.model)
    golden_path = destination / f"{prompt['name']}.npy"
    if not golden_path.is_file():
        print(f"fake_uinfer: missing golden {golden_path}", file=sys.stderr)
        return 1
    logits = perturb_logits(np.load(golden_path), kind, sigma)
    if not args.all:
        logits = logits[-1:]
    np.save(args.out, logits.astype(np.float32))

    if args.hidden is not None:
        hidden_path = destination / f"{prompt['name']}.hidden.npy"
        if not hidden_path.is_file():
            print(f"fake_uinfer: missing golden {hidden_path}", file=sys.stderr)
            return 1
        hidden = np.load(hidden_path).astype(np.float32)
        if kind == "hidden-jump":
            hidden = hidden.copy()
            hidden[HIDDEN_JUMP_LAYER] += HIDDEN_JUMP_DELTA
        args.hidden.mkdir(parents=True, exist_ok=True)
        for layer in range(hidden.shape[0]):
            np.save(args.hidden / f"hidden_{layer:02d}.npy", hidden[layer])
    return 0


def command_run(args: argparse.Namespace) -> int:
    kind, _ = mode()
    ids = [int(token) for token in args.ids.split(",") if token.strip()]
    prompt = find_prompt(ids)
    summary = load_json(SUMMARY_PATH)
    record = next(item for item in summary["prompts"] if item["name"] == prompt["name"])
    generated = list(record["greedy32"][: args.n])
    if kind == "greedy-wrong" and generated:
        generated[0] = (generated[0] + 1) % VOCAB
    if args.print_ids:
        print(",".join(str(token) for token in generated))
    return 0


def command_ppl(args: argparse.Namespace) -> int:
    kind, _ = mode()
    record = load_json(PPL_PATH)
    ppl = float(record["value"])
    if kind == "ppl-drift":
        ppl *= 1.01
    top1_vs_f32 = 99.5
    if args.quant == "int8":
        ppl *= 1.01
        if kind == "int8-bad":
            ppl = float(record["value"]) * 1.05
            top1_vs_f32 = 90.0
    payload = {"ppl": ppl, "n_scored": int(record["n_scored"])}
    if args.quant == "int8":
        payload["top1_vs_f32"] = top1_vs_f32
    if args.json:
        print(json.dumps(payload))
    else:
        print(f"ppl={ppl} n_scored={payload['n_scored']}")
    return 0


def command_info(args: argparse.Namespace) -> int:
    payload = {"backends": ["ref", "neon", "accelerate"], "version": "fake-uinfer"}
    if args.json:
        print(json.dumps(payload))
    else:
        print(" ".join(payload["backends"]))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump = subparsers.add_parser("dump-logits")
    dump.add_argument("--model", type=Path, required=True)
    dump.add_argument("--ids", required=True)
    dump.add_argument("--out", type=Path, required=True)
    dump.add_argument("--backend", default="ref")
    dump.add_argument("--quant", default="f32")
    dump.add_argument("--threads", type=int, default=4)
    dump.add_argument("--all", action="store_true")
    dump.add_argument("--hidden", type=Path, default=None)
    dump.set_defaults(handler=command_dump_logits)

    ppl = subparsers.add_parser("ppl")
    ppl.add_argument("--model", type=Path, required=True)
    ppl.add_argument("--file", type=Path, required=True)
    ppl.add_argument("--ctx", type=int, default=512)
    ppl.add_argument("--stride", type=int, default=512)
    ppl.add_argument("--backend", default="ref")
    ppl.add_argument("--quant", default="f32")
    ppl.add_argument("--json", action="store_true")
    ppl.set_defaults(handler=command_ppl)

    run = subparsers.add_parser("run")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--ids", required=True)
    run.add_argument("--temp", type=float, default=0.0)
    run.add_argument("-n", type=int, default=32)
    run.add_argument("--print-ids", action="store_true")
    run.add_argument("--backend", default="ref")
    run.add_argument("--threads", type=int, default=4)
    run.set_defaults(handler=command_run)

    info = subparsers.add_parser("info")
    info.add_argument("--json", action="store_true")
    info.set_defaults(handler=command_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
