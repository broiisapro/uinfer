"""Hugging Face fp32 perplexity reference on the committed WikiText-2 excerpt.

This is the reference side of FR-1.19. The engine's ``uinfer ppl --ctx 512
--stride 512`` uses exactly this windowing contract, so the two numbers are
comparable: the first 8,192 tokens of the committed excerpt, cut into 16
non-overlapping 512-token windows, where the first token of each window is
context-only and not scored. Natural log, ``exp(mean NLL)``.

The model is Hugging Face ``Qwen2ForCausalLM`` in float32 on CPU with
``attn_implementation="eager"`` and deterministic algorithms, like every other
golden. The excerpt, the tokenizer and the model files are verified against the
committed manifest and ``scripts/models.lock``.

Writes (or, with ``--check``, compares against) the committed fixture
``tests/fixtures/qwen-parity/hf_ppl.json``. Peak RSS and wall time are printed.
Run only one real-model process at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from uinfer_validate.golden_logits import (
    DEFAULT_THREADS,
    REPO_ROOT,
    assert_environment,
    peak_rss_bytes,
    sha256_file,
    verify_model,
)

FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "qwen-parity"
PPL_PATH = FIXTURE_DIR / "hf_ppl.json"
EXCERPT_PATH = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"
MANIFEST_PATH = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.manifest.json"

WINDOW_TOKENS = 512
N_WINDOWS = 16
N_TOKENS = WINDOW_TOKENS * N_WINDOWS
CHECK_RTOL = 1e-6


def load_token_ids(model_dir: Path, excerpt: Path) -> list[int]:
    """Tokenize the excerpt with the pinned tokenizer and cut the first 8,192 ids."""
    from tokenizers import Tokenizer

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if excerpt == EXCERPT_PATH and sha256_file(excerpt) != manifest["text_sha256"]:
        raise SystemExit("ppl_ref: committed excerpt does not match its manifest sha256")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    ids = tokenizer.encode(excerpt.read_text(encoding="utf-8"), add_special_tokens=False).ids
    if len(ids) < N_TOKENS:
        raise SystemExit(f"ppl_ref: excerpt holds {len(ids)} tokens, need {N_TOKENS}")
    return ids[:N_TOKENS]


def compute_ppl(model, ids: list[int]) -> dict:
    """Score the non-overlapping windows and return PPL and its accounting."""
    nll_sum = 0.0
    n_scored = 0
    for window_index in range(N_WINDOWS):
        start = window_index * WINDOW_TOKENS
        window = ids[start : start + WINDOW_TOKENS]
        if len(window) != WINDOW_TOKENS:
            raise SystemExit(f"ppl_ref: window {window_index} is short ({len(window)} tokens)")
        input_ids = torch.tensor([window], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids, use_cache=False).logits[0].float()
        log_probs = F.log_softmax(logits[:-1], dim=-1)
        targets = torch.tensor(window[1:], dtype=torch.long)
        window_nll = -log_probs[torch.arange(len(targets)), targets].sum().item()
        nll_sum += window_nll
        n_scored += len(targets)
    return {
        "value": float(np.exp(nll_sum / n_scored)),
        "n_scored": n_scored,
        "mean_nll": nll_sum / n_scored,
    }


def build_record(identity: dict, ppl: dict) -> dict:
    return {
        "schema": 1,
        "value": ppl["value"],
        "mean_nll": ppl["mean_nll"],
        "n_scored": ppl["n_scored"],
        "n_tokens": N_TOKENS,
        "windows": N_WINDOWS,
        "window_tokens": WINDOW_TOKENS,
        "stride": WINDOW_TOKENS,
        "natural_log": True,
        "scoring": "the first token of each window is context-only and not scored",
        "excerpt": {
            "file": EXCERPT_PATH.name,
            "sha256": sha256_file(EXCERPT_PATH),
        },
        "model": {
            "repo": identity["repo"],
            "revision": identity["revision"],
            "config_sha256": identity["config_sha256"],
            "tokenizer_sha256": identity["tokenizer_sha256"],
        },
        "environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
            "torch_num_threads": torch.get_num_threads(),
        },
    }


def compare_record(committed: dict, fresh: dict) -> list[str]:
    differences: list[str] = []
    for key in ("n_scored", "n_tokens", "windows", "window_tokens", "stride"):
        if committed.get(key) != fresh[key]:
            differences.append(f"{key}: {committed.get(key)!r} != {fresh[key]!r}")
    old, new = committed.get("value"), fresh["value"]
    if not isinstance(old, (int, float)) or abs(old - new) > CHECK_RTOL * new:
        differences.append(f"value: {old!r} != {new!r}")
    if committed.get("excerpt", {}).get("sha256") != fresh["excerpt"]["sha256"]:
        differences.append("excerpt.sha256")
    return differences


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="model directory (pinned revision)")
    parser.add_argument("--file", type=Path, default=EXCERPT_PATH, help="text file to score (default: the committed excerpt)")
    parser.add_argument("--check", action="store_true", help="recompute and compare with the committed hf_ppl.json; write nothing")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch intra-op threads (default: %(default)s)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start = time.time()

    if not args.model.is_dir():
        raise SystemExit(f"ppl_ref: model directory not found: {args.model}")
    model_dir = args.model.resolve()

    assert_environment()
    identity = verify_model(model_dir)
    ids = load_token_ids(model_dir, args.file)

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    model = Qwen2ForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    ppl = compute_ppl(model, ids)
    record = build_record(identity, ppl)

    elapsed = time.time() - start
    rss_mb = peak_rss_bytes() / (1 << 20)
    print(
        f"ppl_ref: ppl={ppl['value']:.6f} n_scored={ppl['n_scored']} "
        f"windows={N_WINDOWS} wall={elapsed:.1f}s peak_rss={rss_mb:.0f}MB"
    )

    if args.check:
        if not PPL_PATH.is_file():
            raise SystemExit(f"ppl_ref: --check needs the committed {PPL_PATH}")
        committed = json.loads(PPL_PATH.read_text(encoding="utf-8"))
        differences = compare_record(committed, record)
        for name in differences:
            print(f"ppl_ref: DIFFERS {name}")
        if differences:
            print("ppl_ref: committed hf_ppl.json is stale")
            return 1
        print(f"ppl_ref: committed {PPL_PATH.name} matches")
        return 0

    PPL_PATH.write_text(json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"ppl_ref: wrote {PPL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
