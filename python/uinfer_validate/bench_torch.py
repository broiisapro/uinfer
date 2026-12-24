"""PyTorch baseline for ``uinfer-bench`` (FR-1.27).

Runs ``transformers`` ``generate`` for the two PyTorch rows of the benchmark:
fp32 on CPU and bf16 on MPS. The first generated token is excluded from decode
timing: prefill is a single forward over the 128-token prompt, and decode time
is ``time(generate(tg+1)) - time(generate(1))``, i.e. exactly ``tg`` decode
steps. ``torch.mps.synchronize()`` brackets every timed section on MPS. Each
repetition is timed, and the record reports the median with min/max.

PyTorch is never used for goldens here (those stay fp32 CPU eager). The records
follow the PRD §9 schema with ``engine: "pytorch"``, ``variant`` in
``cpu-f32``/``mps-bf16``, ``backend`` in ``cpu``/``mps`` and ``threads`` set to
the torch intra-op thread count on CPU and ``0`` (not applicable) on MPS.
``--variant`` may be repeated or omitted (both rows run; MPS is skipped with a
warning when unavailable). One JSON record per line on stdout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from uinfer_validate.bench_llamacpp import machine_description

REPO_ROOT = Path(__file__).resolve().parents[2]
EXCERPT_PATH = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"

SCHEMA = 1
ENGINE = "pytorch"
VARIANTS = ("cpu-f32", "mps-bf16")
PP = 128
TG = 128


def summarize(samples: list[float]) -> dict:
    return {
        "median": float(statistics.median(samples)),
        "min": float(min(samples)),
        "max": float(max(samples)),
    }


def build_record(
    variant: str,
    threads: int,
    pp: int,
    tg: int,
    pp_samples: list[float],
    tg_samples: list[float],
    engine_version: str,
    machine: dict,
    timestamp: str | None = None,
) -> dict:
    backend = "mps" if variant == "mps-bf16" else "cpu"
    return {
        "schema": SCHEMA,
        "engine": ENGINE,
        "variant": variant,
        "backend": backend,
        "threads": threads,
        "pp": pp,
        "tg": tg,
        "pp_tps": summarize(pp_samples),
        "tg_tps": summarize(tg_samples),
        "engine_version": engine_version,
        "machine": machine,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def prompt_ids(model_dir: Path, length: int) -> list[int]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    ids = tokenizer.encode(EXCERPT_PATH.read_text(encoding="utf-8"), add_special_tokens=False).ids
    if len(ids) < length:
        raise SystemExit(f"bench_torch: excerpt holds {len(ids)} tokens, need {length}")
    return ids[:length]


def benchmark_variant(
    model_dir: Path, variant: str, pp: int, tg: int, repetitions: int, threads: int
) -> dict:
    import torch
    import transformers
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    device = torch.device("mps" if variant == "mps-bf16" else "cpu")
    dtype = torch.bfloat16 if variant == "mps-bf16" else torch.float32
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("bench_torch: MPS is not available")

    if device.type == "cpu":
        torch.set_num_threads(threads)

    model = Qwen2ForCausalLM.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    )
    model.to(device)
    model.eval()
    # Without an end token every run generates all the tokens its speed counts.
    model.generation_config.eos_token_id = None
    input_ids = torch.tensor([prompt_ids(model_dir, pp)], dtype=torch.long, device=device)

    def synchronize() -> None:
        if device.type == "mps":
            torch.mps.synchronize()

    def timed(function) -> float:
        synchronize()
        start = time.perf_counter()
        result = function()
        synchronize()
        return time.perf_counter() - start, result

    with torch.no_grad():
        timed(lambda: model(input_ids, use_cache=False))
        timed(lambda: model.generate(input_ids, do_sample=False, max_new_tokens=1, use_cache=True))

        pp_samples = []
        tg_samples = []
        for _ in range(repetitions):
            elapsed, _ = timed(lambda: model(input_ids, use_cache=False))
            pp_samples.append(pp / elapsed)
            full_elapsed, output = timed(
                lambda: model.generate(input_ids, do_sample=False, max_new_tokens=tg + 1, use_cache=True)
            )
            first_elapsed, _ = timed(
                lambda: model.generate(input_ids, do_sample=False, max_new_tokens=1, use_cache=True)
            )
            generated = output.shape[1] - pp
            if generated != tg + 1:
                raise RuntimeError(f"bench_torch: generated {generated} tokens instead of {tg + 1}")
            tg_samples.append(tg / (full_elapsed - first_elapsed))

    version = f"torch {torch.__version__} / transformers {transformers.__version__}"
    return build_record(
        variant,
        threads if device.type == "cpu" else 0,
        pp,
        tg,
        pp_samples,
        tg_samples,
        version,
        machine_description(),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="model directory")
    parser.add_argument(
        "--variant",
        action="append",
        choices=VARIANTS,
        default=None,
        help="variant to run (repeatable; default: both)",
    )
    parser.add_argument("--pp", type=int, default=PP)
    parser.add_argument("--tg", type=int, default=TG)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4, help="torch intra-op threads on CPU")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.model.is_dir():
        print(f"bench_torch: model directory not found: {args.model}", file=sys.stderr)
        return 2
    variants = args.variant or list(VARIANTS)
    for variant in variants:
        try:
            record = benchmark_variant(args.model, variant, args.pp, args.tg, args.reps, args.threads)
        except SystemExit as error:
            print(f"bench_torch: skipping {variant}: {error}", file=sys.stderr)
            continue
        print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
