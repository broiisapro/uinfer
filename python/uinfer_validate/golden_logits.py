"""Produce real-model PyTorch fp32 goldens for the three parity prompts.

The goldens are the reference for FR-1.17 (greedy parity) and FR-1.18 (logit
parity): Hugging Face ``Qwen2ForCausalLM`` in float32 on CPU with
``attn_implementation="eager"`` and ``torch.use_deterministic_algorithms(True)``.
MPS and bf16 are never used here.

Inputs:

- ``--model DIR``: a directory downloaded by ``scripts/fetch_model.sh``
  (``config.json``, ``tokenizer.json``, ``model.safetensors``). Every file is
  verified against ``scripts/models.lock``; a config hash that is not pinned
  makes the script fail loudly, and the torch/transformers versions must match
  the pinned ones exactly.
- ``tests/fixtures/qwen-parity/prompts.json``: the fixed prompt texts and the
  token ids the pinned tokenizer produced for them. The tokenizer is re-run and
  the ids must reproduce exactly.

Outputs:

- ``$UINFER_MODEL_DIR/goldens/<model>@<config sha256>/<name>.npy``: full fp32
  logits ``[n_positions, 151936]`` per prompt (hundreds of MB; never committed).
- with ``--hidden``: ``<name>.hidden.npy``, float32
  ``[n_layers + 1, n_positions, hidden]``, the residual stream from HF
  ``output_hidden_states`` (the last entry is the post-final-norm state; see
  ``hidden_states_last_is_post_norm`` in the summary).
- ``tests/fixtures/qwen-parity/goldens_summary.json`` (committed): per prompt
  the ids, the 32-token greedy continuation, the HF top-2 logit margin at each
  greedy step, the top-5 ids/logits at every position, and the sha256 of each
  ``.npy``, plus the model revision and exact library versions. This file is of
  Qwen2.5-0.5B; the summary of any other model stays next to its goldens.

``--check`` recomputes everything and compares with the committed summary
without writing any file; it exits 1 on any drift. Peak RSS and wall time are
printed for every run. Run only one real-model process at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "qwen-parity"
PROMPTS_PATH = FIXTURE_DIR / "prompts.json"
SUMMARY_PATH = FIXTURE_DIR / "goldens_summary.json"
LOCK_PATH = REPO_ROOT / "scripts" / "models.lock"

PINNED_TORCH = "2.14.1"
PINNED_TRANSFORMERS = "5.20.1"

GREEDY_TOKENS = 32
TOP_K = 5
DEFAULT_THREADS = 4

SUMMARY_SCHEMA = 1
HIDDEN_LAST_IS_POST_NORM = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_version(version: str) -> str:
    """Strip a local version suffix (e.g. ``2.14.1+cpu``)."""
    return version.split("+", 1)[0]


def assert_environment() -> None:
    if base_version(torch.__version__) != PINNED_TORCH:
        raise SystemExit(
            f"golden_logits: torch {torch.__version__} != pinned {PINNED_TORCH}"
        )
    if base_version(transformers.__version__) != PINNED_TRANSFORMERS:
        raise SystemExit(
            "golden_logits: transformers "
            f"{transformers.__version__} != pinned {PINNED_TRANSFORMERS}"
        )


def read_lock() -> dict[str, dict[str, tuple[str, str, int]]]:
    """``repo -> file -> (revision, sha256, bytes)`` from ``scripts/models.lock``."""
    records: dict[str, dict[str, tuple[str, str, int]]] = {}
    for line in LOCK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        repo, revision, file, sha256, size = line.split("|")
        records.setdefault(repo, {})[file] = (revision, sha256, int(size))
    return records


def verify_model(model_dir: Path) -> dict:
    """Assert every model file against the lock and return its identity."""
    files = ("config.json", "tokenizer.json", "model.safetensors")
    for name in files:
        if not (model_dir / name).is_file():
            raise SystemExit(f"golden_logits: {model_dir / name} is missing")
    hashes = {name: sha256_file(model_dir / name) for name in files}
    lock = read_lock()
    matches = [
        repo
        for repo, pins in lock.items()
        if pins.get("config.json", ("", "", 0))[1] == hashes["config.json"]
    ]
    if len(matches) != 1:
        raise SystemExit(
            "golden_logits: config.json sha256 "
            f"{hashes['config.json']} matches {len(matches)} pinned models "
            f"({matches}); refusing to use an unpinned revision"
        )
    repo = matches[0]
    for name in files:
        revision, sha256, _ = lock[repo][name]
        if hashes[name] != sha256:
            raise SystemExit(
                f"golden_logits: {name} sha256 {hashes[name]} != pinned {sha256} "
                f"(revision {revision})"
            )
    return {
        "repo": repo,
        "revision": lock[repo]["config.json"][0],
        "config_sha256": hashes["config.json"],
        "tokenizer_sha256": hashes["tokenizer.json"],
        "weights_sha256": hashes["model.safetensors"],
    }


def load_prompts(model_dir: Path) -> list[dict]:
    """Load the committed prompts and re-derive their ids with the pinned tokenizer."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    doc = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    if doc.get("schema") != 1:
        raise SystemExit(f"golden_logits: unsupported prompts.json schema {doc.get('schema')}")
    for prompt in doc["prompts"]:
        ids = tokenizer.encode(prompt["text"], add_special_tokens=False).ids
        if ids != prompt["ids"]:
            raise SystemExit(
                f"golden_logits: tokenizer ids for prompt {prompt['name']!r} do not "
                "match prompts.json; the fixture is stale"
            )
        if len(ids) != prompt["n_tokens"]:
            raise SystemExit(f"golden_logits: n_tokens mismatch for {prompt['name']!r}")
    return doc["prompts"]


def goldens_dir(model_dir: Path, config_sha256: str) -> Path:
    return model_dir.parent / "goldens" / f"{model_dir.name}@{config_sha256}"


def summary_path(repo: str, dest: Path) -> Path:
    """Where a model's summary lives: committed for one model, else with its goldens."""
    if SUMMARY_PATH.is_file():
        committed = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        if committed["model"]["repo"] != repo:
            return dest / SUMMARY_PATH.name
    return SUMMARY_PATH


def peak_rss_bytes() -> int:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def prompt_golden(model, prompt: dict, top_k: int, greedy_tokens: int, want_hidden: bool) -> dict:
    """Compute one prompt's logits, top-k table, greedy continuation and margins."""
    ids = torch.tensor([prompt["ids"]], dtype=torch.long)
    with torch.no_grad():
        outputs = model(ids, use_cache=False, output_hidden_states=want_hidden)
    logits = outputs.logits[0].float()
    logits_np = logits.numpy()

    top = torch.topk(logits, top_k, dim=-1)

    with torch.no_grad():
        generation = model.generate(
            ids,
            do_sample=False,
            max_new_tokens=greedy_tokens,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
    continuation = generation.sequences[0, len(prompt["ids"]):].tolist()
    if len(continuation) != greedy_tokens:
        raise SystemExit(
            f"golden_logits: prompt {prompt['name']!r} generated "
            f"{len(continuation)} tokens, expected {greedy_tokens} (early EOS?)"
        )
    margins = []
    for step, scores in enumerate(generation.scores):
        top2 = torch.topk(scores[0], 2)
        if int(top2.indices[0]) != continuation[step]:
            raise SystemExit(
                f"golden_logits: prompt {prompt['name']!r} step {step}: greedy id "
                f"{int(top2.indices[0])} != generate() id {continuation[step]}"
            )
        margins.append(float(top2.values[0] - top2.values[1]))

    result = {
        "name": prompt["name"],
        "kind": prompt["kind"],
        "n_tokens": len(prompt["ids"]),
        "ids": list(prompt["ids"]),
        "greedy32": continuation,
        "greedy_top2_margin": margins,
        "top5_ids": top.indices.tolist(),
        "top5_logits": [[float(value) for value in row] for row in top.values.tolist()],
        "logits_shape": list(logits_np.shape),
        "logits_dtype": "float32",
    }

    if want_hidden:
        hidden = np.stack([state[0].float().numpy() for state in outputs.hidden_states])
        result["hidden_shape"] = list(hidden.shape)
        result["hidden_npy"] = hidden

    result["logits_npy"] = logits_np
    return result


def write_array_npy(path: Path, array: np.ndarray) -> dict:
    np.save(path, array)
    return {
        "file": path.name,
        "shape": list(array.shape),
        "dtype": "float32",
        "sha256": sha256_file(path),
    }


def build_summary(model_dir: Path, identity: dict, results: list[dict]) -> dict:
    prompt_records = []
    for result in results:
        record = {key: value for key, value in result.items() if not key.endswith("_npy")}
        prompt_records.append(record)
    return {
        "schema": SUMMARY_SCHEMA,
        "hidden_states_last_is_post_norm": HIDDEN_LAST_IS_POST_NORM,
        "model": {
            "name": model_dir.name,
            "repo": identity["repo"],
            "revision": identity["revision"],
            "config_sha256": identity["config_sha256"],
            "tokenizer_sha256": identity["tokenizer_sha256"],
            "weights_sha256": identity["weights_sha256"],
            "dtype": "float32",
            "device": "cpu",
            "attn_implementation": "eager",
            "torch_num_threads": torch.get_num_threads(),
            "torch_use_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "environment": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
        "goldens_dir": f"goldens/{model_dir.name}@{identity['config_sha256']}",
        "prompts": prompt_records,
    }


def compare_summary(committed: dict, fresh: dict) -> list[str]:
    """Return human-readable differences between two summaries."""
    differences: list[str] = []

    def check(name: str, ok: bool) -> None:
        if not ok:
            differences.append(name)

    check("schema", committed.get("schema") == fresh["schema"])
    c_prompts = {prompt["name"]: prompt for prompt in committed.get("prompts", [])}
    f_prompts = {prompt["name"]: prompt for prompt in fresh["prompts"]}
    check("prompt names", sorted(c_prompts) == sorted(f_prompts))
    for name in sorted(set(c_prompts) & set(f_prompts)):
        committed_prompt = c_prompts[name]
        fresh_prompt = f_prompts[name]
        check(f"{name}.ids", committed_prompt.get("ids") == fresh_prompt["ids"])
        check(f"{name}.greedy32", committed_prompt.get("greedy32") == fresh_prompt["greedy32"])
        for key in ("greedy_top2_margin",):
            old = committed_prompt.get(key)
            new = fresh_prompt[key]
            check(
                f"{name}.{key}",
                old is not None
                and np.allclose(np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64), rtol=0.0, atol=1e-6),
            )
        check(f"{name}.top5_ids", committed_prompt.get("top5_ids") == fresh_prompt["top5_ids"])
        old_top5 = committed_prompt.get("top5_logits")
        check(
            f"{name}.top5_logits",
            old_top5 is not None
            and np.allclose(np.asarray(old_top5, dtype=np.float64), np.asarray(fresh_prompt["top5_logits"], dtype=np.float64), rtol=0.0, atol=1e-6),
        )
        check(
            f"{name}.logits_shape",
            committed_prompt.get("logits_shape") == fresh_prompt["logits_shape"],
        )
        if "hidden" in fresh_prompt and "hidden" not in committed_prompt:
            differences.append(f"{name}.hidden (missing from the committed summary)")
    return differences


def keep_hidden_records(committed: dict, fresh: dict) -> None:
    """Carry the committed hidden-state records over to a run without ``--hidden``.

    Only for prompts whose logits came out the same from the same weights.
    """
    if committed["model"]["weights_sha256"] != fresh["model"]["weights_sha256"]:
        return
    known = {prompt["name"]: prompt for prompt in committed["prompts"]}
    for prompt in fresh["prompts"]:
        old = known.get(prompt["name"], {})
        if "hidden" in old and "hidden" not in prompt and old["logits"] == prompt["logits"]:
            # In the committed order, so that nothing in the file moves.
            merged = {key: prompt.get(key, value) for key, value in old.items()}
            prompt.clear()
            prompt.update(merged)


def check_goldens_on_disk(dest: Path, committed: dict) -> list[str]:
    """Compare the local ``.npy`` goldens with the sha256s in the committed summary."""
    differences: list[str] = []
    for prompt in committed.get("prompts", []):
        for kind in ("logits", "hidden"):
            record = prompt.get(kind)
            if record is None:
                continue
            path = dest / record["file"]
            if not path.is_file():
                differences.append(f"missing {path}")
            elif sha256_file(path) != record["sha256"]:
                differences.append(f"{path} differs from its summary sha256")
    return differences


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="model directory (pinned revision)")
    parser.add_argument("--hidden", action="store_true", help="also write per-layer hidden states")
    parser.add_argument("--check", action="store_true", help="recompute and compare with the committed summary; write nothing")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch intra-op threads (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=None, help="goldens directory override (default: derived from the model dir)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start = time.time()

    if not args.model.is_dir():
        raise SystemExit(f"golden_logits: model directory not found: {args.model}")
    model_dir = args.model.resolve()

    assert_environment()
    identity = verify_model(model_dir)
    prompts = load_prompts(model_dir)

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    model = Qwen2ForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    dest = args.out_dir if args.out_dir is not None else goldens_dir(model_dir, identity["config_sha256"])
    if not args.check:
        dest.mkdir(parents=True, exist_ok=True)

    results = []
    for prompt in prompts:
        result = prompt_golden(
            model, prompt, top_k=TOP_K, greedy_tokens=GREEDY_TOKENS, want_hidden=args.hidden
        )
        if not args.check:
            result["logits"] = write_array_npy(dest / f"{prompt['name']}.npy", result["logits_npy"])
            if args.hidden:
                result["hidden"] = write_array_npy(
                    dest / f"{prompt['name']}.hidden.npy", result.pop("hidden_npy")
                )
        results.append(result)
        print(
            f"golden_logits: {prompt['name']}: {prompt['n_tokens']} tokens, "
            f"greedy32 first={result['greedy32'][0]}, "
            f"min top-2 margin={min(result['greedy_top2_margin']):.4f}"
        )

    summary = build_summary(model_dir, identity, results)

    elapsed = time.time() - start
    rss_mb = peak_rss_bytes() / (1 << 20)
    print(
        f"golden_logits: torch {torch.__version__} threads={torch.get_num_threads()} "
        f"wall={elapsed:.1f}s peak_rss={rss_mb:.0f}MB"
    )

    path = summary_path(identity["repo"], dest)
    if args.check:
        if not path.is_file():
            raise SystemExit(f"golden_logits: --check needs {path}")
        committed = json.loads(path.read_text(encoding="utf-8"))
        differences = compare_summary(committed, summary)
        if dest.is_dir():
            differences += check_goldens_on_disk(dest, committed)
        else:
            print(f"golden_logits: {dest} not present; compared the summary numbers only")
        for name in differences:
            print(f"golden_logits: DIFFERS {name}")
        if differences:
            print(f"golden_logits: goldens summary is stale ({len(differences)} differences)")
            return 1
        print(f"golden_logits: summary matches ({path})")
        return 0

    if path.is_file():
        keep_hidden_records(json.loads(path.read_text(encoding="utf-8")), summary)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    print(f"golden_logits: wrote {dest} and {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
