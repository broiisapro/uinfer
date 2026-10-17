"""Generate the committed tiny Qwen2 fixture and its goldens.

The tiny model is a random-weight ``Qwen2ForCausalLM`` (hidden 64, intermediate
128, 2 layers, 4 query heads, 2 KV heads, head_dim 16, vocab 512, tied
embeddings, deliberately large q/k/v biases) intended for loader, forward-pass
and kernel tests without the real checkpoint.

Every weight is drawn from ``numpy.random.Generator(PCG64(seed))`` (platform
independent) and rounded to bf16 before use, so the f32 goldens are computed
from exactly the values the C++ loader sees after BF16 to F32 conversion.
Goldens are produced in float32 on CPU with ``attn_implementation="eager"``
and ``torch.use_deterministic_algorithms(True)``.

Outputs (``tests/fixtures/tiny-qwen2/`` by default):

- ``config.json``: HF-compatible Qwen2 config.
- ``model.safetensors``: BF16 weights under HF tensor names, no
  ``lm_head.weight`` (tied to ``model.embed_tokens.weight``).
- ``npy/<hf tensor name>.npy``: the same values as float32, for a test-only
  loader that avoids the safetensors dependency.
- ``golden_logits.npy``: float32 ``[total_positions, vocab]``, all positions of
  all prompts concatenated in prompt order.
- ``golden_hidden.npy``: float32 ``[n_layers + 1, total_positions, hidden]``,
  the residual stream after the embedding and after each layer (in this
  transformers version the last tensor is the post-final-norm hidden state;
  ``golden_ids.json`` records this).
- ``golden_ids.json``: prompt ids, greedy continuations, offsets, model
  revision and the exact library versions.

Run with ``--check`` to regenerate into a temporary directory and compare
byte-for-byte with the committed fixture.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"

MODEL_REVISION = "tiny-seed1234"
DEFAULT_SEED = 1234

HIDDEN = 64
INTERMEDIATE = 128
N_LAYERS = 2
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = HIDDEN // N_HEADS
VOCAB = 512
MAX_POS = 512
RMS_EPS = 1e-6
ROPE_THETA = 1e6

EMBED_STD = 0.1
LINEAR_STD = 0.1
NORM_MEAN = 1.0
NORM_STD = 0.02
QKV_BIAS_STD = 1.0

PROMPT_LENGTHS = (("short", 16), ("medium", 64), ("long", 200))
GREEDY_TOKENS = 32


def config_dict() -> dict:
    """The HF-compatible config written to ``config.json``."""
    return {
        "architectures": ["Qwen2ForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": None,
        "dtype": "float32",
        "eos_token_id": None,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "initializer_range": 0.02,
        "intermediate_size": INTERMEDIATE,
        "max_position_embeddings": MAX_POS,
        "model_type": "qwen2",
        "num_attention_heads": N_HEADS,
        "num_hidden_layers": N_LAYERS,
        "num_key_value_heads": N_KV_HEADS,
        "rms_norm_eps": RMS_EPS,
        "rope_theta": ROPE_THETA,
        "tie_word_embeddings": True,
        "use_mrope": False,
        "use_sliding_window": False,
        "vocab_size": VOCAB,
    }


def tensor_specs() -> list[tuple[str, tuple[int, ...], float, float]]:
    """``(name, shape, mean, std)`` for every tensor, in draw order.

    q/k/v biases deliberately use ``QKV_BIAS_STD = 1.0`` so tests catch a
    forward pass that skips them.
    """
    specs: list[tuple[str, tuple[int, ...], float, float]] = [
        ("model.embed_tokens.weight", (VOCAB, HIDDEN), 0.0, EMBED_STD)
    ]
    for layer in range(N_LAYERS):
        prefix = f"model.layers.{layer}"
        specs += [
            (f"{prefix}.input_layernorm.weight", (HIDDEN,), NORM_MEAN, NORM_STD),
            (f"{prefix}.self_attn.q_proj.weight", (N_HEADS * HEAD_DIM, HIDDEN), 0.0, LINEAR_STD),
            (f"{prefix}.self_attn.q_proj.bias", (N_HEADS * HEAD_DIM,), 0.0, QKV_BIAS_STD),
            (f"{prefix}.self_attn.k_proj.weight", (N_KV_HEADS * HEAD_DIM, HIDDEN), 0.0, LINEAR_STD),
            (f"{prefix}.self_attn.k_proj.bias", (N_KV_HEADS * HEAD_DIM,), 0.0, QKV_BIAS_STD),
            (f"{prefix}.self_attn.v_proj.weight", (N_KV_HEADS * HEAD_DIM, HIDDEN), 0.0, LINEAR_STD),
            (f"{prefix}.self_attn.v_proj.bias", (N_KV_HEADS * HEAD_DIM,), 0.0, QKV_BIAS_STD),
            (f"{prefix}.self_attn.o_proj.weight", (HIDDEN, N_HEADS * HEAD_DIM), 0.0, LINEAR_STD),
            (f"{prefix}.post_attention_layernorm.weight", (HIDDEN,), NORM_MEAN, NORM_STD),
            (f"{prefix}.mlp.gate_proj.weight", (INTERMEDIATE, HIDDEN), 0.0, LINEAR_STD),
            (f"{prefix}.mlp.up_proj.weight", (INTERMEDIATE, HIDDEN), 0.0, LINEAR_STD),
            (f"{prefix}.mlp.down_proj.weight", (HIDDEN, INTERMEDIATE), 0.0, LINEAR_STD),
        ]
    specs.append(("model.norm.weight", (HIDDEN,), NORM_MEAN, NORM_STD))
    return specs


def draw_all(
    seed: int,
) -> tuple[dict[str, torch.Tensor], list[tuple[str, list[int]]]]:
    """Draw weights and prompt ids from one PCG64 stream.

    Weights are rounded to bf16. Prompt ids are drawn after all weights, from
    the same generator, so the whole fixture depends only on ``seed``.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    weights: dict[str, torch.Tensor] = {}
    for name, shape, mean, std in tensor_specs():
        raw = rng.normal(mean, std, shape).astype(np.float32)
        weights[name] = torch.from_numpy(raw).to(torch.bfloat16).to(torch.float32)
    prompts = []
    for name, length in PROMPT_LENGTHS:
        ids = rng.integers(0, VOCAB, size=length, dtype=np.int64)
        prompts.append((name, [int(i) for i in ids.tolist()]))
    return weights, prompts


def _build_model(weights: dict[str, torch.Tensor]) -> Qwen2ForCausalLM:
    config = Qwen2Config.from_dict(config_dict())
    model = Qwen2ForCausalLM._from_config(
        config, attn_implementation="eager", dtype=torch.float32
    )
    model.eval()
    parameters = dict(model.named_parameters())
    assert set(weights) == set(parameters) - {"lm_head.weight"}, (
        "fixture tensors must match the model parameters"
    )
    assert model.lm_head.weight is model.model.embed_tokens.weight, "weights must be tied"
    with torch.no_grad():
        for name, tensor in weights.items():
            parameters[name].copy_(tensor)
    return model


def generate(out_dir: Path, seed: int = DEFAULT_SEED) -> None:
    """Write the complete fixture (weights, goldens, npy copies) to ``out_dir``."""
    out_dir = Path(out_dir)
    (out_dir / "npy").mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    weights, prompts = draw_all(seed)
    model = _build_model(weights)

    logits_blocks: list[np.ndarray] = []
    hidden_blocks: list[np.ndarray] = []
    golden_prompts = []
    hidden_states_last_is_post_norm: bool | None = None
    offset = 0
    for name, ids in prompts:
        input_ids = torch.tensor([ids], dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids, use_cache=False, output_hidden_states=True)
            logits = out.logits[0].to(torch.float32).numpy()
            hidden = torch.stack(
                [state[0].to(torch.float32) for state in out.hidden_states]
            ).numpy()
            if hidden_states_last_is_post_norm is None:
                base = model.model(input_ids, use_cache=False)
                last = out.hidden_states[-1]
                if torch.equal(last, base.last_hidden_state):
                    hidden_states_last_is_post_norm = True
                elif torch.equal(model.model.norm(last), base.last_hidden_state):
                    hidden_states_last_is_post_norm = False
                else:
                    raise RuntimeError(
                        "unexpected hidden_states[-1]: neither pre-norm nor post-norm"
                    )

            generated = model.generate(input_ids, do_sample=False, max_new_tokens=GREEDY_TOKENS)
        assert generated.shape[1] == len(ids) + GREEDY_TOKENS, "early EOS in greedy goldens"
        golden_prompts.append(
            {
                "name": name,
                "ids": ids,
                "greedy32": [int(i) for i in generated[0, len(ids):].tolist()],
                "offset": offset,
                "length": len(ids),
            }
        )
        offset += len(ids)
        logits_blocks.append(logits)
        hidden_blocks.append(hidden)

    assert hidden_states_last_is_post_norm is not None
    golden_logits = np.concatenate(logits_blocks, axis=0).astype(np.float32)
    golden_hidden = np.concatenate(hidden_blocks, axis=1).astype(np.float32)
    assert golden_logits.shape == (offset, VOCAB)
    assert golden_hidden.shape == (N_LAYERS + 1, offset, HIDDEN)

    golden_ids = {
        "prompts": golden_prompts,
        "model_revision": MODEL_REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "hidden_states_last_is_post_norm": hidden_states_last_is_post_norm,
        "torch_num_threads": 1,
    }

    config_text = json.dumps(config_dict(), indent=2, sort_keys=True) + "\n"
    (out_dir / "config.json").write_bytes(config_text.encode("utf-8"))

    bf16_tensors = {
        name: tensor.to(torch.bfloat16).contiguous()
        for name, tensor in sorted(weights.items())
    }
    save_file(bf16_tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

    for name, tensor in sorted(weights.items()):
        np.save(out_dir / "npy" / f"{name}.npy", tensor.numpy())

    np.save(out_dir / "golden_logits.npy", golden_logits)
    np.save(out_dir / "golden_hidden.npy", golden_hidden)
    golden_text = json.dumps(golden_ids, indent=2, sort_keys=True) + "\n"
    (out_dir / "golden_ids.json").write_bytes(golden_text.encode("utf-8"))


def compare_directories(expected: Path, actual: Path) -> list[str]:
    """Return one line per missing, extra or differing file (relative paths)."""
    expected = Path(expected)
    actual = Path(actual)
    expected_files = {
        path.relative_to(expected).as_posix()
        for path in expected.rglob("*")
        if path.is_file()
    }
    actual_files = {
        path.relative_to(actual).as_posix()
        for path in actual.rglob("*")
        if path.is_file()
    }
    differences = [f"missing: {name}" for name in sorted(expected_files - actual_files)]
    differences += [f"extra: {name}" for name in sorted(actual_files - expected_files)]
    for name in sorted(expected_files & actual_files):
        if (expected / name).read_bytes() != (actual / name).read_bytes():
            differences.append(f"differs: {name}")
    return differences


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="fixture directory (default: %(default)s)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare byte-for-byte",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.check:
        generate(args.out, args.seed)
        print(f"make_tiny_model: wrote {args.out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "tiny-qwen2"
        generate(regenerated, args.seed)
        differences = compare_directories(args.out, regenerated)
    if differences:
        print(f"tiny-qwen2 fixture at {args.out} is stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("tiny-qwen2 fixture up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
