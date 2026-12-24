"""Schema and shape tests for the committed tiny Qwen2 fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"

HIDDEN = 64
INTERMEDIATE = 128
N_LAYERS = 2
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = 16
VOCAB = 512
PROMPT_LENGTHS = (("short", 16), ("medium", 64), ("long", 200))
TOTAL_POSITIONS = sum(length for _, length in PROMPT_LENGTHS)
FIXTURE_SIZE_LIMIT = 2 * 1024 * 1024


def load_config() -> dict:
    return json.loads((FIXTURE / "config.json").read_text(encoding="utf-8"))


def load_golden_ids() -> dict:
    return json.loads((FIXTURE / "golden_ids.json").read_text(encoding="utf-8"))


def tensor_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {"model.embed_tokens.weight": (VOCAB, HIDDEN)}
    for layer in range(N_LAYERS):
        prefix = f"model.layers.{layer}"
        shapes.update(
            {
                f"{prefix}.input_layernorm.weight": (HIDDEN,),
                f"{prefix}.self_attn.q_proj.weight": (N_HEADS * HEAD_DIM, HIDDEN),
                f"{prefix}.self_attn.q_proj.bias": (N_HEADS * HEAD_DIM,),
                f"{prefix}.self_attn.k_proj.weight": (N_KV_HEADS * HEAD_DIM, HIDDEN),
                f"{prefix}.self_attn.k_proj.bias": (N_KV_HEADS * HEAD_DIM,),
                f"{prefix}.self_attn.v_proj.weight": (N_KV_HEADS * HEAD_DIM, HIDDEN),
                f"{prefix}.self_attn.v_proj.bias": (N_KV_HEADS * HEAD_DIM,),
                f"{prefix}.self_attn.o_proj.weight": (HIDDEN, N_HEADS * HEAD_DIM),
                f"{prefix}.post_attention_layernorm.weight": (HIDDEN,),
                f"{prefix}.mlp.gate_proj.weight": (INTERMEDIATE, HIDDEN),
                f"{prefix}.mlp.up_proj.weight": (INTERMEDIATE, HIDDEN),
                f"{prefix}.mlp.down_proj.weight": (HIDDEN, INTERMEDIATE),
            }
        )
    shapes["model.norm.weight"] = (HIDDEN,)
    return shapes


def test_config_matches_the_fixture_contract():
    config = load_config()
    assert config["model_type"] == "qwen2"
    assert config["architectures"] == ["Qwen2ForCausalLM"]
    assert config["hidden_size"] == HIDDEN
    assert config["intermediate_size"] == INTERMEDIATE
    assert config["num_hidden_layers"] == N_LAYERS
    assert config["num_attention_heads"] == N_HEADS
    assert config["num_key_value_heads"] == N_KV_HEADS
    assert config["hidden_size"] // config["num_attention_heads"] == HEAD_DIM
    assert config["vocab_size"] == VOCAB
    assert config["max_position_embeddings"] == 512
    assert config["rms_norm_eps"] == 1e-6
    assert config["rope_theta"] == 1e6
    assert config["tie_word_embeddings"] is True
    assert config["use_sliding_window"] is False
    assert config["use_mrope"] is False


def test_safetensors_has_exact_hf_tensor_set():
    tensors = load_file(str(FIXTURE / "model.safetensors"))
    assert set(tensors) == set(tensor_shapes())
    assert "lm_head.weight" not in tensors
    for name, shape in tensor_shapes().items():
        assert tuple(tensors[name].shape) == shape, name
        assert tensors[name].dtype == torch.bfloat16, name


def test_npy_copies_match_the_bf16_weights_exactly():
    tensors = load_file(str(FIXTURE / "model.safetensors"))
    npy_files = {path.stem for path in (FIXTURE / "npy").glob("*.npy")}
    assert npy_files == set(tensors)
    for name, tensor in tensors.items():
        stored = np.load(FIXTURE / "npy" / f"{name}.npy")
        assert stored.dtype == np.float32, name
        assert np.array_equal(stored, tensor.to(torch.float32).numpy()), name


def test_golden_logits_shape_and_dtype():
    golden = np.load(FIXTURE / "golden_logits.npy")
    assert golden.dtype == np.float32
    assert golden.shape == (TOTAL_POSITIONS, VOCAB)
    assert np.isfinite(golden).all()


def test_golden_hidden_shape_and_dtype():
    golden = np.load(FIXTURE / "golden_hidden.npy")
    assert golden.dtype == np.float32
    assert golden.shape == (N_LAYERS + 1, TOTAL_POSITIONS, HIDDEN)
    assert np.isfinite(golden).all()


def test_golden_ids_prompts_and_offsets():
    golden = load_golden_ids()
    assert golden["model_revision"] == "tiny-seed1234"
    assert golden["torch"] == torch.__version__.split("+", 1)[0]
    assert golden["transformers"] == transformers.__version__
    assert isinstance(golden["hidden_states_last_is_post_norm"], bool)

    prompts = golden["prompts"]
    assert [prompt["name"] for prompt in prompts] == ["short", "medium", "long"]
    offset = 0
    for (name, length), prompt in zip(PROMPT_LENGTHS, prompts):
        assert prompt["length"] == length
        assert prompt["offset"] == offset
        assert len(prompt["ids"]) == length
        assert all(0 <= token < VOCAB for token in prompt["ids"])
        assert len(prompt["greedy32"]) == 32
        assert all(0 <= token < VOCAB for token in prompt["greedy32"])
        offset += length
    assert offset == TOTAL_POSITIONS


def test_fixture_directory_is_small_enough():
    total = sum(path.stat().st_size for path in FIXTURE.rglob("*") if path.is_file())
    assert total < FIXTURE_SIZE_LIMIT, f"fixture is {total} bytes"
