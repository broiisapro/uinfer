"""Schema and cross-consistency tests for the committed real-model summaries.

Nothing here loads the checkpoint: the tests validate the committed fixtures and
how ``golden_logits.py`` and ``ppl_ref.py`` make and compare them, on a small
stand-in model, so they stay fast and hermetic.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "qwen-parity"
PROMPTS_PATH = FIXTURES / "prompts.json"
SUMMARY_PATH = FIXTURES / "goldens_summary.json"
PPL_PATH = FIXTURES / "hf_ppl.json"
LOCK_PATH = REPO_ROOT / "scripts" / "models.lock"

VOCAB = 151936
HIDDEN = 896
N_LAYERS = 24
PINNED_TORCH = "2.14.1"
PINNED_TRANSFORMERS = "5.20.1"
PINNED_TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
PINNED_CONFIG_SHA256 = "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b"
PROMPT_LENGTHS = {"prose": 16, "python": 64, "mixed": 256}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@pytest.fixture(scope="module")
def prompts_doc() -> dict:
    return load(PROMPTS_PATH)


@pytest.fixture(scope="module")
def summary() -> dict:
    return load(SUMMARY_PATH)


@pytest.fixture(scope="module")
def ppl() -> dict:
    return load(PPL_PATH)


def test_prompts_schema(prompts_doc):
    assert prompts_doc["schema"] == 1
    assert prompts_doc["tokenizer"]["sha256"] == PINNED_TOKENIZER_SHA256
    assert prompts_doc["tokenizer"]["repo"] == "Qwen/Qwen2.5-0.5B"
    names = [prompt["name"] for prompt in prompts_doc["prompts"]]
    assert names == ["prose", "python", "mixed"]
    for prompt in prompts_doc["prompts"]:
        assert prompt["text"].strip()
        assert prompt["n_tokens"] == PROMPT_LENGTHS[prompt["name"]]
        assert len(prompt["ids"]) == prompt["n_tokens"]
        assert all(isinstance(token, int) and 0 <= token < VOCAB for token in prompt["ids"])


@pytest.mark.parametrize("name,expected_length", sorted(PROMPT_LENGTHS.items()))
def test_goldens_summary_schema(summary, prompts_doc, name, expected_length):
    assert summary["schema"] == 1
    assert summary["hidden_states_last_is_post_norm"] is True
    model = summary["model"]
    assert model["repo"] == "Qwen/Qwen2.5-0.5B"
    assert model["revision"] == "060db6499f32faf8b98477b0a26969ef7d8b9987"
    assert model["config_sha256"] == PINNED_CONFIG_SHA256
    assert model["tokenizer_sha256"] == PINNED_TOKENIZER_SHA256
    assert is_sha256(model["weights_sha256"])
    assert model["dtype"] == "float32"
    assert model["device"] == "cpu"
    assert model["attn_implementation"] == "eager"
    assert model["torch_use_deterministic_algorithms"] is True
    assert summary["environment"]["torch"] == PINNED_TORCH
    assert summary["environment"]["transformers"] == PINNED_TRANSFORMERS
    assert summary["goldens_dir"].endswith(PINNED_CONFIG_SHA256)

    prompt = next(item for item in summary["prompts"] if item["name"] == name)
    assert prompt["n_tokens"] == expected_length
    committed_ids = next(
        item["ids"] for item in prompts_doc["prompts"] if item["name"] == name
    )
    assert prompt["ids"] == committed_ids
    assert len(prompt["greedy32"]) == 32
    assert all(isinstance(token, int) and 0 <= token < VOCAB for token in prompt["greedy32"])
    assert len(prompt["greedy_top2_margin"]) == 32
    assert all(margin >= 0.0 for margin in prompt["greedy_top2_margin"])
    assert len(prompt["top5_ids"]) == expected_length
    assert len(prompt["top5_logits"]) == expected_length
    for row_ids, row_logits in zip(prompt["top5_ids"], prompt["top5_logits"]):
        assert len(row_ids) == 5 and len(row_logits) == 5
        assert all(isinstance(token, int) and 0 <= token < VOCAB for token in row_ids)
        assert row_logits == sorted(row_logits, reverse=True)

    logits = prompt["logits"]
    assert logits["shape"] == [expected_length, VOCAB]
    assert logits["dtype"] == "float32"
    assert logits["file"] == f"{name}.npy"
    assert is_sha256(logits["sha256"])
    hidden = prompt["hidden"]
    assert hidden["shape"] == [N_LAYERS + 1, expected_length, HIDDEN]
    assert hidden["dtype"] == "float32"
    assert hidden["file"] == f"{name}.hidden.npy"
    assert is_sha256(hidden["sha256"])


def test_summary_ids_match_prompts(summary, prompts_doc):
    summary_ids = {prompt["name"]: prompt["ids"] for prompt in summary["prompts"]}
    prompt_ids = {prompt["name"]: prompt["ids"] for prompt in prompts_doc["prompts"]}
    assert summary_ids == prompt_ids


def test_summary_pins_match_models_lock(summary):
    records = {}
    for line in LOCK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        repo, revision, file, sha256, size = line.split("|")
        records[(repo, file)] = (revision, sha256, int(size))
    model = summary["model"]
    assert records[(model["repo"], "config.json")] == (
        model["revision"],
        model["config_sha256"],
        681,
    )
    assert records[(model["repo"], "tokenizer.json")][1] == model["tokenizer_sha256"]
    assert records[(model["repo"], "model.safetensors")][1] == model["weights_sha256"]


def test_ppl_record_schema(ppl):
    assert ppl["schema"] == 1
    assert ppl["value"] > 0.0
    assert ppl["mean_nll"] > 0.0
    assert ppl["n_scored"] == 16 * 511
    assert ppl["n_tokens"] == 8192
    assert ppl["windows"] == 16
    assert ppl["window_tokens"] == 512
    assert ppl["stride"] == 512
    assert ppl["natural_log"] is True
    assert "context-only" in ppl["scoring"]
    assert ppl["model"]["repo"] == "Qwen/Qwen2.5-0.5B"
    assert ppl["model"]["revision"] == "060db6499f32faf8b98477b0a26969ef7d8b9987"
    assert ppl["model"]["config_sha256"] == PINNED_CONFIG_SHA256
    assert ppl["model"]["tokenizer_sha256"] == PINNED_TOKENIZER_SHA256
    assert ppl["environment"]["torch"] == PINNED_TORCH
    assert ppl["excerpt"]["file"] == "wikitext2_test_excerpt.txt"
    assert is_sha256(ppl["excerpt"]["sha256"])
    assert abs(np.exp(ppl["mean_nll"]) - ppl["value"]) < 1e-9 * ppl["value"]


def test_ppl_excerpt_sha256_matches_the_committed_file(ppl):
    excerpt = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"
    digest = hashlib.sha256(excerpt.read_bytes()).hexdigest()
    assert digest == ppl["excerpt"]["sha256"]


def test_a_run_without_hidden_keeps_the_committed_hidden_records():
    from uinfer_validate import golden_logits

    def summary(sha256: str, **hidden) -> dict:
        prompt = {"name": "prose", **hidden, "logits": {"file": "prose.npy", "sha256": sha256}}
        return {"model": {"weights_sha256": "w"}, "prompts": [prompt]}

    records = {"hidden_shape": [25, 16, 896], "hidden": {"file": "prose.hidden.npy"}}
    committed = summary("a", **records)

    fresh = summary("a")
    golden_logits.keep_hidden_records(committed, fresh)
    # Compared as text: the order counts, or the committed file changes anyway.
    assert json.dumps(fresh) == json.dumps(committed)

    # Other logits, or other weights: the old states no longer belong to them.
    changed = summary("b")
    golden_logits.keep_hidden_records(committed, changed)
    assert changed == summary("b")
    other = summary("a")
    other["model"]["weights_sha256"] = "x"
    golden_logits.keep_hidden_records(committed, other)
    assert "hidden" not in other["prompts"][0]

    # A run that made its own keeps its own.
    own = summary("a", hidden={"file": "new"}, hidden_shape=[1])
    golden_logits.keep_hidden_records(committed, own)
    assert own["prompts"][0]["hidden"] == {"file": "new"}


def test_only_the_committed_model_writes_the_committed_summary(tmp_path):
    from uinfer_validate import golden_logits

    committed = load(SUMMARY_PATH)["model"]["repo"]
    assert golden_logits.summary_path(committed, tmp_path) == SUMMARY_PATH
    other = golden_logits.summary_path("Qwen/Qwen2.5-1.5B-Instruct", tmp_path)
    assert other == tmp_path / "goldens_summary.json"


# The scripts below make the numbers every check compares the engine with. They
# run on a small stand-in here; the real model is not needed.


@pytest.fixture(scope="module")
def tiny_model():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    model = Qwen2ForCausalLM.from_pretrained(
        REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2", dtype=torch.float32, attn_implementation="eager"
    )
    return model.eval()


def test_perplexity_scores_each_token_from_the_one_before_it(monkeypatch):
    from uinfer_validate import ppl_ref

    monkeypatch.setattr(ppl_ref, "WINDOW_TOKENS", 8)
    monkeypatch.setattr(ppl_ref, "N_WINDOWS", 3)
    table = torch.randn(11, 11, generator=torch.Generator().manual_seed(3)) * 3
    # The next-token scores depend on the current token only.
    model = lambda ids, use_cache: SimpleNamespace(logits=table[ids])  # noqa: E731
    ids = torch.randint(0, 11, (24,), generator=torch.Generator().manual_seed(4)).tolist()

    total, scored = 0.0, 0
    for start in (0, 8, 16):
        for position in range(start + 1, start + 8):
            row = table[ids[position - 1]].double()
            total -= float(row[ids[position]] - torch.logsumexp(row, 0))
            scored += 1
    result = ppl_ref.compute_ppl(model, ids)
    assert result["n_scored"] == scored == 21
    assert result["value"] == pytest.approx(math.exp(total / scored), rel=1e-6)

    with pytest.raises(SystemExit, match="window 2 is short"):
        ppl_ref.compute_ppl(model, ids[:-1])


def test_a_changed_perplexity_record_is_reported(ppl):
    from uinfer_validate import ppl_ref

    assert ppl_ref.compare_record(ppl, ppl) == []
    for key in ("n_scored", "n_tokens", "windows", "window_tokens", "stride"):
        assert len(ppl_ref.compare_record({**ppl, key: ppl[key] + 1}, ppl)) == 1
    assert len(ppl_ref.compare_record({**ppl, "value": ppl["value"] * (1 + 1e-5)}, ppl)) == 1
    assert len(ppl_ref.compare_record({**ppl, "value": None}, ppl)) == 1
    assert ppl_ref.compare_record({**ppl, "excerpt": {"sha256": "0"}}, ppl) == ["excerpt.sha256"]


def test_prompt_golden_matches_a_plain_greedy_loop(tiny_model):
    from uinfer_validate import golden_logits

    prompt = {"name": "p", "kind": "text", "ids": [5, 90, 17, 300]}
    result = golden_logits.prompt_golden(tiny_model, prompt, top_k=3, greedy_tokens=6, want_hidden=True)

    ids, greedy, margins = list(prompt["ids"]), [], []
    with torch.no_grad():
        logits = tiny_model(torch.tensor([ids])).logits[0]
        for _ in range(6):
            scores = tiny_model(torch.tensor([ids])).logits[0, -1]
            best = torch.topk(scores, 2)
            greedy.append(int(best.indices[0]))
            margins.append(float(best.values[0] - best.values[1]))
            ids.append(greedy[-1])
        head = tiny_model.lm_head(torch.from_numpy(result["hidden_npy"][-1]))
    np.testing.assert_array_equal(result["logits_npy"], logits.numpy())
    assert result["greedy32"] == greedy
    np.testing.assert_allclose(result["greedy_top2_margin"], margins, atol=1e-4)
    assert [row[0] for row in result["top5_ids"]] == logits.argmax(-1).tolist()
    # One state per layer and the embedding; the last one is after the final norm.
    assert result["hidden_shape"] == [3, 4, 64]
    np.testing.assert_allclose(head.numpy(), result["logits_npy"], atol=1e-5)


def test_prompt_that_ends_early_is_refused(tiny_model, monkeypatch):
    from uinfer_validate import golden_logits

    prompt = {"name": "p", "kind": "text", "ids": [5, 90, 17, 300]}
    first = golden_logits.prompt_golden(tiny_model, prompt, 1, 1, False)["greedy32"][0]
    monkeypatch.setattr(tiny_model.generation_config, "eos_token_id", first)
    with pytest.raises(SystemExit, match="early EOS"):
        golden_logits.prompt_golden(tiny_model, prompt, 1, 6, False)


def test_a_changed_summary_is_reported(summary):
    from uinfer_validate import golden_logits

    assert golden_logits.compare_summary(summary, summary) == []
    name = summary["prompts"][0]["name"]

    def differences(change) -> list[str]:
        committed = copy.deepcopy(summary)
        change(committed["prompts"][0])
        return golden_logits.compare_summary(committed, summary)

    def nudge(key):
        def change(prompt):
            values = np.asarray(prompt[key])
            values.flat[-1] += 1e-3
            prompt[key] = values.tolist()

        return change

    assert differences(lambda prompt: prompt["ids"].append(1)) == [f"{name}.ids"]
    assert differences(lambda prompt: prompt["greedy32"].reverse()) == [f"{name}.greedy32"]
    assert differences(nudge("greedy_top2_margin")) == [f"{name}.greedy_top2_margin"]
    assert differences(nudge("top5_logits")) == [f"{name}.top5_logits"]
    assert differences(lambda prompt: prompt["top5_ids"].reverse()) == [f"{name}.top5_ids"]
    assert differences(lambda prompt: prompt.pop("top5_logits")) == [f"{name}.top5_logits"]
    # A prompt of another length is a difference, not a crash.
    assert differences(lambda prompt: prompt["top5_logits"].pop()) == [f"{name}.top5_logits"]
    assert differences(lambda prompt: prompt["greedy_top2_margin"].pop()) == [f"{name}.greedy_top2_margin"]
    assert differences(lambda prompt: prompt.update(name="other")) == ["prompt names"]


def test_goldens_on_disk_are_checked(tmp_path):
    from uinfer_validate import golden_logits

    record = golden_logits.write_array_npy(tmp_path / "a.npy", np.arange(6, dtype=np.float32))
    committed = {"prompts": [{"name": "a", "logits": record}]}
    assert golden_logits.check_goldens_on_disk(tmp_path, committed) == []
    np.save(tmp_path / "a.npy", np.zeros(6, dtype=np.float32))
    assert "differs" in golden_logits.check_goldens_on_disk(tmp_path, committed)[0]
    (tmp_path / "a.npy").unlink()
    assert "missing" in golden_logits.check_goldens_on_disk(tmp_path, committed)[0]


def test_only_the_pinned_model_files_are_accepted(tmp_path, monkeypatch):
    from uinfer_validate import golden_logits

    names = ("config.json", "tokenizer.json", "model.safetensors")
    for name in names:
        (tmp_path / name).write_text(name, encoding="utf-8")
    lines = [
        f"some/model|rev1|{name}|{hashlib.sha256(name.encode()).hexdigest()}|{len(name)}" for name in names
    ]
    lock = tmp_path / "models.lock"
    lock.write_text("# comment\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(golden_logits, "LOCK_PATH", lock)
    identity = golden_logits.verify_model(tmp_path)
    assert (identity["repo"], identity["revision"]) == ("some/model", "rev1")

    (tmp_path / "model.safetensors").write_text("other weights", encoding="utf-8")
    with pytest.raises(SystemExit, match="model.safetensors sha256"):
        golden_logits.verify_model(tmp_path)
    (tmp_path / "config.json").write_text("other model", encoding="utf-8")
    with pytest.raises(SystemExit, match="unpinned revision"):
        golden_logits.verify_model(tmp_path)
    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(SystemExit, match="is missing"):
        golden_logits.verify_model(tmp_path)


def test_stale_prompt_ids_are_refused(tmp_path, monkeypatch, prompts_doc):
    from uinfer_validate import golden_logits

    tokenizer = REPO_ROOT / "tests" / "fixtures" / "qwen2.5-tokenizer"
    assert golden_logits.load_prompts(tokenizer) == prompts_doc["prompts"]
    stale = copy.deepcopy(prompts_doc)
    stale["prompts"][1]["ids"][0] += 1
    path = tmp_path / "prompts.json"
    path.write_text(json.dumps(stale), encoding="utf-8")
    monkeypatch.setattr(golden_logits, "PROMPTS_PATH", path)
    with pytest.raises(SystemExit, match="fixture is stale"):
        golden_logits.load_prompts(tokenizer)
