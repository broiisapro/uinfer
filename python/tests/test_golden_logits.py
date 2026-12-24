"""``golden_logits.py`` helpers that need no model."""

from __future__ import annotations

import json

from uinfer_validate import golden_logits


def test_a_run_without_hidden_keeps_the_committed_hidden_records():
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
