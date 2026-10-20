"""Tests for the committed ChatML golden record and its generator."""

from __future__ import annotations

import json

from uinfer_validate import chat_golden


def test_committed_golden_is_current(capsys):
    assert chat_golden.main(["--check"]) == 0
    assert "matches" in capsys.readouterr().out


def test_three_conversations_match_the_pinned_template():
    record = json.loads(chat_golden.GOLDEN_PATH.read_text(encoding="utf-8"))
    assert record["schema"] == 1
    assert record["tokenizer"]["revision"] == chat_golden.REVISION
    assert record["tokenizer"]["tokenizer_config_sha256"] == (
        chat_golden.TOKENIZER_CONFIG_SHA256
    )
    names = [conversation["name"] for conversation in record["conversations"]]
    assert names == ["single-turn", "system-two-turns", "non-ascii"]

    tokenizer = chat_golden.load_tokenizer()
    for conversation in record["conversations"]:
        ids = tokenizer.apply_chat_template(
            conversation["messages"],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        assert conversation["ids"] == list(ids)


def test_golden_covers_system_and_non_ascii_content():
    record = json.loads(chat_golden.GOLDEN_PATH.read_text(encoding="utf-8"))
    conversations = {item["name"]: item for item in record["conversations"]}
    assert conversations["system-two-turns"]["messages"][0]["role"] == "system"
    assert conversations["single-turn"]["messages"][0]["role"] == "user"
    text = "".join(
        message["content"] for message in conversations["non-ascii"]["messages"]
    )
    assert any(ord(character) > 127 for character in text)
