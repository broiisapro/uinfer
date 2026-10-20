"""Chat-template goldens for ``Chat.TemplateMatchesHF`` (FR-1.16).

Builds three conversations with the pinned Qwen2.5-0.5B-Instruct tokenizer and
chat template, offline:

- ``single-turn``: a user message, exercising the default system prompt;
- ``system-two-turns``: a system message plus a two-turn user/assistant history;
- ``non-ascii``: CJK, accented Latin and an emoji, exercising UTF-8 handling.

The rendered prompt is tokenized by Hugging Face with
``apply_chat_template(..., add_generation_prompt=True, tokenize=True)`` using
the committed ``tokenizer.json`` and ``tokenizer_config.json``. ``--check``
regenerates the record and compares it byte-for-byte with the committed
``tests/fixtures/chat/chat_golden.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from transformers import PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "qwen2.5-instruct"
TOKENIZER_PATH = REPO_ROOT / "tests" / "fixtures" / "qwen2.5-tokenizer" / "tokenizer.json"
CONFIG_PATH = FIXTURE_DIR / "tokenizer_config.json"
GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "chat" / "chat_golden.json"

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKENIZER_CONFIG_SHA256 = "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"

CONVERSATIONS = [
    {
        "name": "single-turn",
        "messages": [
            {"role": "user", "content": "What is the capital of Canada?"},
        ],
    },
    {
        "name": "system-two-turns",
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Name the largest planet in the solar system."},
            {"role": "assistant", "content": "Jupiter."},
            {"role": "user", "content": "How many moons does it have?"},
        ],
    },
    {
        "name": "non-ascii",
        "messages": [
            {"role": "user", "content": "请用一句中文介绍渥太华。Café, naïve — déjà vu. 🍁"},
        ],
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tokenizer() -> PreTrainedTokenizerFast:
    if sha256_file(CONFIG_PATH) != TOKENIZER_CONFIG_SHA256:
        raise SystemExit(
            f"chat_golden: {CONFIG_PATH.name} does not match the pinned sha256"
        )
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER_PATH))
    tokenizer.chat_template = config["chat_template"]
    return tokenizer


def build_record() -> dict:
    tokenizer = load_tokenizer()
    conversations = []
    for conversation in CONVERSATIONS:
        ids = tokenizer.apply_chat_template(
            conversation["messages"],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        conversations.append(
            {
                "name": conversation["name"],
                "messages": conversation["messages"],
                "ids": list(ids),
            }
        )
    return {
        "schema": 1,
        "tokenizer": {
            "repo": REPO,
            "revision": REVISION,
            "tokenizer_sha256": sha256_file(TOKENIZER_PATH),
            "tokenizer_config_sha256": sha256_file(CONFIG_PATH),
        },
        "conversations": conversations,
    }


def render(record: dict) -> str:
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate and compare with the committed golden instead of writing it",
    )
    args = parser.parse_args(argv)

    text = render(build_record())
    if args.check:
        if not GOLDEN_PATH.is_file():
            print(f"chat_golden: missing {GOLDEN_PATH}", file=sys.stderr)
            return 1
        if GOLDEN_PATH.read_text(encoding="utf-8") != text:
            print("chat_golden: committed chat_golden.json is stale", file=sys.stderr)
            return 1
        print("chat_golden: committed chat_golden.json matches")
        return 0
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(text, encoding="utf-8")
    print(f"chat_golden: wrote {GOLDEN_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
