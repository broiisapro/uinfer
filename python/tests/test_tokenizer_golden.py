"""Schema, coverage and reproducibility tests for the tokenizer corpora.

The corpora are committed: ``tests/fixtures/tokenizer/golden.jsonl``
(hand-written edge cases, multilingual sentences and WikiText-2 test
excerpt lines/paragraphs) and ``tests/fixtures/tokenizer/fuzz.jsonl``
(seeded random strings). One ``{"text": ..., "ids": [...]}`` record per
line; ids come from Hugging Face ``tokenizers`` on the committed Qwen2.5
``tokenizer.json``. No test downloads anything.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from uinfer_validate import tokenizer_golden as tg

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
GOLDEN = FIXTURES / "tokenizer" / "golden.jsonl"
FUZZ = FIXTURES / "tokenizer" / "fuzz.jsonl"
NAMED = FIXTURES / "tokenizer" / "named_cases.json"
TOKENIZER_DIR = FIXTURES / "qwen2.5-tokenizer"
TOKENIZER_JSON = TOKENIZER_DIR / "tokenizer.json"
LICENSE = TOKENIZER_DIR / "LICENSE"
EXCERPT = FIXTURES / "wikitext2_test_excerpt.txt"

TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line:
            records.append(json.loads(line))
    return records


def assert_record_schema(record: dict) -> None:
    assert set(record) == {"text", "ids"}
    assert isinstance(record["text"], str)
    assert isinstance(record["ids"], list)
    for token_id in record["ids"]:
        assert isinstance(token_id, int)
        assert not isinstance(token_id, bool)
        assert 0 <= token_id < 151936


def test_committed_tokenizer_is_the_pinned_file_and_licensed():
    assert TOKENIZER_JSON.is_file()
    assert sha256_of(TOKENIZER_JSON) == TOKENIZER_SHA256
    assert LICENSE.is_file()
    license_text = LICENSE.read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0" in license_text


def test_golden_corpus_schema_minimum_and_uniqueness():
    assert GOLDEN.is_file()
    records = load_jsonl(GOLDEN)
    assert len(records) >= 2000
    for record in records:
        assert_record_schema(record)
    texts = [record["text"] for record in records]
    assert len(set(texts)) == len(texts)


def test_golden_corpus_covers_the_required_edge_case_classes():
    texts = [record["text"] for record in load_jsonl(GOLDEN)]
    text_set = set(texts)
    required = [
        # contractions in all cases
        "it's",
        "IT'S",
        "DON'T",
        "We'Ll",
        "I'M",
        "DoN'T",
        # digit runs
        "2026",
        "1234567890",
        "3.14159",
        "\u0661\u0662\u0663",
        "\u0967\u0968\u0969",
        # whitespace runs before words and at end of text
        "a   b",
        "a  b",
        "trailing   ",
        "x   ",
        "  leading",
        # NBSP and ideographic space
        "a\u00a0b",
        "a\u3000b",
        # \r\n runs
        "\r\n\r\n",
        "line1\r\nline2\r\nline3",
        "x  \n",
        # tabs
        "\t\t",
        "a\t\tb",
        # punctuation runs
        "?!?!",
        "!!!???",
        "...",
        # combining marks
        "e\u0301",
        "n\u0303",
        "a\u0323\u0302",
        # NFC/NFD pairs
        "caf\u00e9",
        "cafe\u0301",
        "\u00c5ngstr\u00f6m",
        "A\u030angstr\u00f6m",
        # emoji including ZWJ sequences
        "\U0001f600",
        "\U0001f469\u200d\U0001f4bb",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
        "\U0001f1e8\U0001f1e6",
        # CJK, Arabic, Devanagari
        "\u4f60\u597d\u4e16\u754c",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        # special tokens embedded in text
        "abc<|endoftext|>def",
        "<|im_start|>user\nhello<|im_end|>",
        "prefix <|endoftext|> suffix",
    ]
    missing = [item for item in required if item not in text_set]
    assert not missing, f"golden corpus is missing: {missing!r}"


def test_golden_corpus_contains_the_wikitext_excerpt_lines():
    excerpt_lines = [line for line in EXCERPT.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert excerpt_lines
    texts = {record["text"] for record in load_jsonl(GOLDEN)}
    missing = [line for line in excerpt_lines if line not in texts]
    assert not missing, f"{len(missing)} WikiText excerpt lines missing; first: {missing[0]!r}"


def test_golden_ids_match_the_reference_tokenizer_on_a_sample():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    records = load_jsonl(GOLDEN)
    sample = records[::131]
    assert len(sample) >= 20
    for record in sample:
        expected = list(tokenizer.encode(record["text"], add_special_tokens=False).ids)
        assert expected == record["ids"], record["text"]


def test_fuzz_corpus_schema_and_count():
    assert FUZZ.is_file()
    records = load_jsonl(FUZZ)
    assert len(records) == tg.DEFAULT_FUZZ_N
    for record in records:
        assert_record_schema(record)


def test_fuzz_seed_8_produces_a_different_corpus_than_seed_7():
    seed7 = tg.fuzz_texts(7, 200)
    seed8 = tg.fuzz_texts(8, 200)
    assert seed7 != seed8
    assert len(seed7) == len(seed8) == 200


def test_named_cases_schema_and_reference_ids():
    cases = json.loads(NAMED.read_text(encoding="utf-8"))
    assert set(cases) == {
        "contractions",
        "digits",
        "trailing_whitespace",
        "special_tokens",
        "nfc_before_split",
    }
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    for section in ("contractions", "digits", "trailing_whitespace"):
        assert cases[section], section
        for entry in cases[section]:
            assert_record_schema(entry)
            expected = list(tokenizer.encode(entry["text"], add_special_tokens=False).ids)
            assert expected == entry["ids"], entry["text"]

    assert cases["special_tokens"]
    for entry in cases["special_tokens"]:
        assert set(entry) == {"text", "ids_special", "ids_plain"}
        assert entry["ids_special"] != entry["ids_plain"], (
            f"special parsing does not change the ids of {entry['text']!r}"
        )
        expected = list(tokenizer.encode(entry["text"], add_special_tokens=False).ids)
        assert expected == entry["ids_special"], entry["text"]

    assert cases["nfc_before_split"]
    for entry in cases["nfc_before_split"]:
        assert set(entry) == {"text", "nfc", "ids"}
        assert entry["text"] != entry["nfc"], "the pair must actually be a normalization change"
        for spelling in (entry["text"], entry["nfc"]):
            expected = list(tokenizer.encode(spelling, add_special_tokens=False).ids)
            assert expected == entry["ids"], spelling


def test_named_cases_use_the_named_classic_bug_inputs():
    cases = json.loads(NAMED.read_text(encoding="utf-8"))
    contractions = {entry["text"] for entry in cases["contractions"]}
    assert {"DON'T", "We'Ll", "I'M"} <= contractions
    digits = {entry["text"] for entry in cases["digits"]}
    assert {"2026", "3.14159"} <= digits
    whitespace = {entry["text"] for entry in cases["trailing_whitespace"]}
    assert {"a   b", "x  \n"} <= whitespace


def test_check_mode_regenerates_all_committed_files_byte_identically():
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))
    assert tg.check_committed(tokenizer) == 0


def test_committed_texts_are_valid_utf8():
    for path in (GOLDEN, FUZZ, NAMED):
        path.read_bytes().decode("utf-8")
