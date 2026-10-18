"""Schema and reproducibility tests for the WikiText-2 test excerpt.

The tokenizer test reads a locally available copy of the pinned Qwen
``tokenizer.json`` (committed fixture first, then downloaded caches); no test
downloads anything.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
EXCERPT = FIXTURES / "wikitext2_test_excerpt.txt"
MANIFEST = FIXTURES / "wikitext2_test_excerpt.manifest.json"
LICENSE = FIXTURES / "LICENSE.wikitext2.txt"
LOCK_PATH = REPO_ROOT / "scripts" / "models.lock"

N_TOKENS_USED = 8192
DATASET_REPO = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
DATASET_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B"
TOKENIZER_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def excerpt_text() -> str:
    return EXCERPT.read_bytes().decode("utf-8")


def test_excerpt_and_license_exist():
    assert EXCERPT.is_file()
    assert MANIFEST.is_file()
    assert LICENSE.is_file()
    assert "CC BY-SA 3.0" in LICENSE.read_text(encoding="utf-8")


def test_manifest_pins_the_source_and_tokenizer():
    manifest = load_manifest()
    assert manifest["source"] == {
        "repo": DATASET_REPO,
        "revision": DATASET_REVISION,
        "file": DATASET_FILE,
        "sha256": DATASET_SHA256,
    }
    assert manifest["tokenizer"] == {
        "repo": TOKENIZER_REPO,
        "revision": TOKENIZER_REVISION,
        "file": "tokenizer.json",
        "sha256": TOKENIZER_SHA256,
    }
    assert manifest["join_string"] == "\n\n"
    assert manifest["n_tokens_used"] == N_TOKENS_USED
    assert manifest["total_tokens"] >= manifest["n_tokens_used"]


def test_manifest_matches_models_lock():
    lock_records = {}
    for line in LOCK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        repo, revision, file, sha256, size = line.split("|")
        lock_records[(repo, file)] = (revision, sha256, int(size))
    manifest = load_manifest()
    assert lock_records[(DATASET_REPO, DATASET_FILE)] == (
        DATASET_REVISION,
        DATASET_SHA256,
        732610,
    )
    assert lock_records[(TOKENIZER_REPO, "tokenizer.json")] == (
        TOKENIZER_REVISION,
        TOKENIZER_SHA256,
        7031645,
    )
    assert manifest["source"]["sha256"] == DATASET_SHA256
    assert manifest["tokenizer"]["sha256"] == TOKENIZER_SHA256


def test_excerpt_bytes_match_the_manifest():
    manifest = load_manifest()
    payload = EXCERPT.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == manifest["text_sha256"]
    text = payload.decode("utf-8")
    assert len(text) == manifest["char_range"][1]
    assert manifest["char_range"][0] == 0
    assert text.endswith("\n")


def _find_pinned_tokenizer() -> Path | None:
    candidates = [REPO_ROOT / "tests" / "fixtures" / "qwen2.5-tokenizer" / "tokenizer.json"]
    model_dir = os.environ.get("UINFER_MODEL_DIR")
    if model_dir:
        candidates.append(Path(model_dir) / "Qwen2.5-0.5B" / "tokenizer.json")
    candidates.append(Path.home() / ".cache" / "uinfer-models" / "Qwen2.5-0.5B" / "tokenizer.json")
    candidates.append(Path.home() / ".cache" / "uinfer-fixtures" / TOKENIZER_SHA256)
    for candidate in candidates:
        if candidate.is_file() and sha256_of(candidate) == TOKENIZER_SHA256:
            return candidate
    return None


def test_pinned_tokenizer_reproduces_the_excerpt_token_count():
    committed = REPO_ROOT / "tests" / "fixtures" / "qwen2.5-tokenizer" / "tokenizer.json"
    tokenizer_path = _find_pinned_tokenizer()
    assert tokenizer_path is not None, "the committed tokenizer fixture must be present"
    assert tokenizer_path == committed, "the committed fixture must be the one used"

    manifest = load_manifest()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = tokenizer.encode(excerpt_text(), add_special_tokens=False).ids
    assert len(ids) == manifest["total_tokens"]
    assert manifest["n_tokens_used"] == N_TOKENS_USED
    assert len(ids) >= manifest["n_tokens_used"]
