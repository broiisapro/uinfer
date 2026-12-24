"""Format and content tests for scripts/models.lock."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = REPO_ROOT / "scripts" / "models.lock"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")

EXPECTED = {
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "model.safetensors"): (
        "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
        988097824,
    ),
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "config.json"): (
        "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
        681,
    ),
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "generation_config.json"): (
        "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
        138,
    ),
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "tokenizer.json"): (
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        7031645,
    ),
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "tokenizer_config.json"): (
        "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
        7228,
    ),
    ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "LICENSE"): (
        "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        11343,
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "model.safetensors"): (
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        988097824,
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "config.json"): (
        "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
        659,
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "generation_config.json"): (
        "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        242,
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "tokenizer.json"): (
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        7031645,
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "tokenizer_config.json"): (
        "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        7305,
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "LICENSE"): (
        "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        11343,
    ),
    ("microsoft/VibeVoice-Realtime-0.5B", "6bce5f06044837fe6d2c5d7a71a84f0416bd57e4", "model.safetensors"): (
        "7758b150b8139deb48ac1ff6f181f745c8fedd5511232fd974b3eb217d83b514",
        2035332888,
    ),
    ("microsoft/VibeVoice-Realtime-0.5B", "6bce5f06044837fe6d2c5d7a71a84f0416bd57e4", "config.json"): (
        "caee2691e790b04054bbe14a753b40149fa7c0c16fadb58d9adf5412343dcf57",
        2117,
    ),
    ("microsoft/VibeVoice-Realtime-0.5B", "6bce5f06044837fe6d2c5d7a71a84f0416bd57e4", "README.md"): (
        "c409631105ca563f0b34e439494ab395dc8ded6bf55d26d5b87e155dd698c8dc",
        10160,
    ),
    ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-2-raw-v1/test-00000-of-00001.parquet"): (
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
        732610,
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "model.safetensors"): (
        "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
        3087467144,
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "config.json"): (
        "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
        660,
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "generation_config.json"): (
        "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        242,
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "tokenizer.json"): (
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        7031645,
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "tokenizer_config.json"): (
        "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        7305,
    ),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "LICENSE"): (
        "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        11343,
    ),
    ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "wikitext-2-raw-v1/train-00000-of-00001.parquet"): (
        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
        6357543,
    ),
}


def read_records() -> list[tuple[str, str, str, str, int]]:
    records = []
    for line in LOCK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        repo, revision, file, sha256, size = line.split("|")
        records.append((repo, revision, file, sha256, int(size)))
    return records


def test_lock_has_exactly_the_pinned_records():
    records = read_records()
    assert len(records) == len(EXPECTED)
    for repo, revision, file, sha256, size in records:
        assert (repo, revision, file) in EXPECTED
        expected_sha, expected_size = EXPECTED[(repo, revision, file)]
        assert sha256 == expected_sha
        assert size == expected_size


def test_lock_fields_are_well_formed():
    for repo, revision, file, sha256, size in read_records():
        assert "/" in repo and " " not in repo
        assert REVISION_RE.fullmatch(revision), revision
        assert file and " " not in file
        assert SHA256_RE.fullmatch(sha256), sha256
        assert size > 0


def test_no_duplicate_repo_file_pairs():
    pairs = [(repo, file) for repo, _, file, _, _ in read_records()]
    assert len(pairs) == len(set(pairs))
