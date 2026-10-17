"""Build the committed WikiText-2 test excerpt and its manifest.

Downloads the pinned ``Salesforce/wikitext`` test parquet and the pinned
Qwen2.5 ``tokenizer.json`` (both verified against ``scripts/models.lock``),
joins the parquet ``text`` column with ``"\\n\\n"``, and writes:

- ``tests/fixtures/wikitext2_test_excerpt.txt``: the shortest prefix of the
  joined text that ends at a line boundary and holds at least 8,192 tokens.
- ``tests/fixtures/wikitext2_test_excerpt.manifest.json``: source, hashes,
  character range, token counts and the tokenizer identity.
- ``tests/fixtures/LICENSE.wikitext2.txt``: CC BY-SA 3.0 attribution.

Only the test split is touched. Downloads are cached, content-addressed by
sha256, under ``$UINFER_FIXTURE_CACHE`` (default ``~/.cache/uinfer-fixtures``).
Run with ``--check`` to rebuild in memory and compare with the committed files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
LOCK_PATH = REPO_ROOT / "scripts" / "models.lock"

EXCERPT_NAME = "wikitext2_test_excerpt.txt"
MANIFEST_NAME = "wikitext2_test_excerpt.manifest.json"
LICENSE_NAME = "LICENSE.wikitext2.txt"

DATASET_REPO = "Salesforce/wikitext"
TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B"
TOKENIZER_FILE = "tokenizer.json"

JOIN_STRING = "\n\n"
MIN_TOKENS = 8192
N_TOKENS_USED = 8192
USER_AGENT = "uinfer-fixture-fetcher/1.0"

_NEWLINE_RE = re.compile("\n")


class LockRecord:
    def __init__(self, repo: str, revision: str, file: str, sha256: str, size: int) -> None:
        self.repo = repo
        self.revision = revision
        self.file = file
        self.sha256 = sha256
        self.size = size


def read_lock(path: Path = LOCK_PATH) -> list[LockRecord]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split("|")
        if len(fields) != 5:
            raise ValueError(f"malformed models.lock line: {line!r}")
        repo, revision, file, sha256, size = fields
        records.append(LockRecord(repo, revision, file, sha256, int(size)))
    return records


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, sha256: str, cache_dir: Path) -> Path:
    """Fetch ``url`` into the content-addressed cache, verifying its sha256."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / sha256
    if destination.is_file() and _sha256_file(destination) == sha256:
        return destination
    partial = cache_dir / f"{sha256}.part"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as sink:
        shutil.copyfileobj(response, sink, length=1 << 20)
    if _sha256_file(partial) != sha256:
        partial.unlink()
        raise RuntimeError(f"sha256 mismatch for {url}")
    partial.replace(destination)
    return destination


def joined_text(parquet_path: Path) -> str:
    table = pq.read_table(parquet_path, columns=["text"])
    return JOIN_STRING.join(table.column("text").to_pylist())


def shortest_prefix(text: str, tokenizer: Tokenizer, min_tokens: int) -> tuple[int, int]:
    """Return ``(char_end, token_count)`` of the shortest line-boundary prefix
    holding at least ``min_tokens`` tokens.

    Token counts are counted per line segment and the candidate prefix is
    re-tokenized standalone, which is the authoritative count.
    """
    token_count = 0
    start = 0
    for match in _NEWLINE_RE.finditer(text):
        end = match.end()
        token_count += len(tokenizer.encode(text[start:end], add_special_tokens=False).ids)
        start = end
        if token_count < min_tokens:
            continue
        total = len(tokenizer.encode(text[:end], add_special_tokens=False).ids)
        if total >= min_tokens:
            return end, total
    raise RuntimeError(f"joined text holds fewer than {min_tokens} tokens")


def license_text(parquet: LockRecord) -> str:
    return (
        "WikiText-2-raw-v1 test excerpt\n"
        "==============================\n"
        "\n"
        f"Source: {parquet.repo}\n"
        f"Revision: {parquet.revision}\n"
        f"File: {parquet.file}\n"
        "URL: https://huggingface.co/datasets/"
        f"{parquet.repo}/resolve/{parquet.revision}/{parquet.file}\n"
        "\n"
        f"{EXCERPT_NAME} is a prefix of the WikiText-2-raw-v1 test split. Dataset\n"
        f'rows are joined with "{JOIN_STRING}" and the prefix ends at a line boundary\n'
        f"after at least {MIN_TOKENS} tokens. It is used for perplexity evaluation\n"
        "only; the train split is never written by this script.\n"
        "\n"
        "WikiText-2 is distributed under the Creative Commons Attribution-ShareAlike\n"
        "3.0 Unported license (CC BY-SA 3.0) and the GNU Free Documentation License\n"
        "(GFDL). See https://creativecommons.org/licenses/by-sa/3.0/ for the full\n"
        "license text.\n"
    )


def build_artifacts(cache_dir: Path) -> dict[str, bytes]:
    records = {(record.repo, record.file): record for record in read_lock()}
    parquet_record = records[(DATASET_REPO, "wikitext-2-raw-v1/test-00000-of-00001.parquet")]
    tokenizer_record = records[(TOKENIZER_REPO, TOKENIZER_FILE)]

    parquet_path = download(
        f"https://huggingface.co/datasets/{parquet_record.repo}/resolve/"
        f"{parquet_record.revision}/{parquet_record.file}",
        parquet_record.sha256,
        cache_dir,
    )
    tokenizer_path = download(
        f"https://huggingface.co/{tokenizer_record.repo}/resolve/"
        f"{tokenizer_record.revision}/{tokenizer_record.file}",
        tokenizer_record.sha256,
        cache_dir,
    )

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    text = joined_text(parquet_path)
    char_end, prefix_tokens = shortest_prefix(text, tokenizer, MIN_TOKENS)
    excerpt = text[:char_end]
    token_count = len(tokenizer.encode(excerpt, add_special_tokens=False).ids)
    if token_count != prefix_tokens or token_count < MIN_TOKENS:
        raise RuntimeError(
            f"inconsistent excerpt token count: {token_count} vs {prefix_tokens}"
        )

    excerpt_bytes = excerpt.encode("utf-8")
    manifest = {
        "source": {
            "repo": parquet_record.repo,
            "revision": parquet_record.revision,
            "file": parquet_record.file,
            "sha256": parquet_record.sha256,
        },
        "join_string": JOIN_STRING,
        "char_range": [0, char_end],
        "total_tokens": token_count,
        "n_tokens_used": N_TOKENS_USED,
        "text_sha256": hashlib.sha256(excerpt_bytes).hexdigest(),
        "tokenizer": {
            "repo": tokenizer_record.repo,
            "revision": tokenizer_record.revision,
            "file": tokenizer_record.file,
            "sha256": tokenizer_record.sha256,
        },
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return {
        EXCERPT_NAME: excerpt_bytes,
        MANIFEST_NAME: manifest_bytes,
        LICENSE_NAME: license_text(parquet_record).encode("utf-8"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=Path,
        default=FIXTURES_DIR,
        help="fixture directory (default: %(default)s)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="download cache (default: $UINFER_FIXTURE_CACHE or ~/.cache/uinfer-fixtures)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="rebuild and compare with the committed files byte-for-byte",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cache_dir is None:
        default_cache = os.environ.get("UINFER_FIXTURE_CACHE")
        args.cache_dir = (
            Path(default_cache) if default_cache else Path.home() / ".cache" / "uinfer-fixtures"
        )

    artifacts = build_artifacts(args.cache_dir)

    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, payload in artifacts.items():
            (args.out / name).write_bytes(payload)
        print(f"make_wikitext_excerpt: wrote {args.out}")
        return 0

    differences = []
    for name, payload in artifacts.items():
        committed = args.out / name
        if not committed.is_file():
            differences.append(f"missing: {name}")
        elif committed.read_bytes() != payload:
            differences.append(f"differs: {name}")
    if differences:
        print(f"wikitext2 excerpt at {args.out} is stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("wikitext2 excerpt up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
