"""Build the committed tokenizer golden and fuzz corpora.

The golden corpus (``tests/fixtures/tokenizer/golden.jsonl``) mixes
hand-written Unicode edge cases, sentences written for the project in
several scripts, and the non-empty lines and paragraphs of the committed
WikiText-2 test excerpt. The fuzz corpus
(``tests/fixtures/tokenizer/fuzz.jsonl``) is a seeded random mix of the
same character classes (ASCII, Latin-1, CJK, Arabic, Devanagari, emoji,
combining marks, ``\\r\\n`` runs and digits). ``named_cases.json`` holds
the classic-bug cases (case-insensitive contractions, individually split
digits, the trailing-whitespace lookahead, special tokens with and
without ``parse_special``, and NFC-before-split pairs) with explicit
reference ids.

The corpora store one ``{"text": ..., "ids": [...]}`` record per line,
UTF-8. The ids come from Hugging Face ``tokenizers`` loading the committed
Qwen2.5 ``tokenizer.json`` with ``encode(text, add_special_tokens=False)``;
special/added tokens inside the text are parsed (that is the library's
behavior at any ``add_special_tokens`` value).

Usage:
  uv run --project python python python/uinfer_validate/tokenizer_golden.py --corpus
  uv run --project python python python/uinfer_validate/tokenizer_golden.py --fuzz --seed 7 --n 5000
  uv run --project python python python/uinfer_validate/tokenizer_golden.py --named
  uv run --project python python python/uinfer_validate/tokenizer_golden.py --check

``--check`` regenerates every committed file in memory and fails if it
differs from the committed bytes. No test or check downloads anything:
the pinned tokenizer is the committed fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import unicodedata
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
TOKENIZER_DIR = FIXTURES_DIR / "qwen2.5-tokenizer"
CORPUS_DIR = FIXTURES_DIR / "tokenizer"
GOLDEN_PATH = CORPUS_DIR / "golden.jsonl"
FUZZ_PATH = CORPUS_DIR / "fuzz.jsonl"
NAMED_PATH = CORPUS_DIR / "named_cases.json"
EXCERPT_PATH = FIXTURES_DIR / "wikitext2_test_excerpt.txt"

TOKENIZER_REPO = "Qwen/Qwen2.5-0.5B"
TOKENIZER_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
TOKENIZER_SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"

MIN_GOLDEN_STRINGS = 2000
DEFAULT_FUZZ_SEED = 7
DEFAULT_FUZZ_N = 5000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_tokenizer_path(explicit: Path | None = None) -> Path:
    """Return the pinned tokenizer.json, verifying its sha256."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.append(TOKENIZER_DIR / "tokenizer.json")
    model_dir = os.environ.get("UINFER_MODEL_DIR")
    if model_dir:
        candidates.append(Path(model_dir) / "Qwen2.5-0.5B" / "tokenizer.json")
    candidates.append(Path.home() / ".cache" / "uinfer-models" / "Qwen2.5-0.5B" / "tokenizer.json")
    for candidate in candidates:
        if candidate.is_file() and sha256_file(candidate) == TOKENIZER_SHA256:
            return candidate
    raise SystemExit(
        f"pinned tokenizer.json not found (need sha256 {TOKENIZER_SHA256}); "
        f"expected at {TOKENIZER_DIR / 'tokenizer.json'}"
    )


def load_tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_ids(tokenizer: Tokenizer, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


# ---------------------------------------------------------------------------
# Hand-written edge cases
# ---------------------------------------------------------------------------

# Plain text edge cases, one classification comment per block. These are
# literal strings chosen to stress the Qwen2 pre-tokenizer and the byte-level
# BPE pipeline; the token ids are computed by the reference library, never
# hand-written.
EDGE_CASE_STRINGS: list[str] = [
    # empty and single characters
    "",
    "a",
    "A",
    "0",
    " ",
    ".",
    "'",
    "\u0301",
    "\u00a0",
    "\u3000",
    "\n",
    "\r",
    "\t",
    "\v",
    "\f",
    "\u0085",
    "\u2028",
    "\u2029",
    # contractions, lower case
    "it's",
    "that's",
    "there's",
    "here's",
    "who's",
    "what's",
    "she's",
    "he's",
    "we're",
    "they're",
    "you're",
    "we've",
    "they've",
    "you've",
    "i'm",
    "i'm fine",
    "you'll",
    "we'll",
    "they'll",
    "it'll",
    "he'd",
    "she'd",
    "we'd",
    "they'd",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "can't",
    "couldn't",
    "shouldn't",
    "wouldn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "hasn't",
    "haven't",
    "hadn't",
    "mustn't",
    "needn't",
    "let's",
    "o'clock",
    "rock'n'roll",
    # contractions, upper case
    "IT'S",
    "THAT'S",
    "DON'T",
    "DOESN'T",
    "DIDN'T",
    "WON'T",
    "CAN'T",
    "COULDN'T",
    "SHOULDN'T",
    "WOULDN'T",
    "ISN'T",
    "AREN'T",
    "WASN'T",
    "WEREN'T",
    "HASN'T",
    "HAVEN'T",
    "HADN'T",
    "MUSTN'T",
    "NEEDN'T",
    "LET'S",
    "WE'RE",
    "THEY'VE",
    "I'M",
    "YOU'LL",
    "HE'D",
    # contractions, mixed case
    "We'Ll",
    "It'S",
    "DoN'T",
    "dOn'T",
    "We'Ve",
    "TheY'Re",
    "yOu'D",
    "I'Ll",
    "sHe'S",
    "wE'rE",
    "it'S fine",
    "DON'T PANIC",
    "Don't Panic",
    "doN't pAnIc",
    # contraction-likes that must not match
    "'s",
    "'t",
    "'re",
    "'ve",
    "'m",
    "'ll",
    "'d",
    "s'",
    "t'",
    "''s",
    "'''",
    "s'more",
    "d'Artagnan",
    "l'\u00e9cole",
    "aujourd'hui",
    "qu'est-ce que c'est",
    "n'est-ce pas",
    # digits and numbers
    "2026",
    "0",
    "00",
    "000",
    "0000",
    "1",
    "12",
    "123",
    "1234",
    "12345",
    "123456",
    "1234567",
    "12345678",
    "123456789",
    "1234567890",
    "3.14159",
    "2.718281828",
    "1,234,567.89",
    "1 000 000",
    "1_000_000",
    "10^9",
    "2**64",
    "0x1F",
    "0b1010",
    "0o777",
    "1e-3",
    "6.022e23",
    "-42",
    "+3.5",
    "1/2",
    "3:4",
    "12:34:56",
    "2026-10-17",
    "17/10/2026",
    "$1.99",
    "\u20ac42",
    "100%",
    "50\u2030",
    "v1.2.3",
    "IPv4: 192.168.0.1",
    "port 8080",
    "42nd",
    "3rd",
    "1st",
    "2nd",
    "version 2",
    "chapter 11",
    # Unicode digits
    "\u0661\u0662\u0663",
    "\u06f1\u06f2\u06f3",
    "\u0967\u0968\u0969",
    "\uff11\uff12\uff13",
    "\u2460\u2461\u2462",
    "\u4e00\u4e8c\u4e09",
    "\u2160\u2161\u2162",
    "x\u00b2",
    "H\u2082O",
    # whitespace runs before words
    "a   b",
    "a  b",
    "a b",
    "a\t\tb",
    "a\tb",
    "a \t b",
    "a \t\nb",
    "a\u00a0b",
    "a\u3000b",
    "a \u00a0\t b",
    "a\u2000b",
    "a\u2003b",
    "a\u2009b",
    "a\u202fb",
    "a\u205fb",
    "a\u1680b",
    "  leading",
    " leading",
    "\tleading",
    "\t\tleading",
    "\nleading",
    "\n\nleading",
    "\r\nleading",
    "\u00a0leading",
    "\u3000leading",
    "mixed  \t leading",
    "x  y  z",
    "x   y   z",
    "one two three",
    "one  two   three",
    # whitespace runs at end of text
    "trailing ",
    "trailing  ",
    "trailing   ",
    "trailing\t",
    "trailing\t\t",
    "trailing\n",
    "trailing\n\n",
    "trailing\r\n",
    "trailing \n",
    "trailing \t",
    "trailing \u00a0",
    "trailing\u00a0",
    "trailing\u3000",
    "x  ",
    "x   ",
    "x\t\t",
    "x \n ",
    "end.",
    "end.\n",
    # whitespace-only strings
    "  ",
    "   ",
    "\t\t",
    "\t \t",
    "\u00a0\u00a0",
    "\u3000\u3000",
    " \u00a0 ",
    # CR/LF runs
    "\r\n",
    "\n\r",
    "\r\r",
    "\n\n",
    "\r\n\r\n",
    "\n\n\n",
    "a\r\nb",
    "a\rb",
    "a\nb",
    "a \r\n b",
    "a\r\n\r\nb",
    "line1\r\nline2\r\nline3",
    "line1\nline2\n\nline3",
    "\r\n\r\n\r\n",
    " \r\n",
    " \n",
    "\t\r\n",
    "x  \n",
    "x \n",
    "x\n ",
    "x\r\n \r\n",
    # tabs
    "\ta",
    "a\t",
    "a\t\tb",
    "\t\t\n",
    "a\tb\tc",
    "1\t2\t3",
    "col1\tcol2\tcol3",
    # punctuation runs
    "!!!",
    "?!",
    "?!?!",
    "!!!???",
    "...",
    "....",
    "----",
    "-----",
    "==",
    "===",
    "__",
    "***",
    "###",
    "+++",
    "()",
    "[]",
    "{}",
    "()[]{}",
    "<>",
    "</>",
    "<<>>",
    "a!!!b",
    "a???b",
    "a...b",
    "a---b",
    "a___b",
    "word!",
    "word?",
    "word...",
    "!word",
    "?word",
    "...word",
    "a.b",
    "a,b",
    "a;b",
    "a:b",
    "a-b",
    "a_b",
    "a/b",
    "a\\b",
    "a|b",
    "a&b",
    "a*b",
    "a+b",
    "a=b",
    "a<b",
    "a>b",
    "a@b",
    "a#b",
    "a$b",
    "a%b",
    "a^b",
    "a~b",
    "a`b",
    "\"quotes\"",
    "'single'",
    "`code`",
    "``code``",
    "#hashtag",
    "@mention",
    "C++",
    "C#",
    "F#",
    "std::vector<int>",
    "a->b",
    "a=>b",
    "a::b",
    "e.g.",
    "i.e.",
    "etc.",
    "U.S.A.",
    "Mr.",
    "Dr. Smith",
    "3.5-inch",
    "well-known",
    "state-of-the-art",
    "x86_64",
    "arm64",
    "utf-8",
    "sha256:abcdef0123456789",
    "(parenthesized)",
    "[bracketed]",
    "{braced}",
    "<angled>",
    "?",
    "!",
    "!!",
    "?",
    ".?!",
    ",,,",
    ";;;",
    ":::",
    "___",
    "a , b",
    "a . b",
    "a ! b",
    "a ? b",
    "( a )",
    "[ b ]",
    "{ c }",
    # combining marks and normalization pairs
    "e\u0301",
    "\u00e9",
    "cafe\u0301",
    "caf\u00e9",
    "a\u0301b\u0300",
    "a\u0301\u0302",
    "n\u0303",
    "u\u0308",
    "o\u0308",
    "a\u030a",
    "A\u030a",
    "c\u0327",
    "c\u0327a",
    "\u1e0d\u0323",
    "q\u0307\u0323",
    "a\u0323\u0302",
    "x\u0301y\u0301z\u0301",
    "\u0301abc",
    "abc\u0301",
    "\u0301\u0302\u0303",
    "e\u0301\u0301",
    "Mah\u0101bh\u0101rata",
    "Mahabharata",
    "A\u030angstr\u00f6m",
    "\u00c5ngstr\u00f6m",
    "Z\u00fcrich",
    "Zu\u0308rich",
    "S\u00e3o Paulo",
    "Sa\u0303o Paulo",
    "se\u00f1or",
    "sen\u0303or",
    "de\u0301ja\u0300 vu",
    "d\u00e9j\u00e0 vu",
    "pin\u0303ata",
    "hu\u0308bsch",
    "u\u0308ber",
    "\u00fcber",
    "fran\u00e7ais",
    "Franc\u0327ais",
    "\u00c7a va",
    "C\u0327a va",
    "\u0111\u01b0\u1eddng",
    "\u0111u\u031b\u0300\u031dng",
    "ga\u0301",
    "\uac00",
    "\u1100\u1161",
    "\ud55c\uad6d\uc5b4",
    "\u1112\u1161\u11ab\u1100\u116e\u11a8\u110b\u1165\u11bc",
    # emoji, including ZWJ sequences and modifiers
    "\U0001f600",
    "\U0001f602",
    "\U0001f44d",
    "\U0001f44d\U0001f3fd",
    "\U0001f469\u200d\U0001f4bb",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
    "\U0001f3f3\ufe0f\u200d\U0001f308",
    "\U0001f3f4\u200d\u2620\ufe0f",
    "\U0001f469\u200d\u2764\ufe0f\u200d\U0001f468",
    "\U0001f9d1\u200d\U0001f33e",
    "\U0001f415\u200d\U0001f9ba",
    "\U0001f1e8\U0001f1e6",
    "\U0001f1fa\U0001f1f8",
    "\U0001f1ef\U0001f1f5",
    "\U0001f1ee\U0001f1f3",
    "\U0001f1f8\U0001f1e6",
    "1\ufe0f\u20e3",
    "\u2764\ufe0f",
    "\u263a\ufe0f",
    "\U0001f600\U0001f600\U0001f600",
    "a\U0001f600b",
    "word \U0001f600",
    "\U0001f600 word",
    "\U0001f44d\U0001f3fb\U0001f44c\U0001f3fc\U0001f44f\U0001f3fd",
    "\U0001f600\U0001f44d\U0001f1e8\U0001f1e6",
    "emoji-only \U0001f642\u200d\U0001f5e8\ufe0f",
    # CJK
    "\u4f60\u597d\u4e16\u754c",
    "\u4f60\u597dw\u4e16\u754c",
    "\u65e9\u5b89\uff0c\u4e16\u754c\uff01",
    "\u4e2d\u6587\u6a19\u9ede\uff1a\u3001\u3002\uff01\uff1f",
    "\u6f22\u5b57\u548c\u304b\u306a\u30c6\u30ad\u30b9\u30c8",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3067\u3059\u3002",
    "\ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8",
    "\u4f60\u597d\uff0cworld\uff01",
    "CJK\u4e2d\u6587\u6df7\u5408ABC123",
    "\u3053\u3093\u306b\u3061\u306f\u3001\u4e16\u754c\uff01",
    "\u6f22\u5b57\uff11\uff12\uff13",
    # Arabic
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
    "\u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629",
    "\u0623\u0628\u062c\u062f \u0647\u0648\u0632",
    "\u0627\u0644\u0633\u0644\u0627\u0645 \u0639\u0644\u064a\u0643\u0645",
    "\u0663\u0664\u0665\u0666",
    "\u0645\u0631\u062d\u0628\u0627 123",
    "ABC \u0645\u0631\u062d\u0628\u0627",
    "\u0645\u0631\u062d\u0628\u0627\u060c \u0628\u0627\u0644\u0639\u0627\u0644\u0645!",
    # Devanagari
    "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
    "\u0939\u093f\u0928\u094d\u0926\u0940 \u092d\u093e\u0937\u093e",
    "\u092d\u093e\u0930\u0924 \u090f\u0915 \u0926\u0947\u0936 \u0939\u0948",
    "\u0967\u0968\u0969\u096a",
    "\u0928\u092e\u0938\u094d\u0924\u0947 123",
    # mixed scripts and symbols
    "caf\u00e9 \u4e2d\u6587 \"quoted\"",
    "(\u0645\u0631\u062d\u0628\u0627)",
    "[\u4f60\u597d]",
    "\u0928\u092e\u0938\u094d\u0924\u0947!\u4f60\u597d?\U0001f600",
    "a\u00e9\u4f60\u0645\u0928",
    "1\u0661\u0967\uff11",
    # strings with special/added token spellings embedded
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "abc<|endoftext|>def",
    "<|endoftext|>abc",
    "abc<|endoftext|>",
    "a<|im_start|>b<|im_end|>c",
    "<|im_start|>user\nhello<|im_end|>",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
    "<|im_start|>assistant\n",
    "<|im_start|><|im_end|>",
    "<|endoftext|><|endoftext|>",
    "prefix <|endoftext|> suffix",
    "text<|endoftext|>more<|endoftext|>text",
    "<|object_ref_start|>o<|object_ref_end|>",
    "<|box_start|>(1,2),(3,4)<|box_end|>",
    "<|quad_start|>(1,2)<|quad_end|>",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "<|vision_start|><|video_pad|><|vision_end|>",
    "<tool_call>{\"name\": \"f\"}</tool_call>",
    "<|fim_prefix|>def f():<|fim_middle|>return 1<|fim_suffix|>",
    "<|repo_name|>org/repo<|file_sep|>main.py",
    "<|fim_pad|>",
    "partial <|endoftext",
    "endoftext|>",
    "<|endoftext | >",
    "<| endoftext|>",
    "&lt;|endoftext|&gt;",
    # URLs, code and identifiers
    "https://example.com/path?q=1&x=2",
    "http://localhost:8080/api/v1/items",
    "mailto:user@example.com",
    "user@example.com",
    "main.py",
    "CMakeLists.txt",
    "SELECT * FROM t WHERE x = 1;",
    "def f(x): return x + 1",
    "for (int i = 0; i < n; ++i) {}",
    "#include <vector>",
    "std::unordered_map<std::string, int>",
    "a_b_c",
    "camelCaseWord",
    "SCREAMING_SNAKE_CASE",
    "kebab-case-name",
    "PascalCase",
    "snake_case",
    "____",
    "0xdeadbeef",
    # vertical and page whitespace inside text
    "a\u2028b",
    "a\u2029b",
    "a\u0085b",
    "a\vb",
    "a\fb",
    "a \vb \fc",
    # long mixed strings
    "The quick brown fox jumps over the lazy dog.",
    "The\tquick  brown\r\nfox jumps over the lazy dog.",
    "0123456789 0123456789 0123456789",
    "a" * 32,
    "ab" * 16,
    "word " * 10,
    " " * 16,
    "\n" * 8,
    "\t" * 8,
    "a" + " " * 20 + "b",
    "a" + "\t" * 20 + "b",
    "a" + "\n" * 20 + "b",
    "a\u00a0" * 8,
    "e\u0301" * 12,
    "\U0001f600" * 12,
]

# Sentences written for the project in several scripts. Ordinary prose, no
# embedded special tokens; chosen so the corpus covers real word shapes and
# scripts beyond the WikiText excerpt.
MULTILINGUAL_SENTENCES: list[str] = [
    # English
    "The tokenizer splits text, words, and punctuation into tokens.",
    "A byte-level BPE model maps every byte to a printable character.",
    "Normalization happens before pre-tokenization in this pipeline.",
    "Numbers like 12345 are split into single digits by the pattern.",
    "Trailing whitespace is attached to the token that precedes it.",
    "Case-insensitive contractions include don't, we'll, and I'm.",
    "Newlines can appear as \\r\\n, \\n, or \\r depending on the system.",
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "Hello, world! This sentence has punctuation, digits 987, and spaces.",
    "A short sentence with an apostrophe: it's a test.",
    "ASCII text with mixed CASE and 100% punctuation!!!???",
    "She said, \"Don't worry about it.\" Then she left.",
    "The file is named README.md and lives in the docs folder.",
    # French
    "Le renard brun rapide saute par-dessus le chien paresseux.",
    "L'\u00e9l\u00e8ve a dit : \u00ab C'est tr\u00e8s int\u00e9ressant ! \u00bb",
    "\u00c0 Paris, les caf\u00e9s ouvrent t\u00f4t le matin.",
    "C'\u00e9tait une belle journ\u00e9e d'\u00e9t\u00e9 \u00e0 Montr\u00e9al.",
    # German
    "Der schnelle braune Fuchs springt \u00fcber den faulen Hund.",
    "Stra\u00dfenbahn und Fu\u00dfg\u00e4nger teilen sich die Stadt.",
    "Die Universit\u00e4t liegt in der N\u00e4he des Flusses.",
    "\u00dcber allen Gipfeln ist Ruh.",
    # Spanish
    "El r\u00e1pido zorro marr\u00f3n salta sobre el perro perezoso.",
    "La ni\u00f1a come pi\u00f1a mientras escucha m\u00fasica.",
    "\u00bfQu\u00e9 hora es? Son las tres y media.",
    "El a\u00f1o pasado viajamos a M\u00e9xico y Per\u00fa.",
    # Portuguese
    "O r\u00e1pido raposo marrom pula sobre o c\u00e3o pregui\u00e7oso.",
    "S\u00e3o Paulo e Rio de Janeiro s\u00e3o cidades grandes.",
    "A informa\u00e7\u00e3o foi traduzida para o portugu\u00eas.",
    # Italian
    "La veloce volpe marrone salta sopra il cane pigro.",
    "Perch\u00e9 non andiamo a mangiare una pizza stasera?",
    "L'arte e la musica sono importanti per la cultura.",
    # Other Latin-script languages
    "Den snabba bruna r\u00e4ven hoppar \u00f6ver den lata hunden.",
    "En rask brun rev hopper over den late hunden.",
    "Den hurtige brune r\u00e6v springer over den dovne hund.",
    "Nopea ruskea kettu hypp\u00e4\u00e4 laiskan koiran yli.",
    "Szybki br\u0105zowy lis przeskakuje nad leniwym psem.",
    "Rychl\u00e1 hn\u011bd\u00e1 li\u0161ka p\u0159eskakuje l\u00edn\u00e9ho psa.",
    "A gyors barna r\u00f3ka \u00e1tugorja a lusta kuty\u00e1t.",
    "Vulpea maro rapid\u0103 sare peste c\u00e2inele lene\u0219.",
    "H\u0131zl\u0131 kahverengi tilki tembel k\u00f6pe\u011fin \u00fcst\u00fcnden atlar.",
    "A raposa marrom r\u00e1pida pula sobre o c\u00e3o pregui\u00e7oso.",
    "Konik polny skacze wysoko nad traw\u0105.",
    "Zebra \u017creba przeskoczy\u0142a przez p\u0142ot.",
    # Cyrillic
    "\u0411\u044b\u0441\u0442\u0440\u0430\u044f \u043a\u043e\u0440\u0438\u0447\u043d\u0435\u0432\u0430\u044f \u043b\u0438\u0441\u0430 \u043f\u0440\u044b\u0433\u0430\u0435\u0442 \u0447\u0435\u0440\u0435\u0437 \u043b\u0435\u043d\u0438\u0432\u0443\u044e \u0441\u043e\u0431\u0430\u043a\u0443.",
    "\u0428\u0432\u0438\u0434\u043a\u0430 \u0431\u0443\u0440\u0430 \u043b\u0438\u0441\u0438\u0446\u044f \u0441\u0442\u0440\u0438\u0431\u0430\u0454 \u0447\u0435\u0440\u0435\u0437 \u043b\u0456\u043d\u0438\u0432\u043e\u0433\u043e \u043f\u0441\u0430.",
    "\u041c\u043e\u0441\u043a\u0432\u0430 \u0438 \u041a\u0438\u0435\u0432 \u2014 \u0431\u043e\u043b\u044c\u0448\u0438\u0435 \u0433\u043e\u0440\u043e\u0434\u0430.",
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u043a\u0430\u043a \u0434\u0435\u043b\u0430? \u0425\u043e\u0440\u043e\u0448\u043e, \u0441\u043f\u0430\u0441\u0438\u0431\u043e!",
    # Greek
    "\u0397 \u03b3\u03c1\u03ae\u03b3\u03bf\u03c1\u03b7 \u03ba\u03b1\u03c6\u03ad \u03b1\u03bb\u03b5\u03c0\u03bf\u03cd \u03c0\u03b7\u03b4\u03ac\u03b5\u03b9 \u03c0\u03ac\u03bd\u03c9 \u03b1\u03c0\u03cc \u03c4\u03bf\u03bd \u03c4\u03b5\u03bc\u03c0\u03ad\u03bb\u03b7 \u03c3\u03ba\u03cd\u03bb\u03bf.",
    "\u0391\u03b8\u03ae\u03bd\u03b1 \u03ba\u03b1\u03b9 \u0398\u03b5\u03c3\u03c3\u03b1\u03bb\u03bf\u03bd\u03af\u03ba\u03b7 \u03b5\u03af\u03bd\u03b1\u03b9 \u03c0\u03cc\u03bb\u03b5\u03b9\u03c2.",
    # Hebrew
    "\u05d4\u05e9\u05d5\u05e2\u05dc \u05d4\u05d7\u05d5\u05dd \u05e7\u05d5\u05e4\u05e5 \u05de\u05e2\u05dc \u05d4\u05db\u05dc\u05d1 \u05d4\u05e2\u05e6\u05dc\u05df.",
    "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd, \u05de\u05d4 \u05e9\u05dc\u05d5\u05de\u05da?",
    # Persian and Urdu
    "\u0631\u0648\u0628\u0627\u0647 \u0642\u0647\u0648\u06cc \u0633\u0631\u06cc\u0639 \u0627\u0632 \u0631\u0648\u06cc \u0633\u06af \u062a\u0646\u0628\u0644 \u0645\u06cc\u200c\u067e\u0631\u062f.",
    "\u0633\u0644\u0627\u0645 \u062f\u0646\u06cc\u0627\u060c \u062d\u0627\u0644 \u0634\u0645\u0627 \u0686\u0637\u0648\u0631 \u0627\u0633\u062a\u061f",
    "\u0627\u064f\u0631\u062f\u0648 \u0632\u0628\u0627\u0646 \u0628\u06be\u0627\u0631\u062a \u0645\u06cc\u06ba \u0628\u0648\u0644\u06cc \u062c\u0627\u062a\u06cc \u06c1\u06d2\u06d4",
    # Indic scripts
    "\u0924\u0947\u091c\u093c \u092d\u0942\u0930\u0940 \u0932\u094b\u092e\u0921\u093c\u0940 \u0906\u0932\u0938\u0940 \u0915\u0941\u0924\u094d\u0924\u0947 \u0915\u0947 \u090a\u092a\u0930 \u0915\u0942\u0926\u0924\u0940 \u0939\u0948\u0964",
    "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e, \u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902?",
    "\u09a6\u09cd\u09b0\u09c1\u09a4 \u09ac\u09be\u09a6\u09be\u09ae\u09bf \u09b6\u09bf\u09af\u09bc\u09be\u09b2 \u0985\u09b2\u09b8 \u0995\u09c1\u0995\u09c1\u09b0 \u0989\u09aa\u09b0 \u09b2\u09be\u09ab\u09c7\u0964",
    "\u0b85\u0ba4\u0bbf\u0bb5\u0bc7\u0b95\u0bae\u0bbe\u0ba9 \u0baa\u0bb4\u0bc1\u0baa\u0bcd\u0baa\u0bc1 \u0ba8\u0bb0\u0bbf \u0b9a\u0bcb\u0bae\u0bcd\u0baa\u0bb0\u0bbf \u0ba8\u0bbe\u0baf\u0bbf\u0ba9\u0bcd \u0bae\u0bc0\u0ba4\u0bc1 \u0ba4\u0bbe\u0bb5\u0bc1\u0b95\u0bbf\u0bb1\u0ba4\u0bc1.",
    "\u0c35\u0c47\u0c17\u0c35\u0c02\u0c24\u0c2e\u0c48\u0c28 \u0c17\u0c4b\u0c27\u0c41\u0c2e \u0c28\u0c15\u0c4d\u0c15\u0c32\u0c41 \u0c38\u0c4b\u0c2e\u0c30\u0c3f \u0c15\u0c41\u0c15\u0c4d\u0c15 \u0c2a\u0c48 \u0c26\u0c42\u0c30\u0c41\u0c24\u0c41\u0c02\u0c26\u0c3f.",
    "\u0ca4\u0ccd\u0cb5\u0cb0\u0cbf\u0ca4 \u0c95\u0c82\u0ca6\u0cc1 \u0ca8\u0cb0\u0cbf \u0cb8\u0ccb\u0cae\u0cb0\u0cbf \u0ca8\u0cbe\u0caf\u0cbf\u0caf \u0cae\u0cc7\u0cb2\u0cc6 \u0cb9\u0cbe\u0cb0\u0cc1\u0ca4\u0ccd\u0ca4\u0ca6\u0cc6.",
    "\u0d35\u0d47\u0d17\u0d24\u0d2f\u0d41\u0d33\u0d4d\u0d33 \u0d24\u0d2e\u0d4d\u0d2e\u0d3f\u0d2f\u0d7d \u0d38\u0d4b\u0d2e\u0d28\u0d4d \u0d28\u0d3e\u0d2f\u0d3f\u0d2f\u0d41\u0d1f\u0d46 \u0d2e\u0d40\u0d24\u0d4d\u0d24\u0d46 \u0d1a\u0d3e\u0d1f\u0d41\u0d28\u0d4d\u0d28\u0d41.",
    "\u0a9d\u0aa1\u0aaa\u0acd\u0aa4 \u0aad\u0ac2\u0ab0\u0ac1\u0a82 \u0ab6\u0abf\u0aaf\u0abe\u0ab3 \u0a86\u0ab3\u0ab8\u0ac1 \u0a95\u0ac2\u0aa4\u0ab0\u0abe \u0aaa\u0ab0 \u0a95\u0ac2\u0aa6\u0ac7 \u0a9b\u0ac7.",
    "\u0a38\u0a35\u0a47\u0a30\u0a3e \u0a2d\u0a42\u0a30\u0a3e \u0a32\u0a4b\u0a2e\u0a5c\u0a40 \u0a06\u0a32\u0a38\u0a40 \u0a15\u0a41\u0a71\u0a24\u0a47 \u0a09\u0a71\u0a2a\u0a30 \u0a1b\u0a3e\u0a32\u0a26\u0a40 \u0a39\u0a48\u0964",
    "\u0dc1\u0dd3\u0d9d\u0dca\u0dbb \u0daf\u0dd4\u0db8\u0dca\u0db6\u0dbb\u0dd4 \u0db1\u0dbb\u0dd2\u0dba\u0dcf \u0d85\u0dbd\u0dc3\u0dca \u0db6\u0dbd\u0dca\u0dbd\u0dcf \u0db8\u0dad \u0db4\u0db1\u0dd3.",
    # Southeast Asian
    "\u0e2a\u0e38\u0e19\u0e31\u0e02\u0e02\u0e49\u0e32\u0e27\u0e40\u0e23\u0e47\u0e27\u0e01\u0e23\u0e30\u0e42\u0e14\u0e14\u0e02\u0e49\u0e32\u0e21\u0e2b\u0e21\u0e32\u0e40\u0e02\u0e35\u0e22\u0e08",
    "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35 \u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01",
    "Con c\u00e1o n\u00e2u nhanh nh\u1eb9n nh\u1ea3y qua con ch\u00f3 l\u01b0\u1eddi.",
    "Xin ch\u00e0o th\u1ebf gi\u1edbi, b\u1ea1n kh\u1ecfe kh\u00f4ng?",
    # African and other languages
    "Mbweha mwepesi wa kahawia anaruka juu ya mbwa mvivu.",
    "Habari ya dunia, hujambo?",
    "Impungushe esheshayo ensundu yeqa phezu kwenja.",
    "Dumela lefatshe, o kae?",
    "Il-Kelb il-Kbir qabe\u017c fuq il-qattus.",
    "Dia duit, conas at\u00e1 t\u00fa?",
    "Helo byd, sut wyt ti?",
    "Hall\u00f3 heimur, hvernig hefur\u00f0u \u00fea\u00f0?",
    "Tere maailm, kuidas sul l\u00e4heb?",
    "Sveika pasaule, k\u0101 jums kl\u0101jas?",
    "Sveikas pasauli, kaip sekasi?",
    "Pozdrav svijete, kako si?",
    "Zdravo svete, kako si?",
    "Dzie\u0144 dobry \u015bwiecie, jak si\u0119 masz?",
    "T\u0161ere tsvakavaka, wakadini?",
    "Y\u00e9\u00e9 t\u00f3 d\u00fa n\u00ed ara, b\u00e1wo ni?",
    # Armenian, Georgian, Amharic
    "\u0532\u0561\u0580\u0587 \u0561\u0577\u056d\u0561\u0580\u0570, \u056b\u0576\u0579\u057a\u0565\u057d \u0565\u057d\u0589",
    "\u10d2\u10d0\u10db\u10d0\u10e0\u10ef\u10dd\u10d1\u10d0 \u10db\u10d3\u10d8\u10d5\u10e1, \u10e0\u10dd\u10d2\u10dd\u10e0 \u10ee\u10d0\u10e0\u10d8\u10ee\u10d0\u10e0\u10d7?",
    "\u1230\u120b\u121d \u12d3\u120d\u121d, \u12a5\u1295\u12f0\u1275 \u1290\u1208\u1205?",
    # Scripts with unusual punctuation and mixed digits
    "\u3002\u3001\uff01\uff1f\uff08\u62ec\u53f7\uff09",
    "\u2014 \u2013 \u2018 \u2019 \u201c \u201d \u2026 \u00ab \u00bb",
    "\u00a1Hola! \u00bfC\u00f3mo est\u00e1s? \u2014 Muy bien.",
    "\u4f60\u597d\u3002\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u5427\u3002",
    "\u0928\u092e\u0938\u094d\u0924\u0947\u0964 \u092f\u0939 \u090f\u0915 \u0935\u093e\u0915\u094d\u092f \u0939\u0948\u0964",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645\u060c \u0643\u064a\u0641 \u062d\u0627\u0644\u0643\u061f",
]

# Emoji used by the corpus and the fuzz generator. Kept as short strings so
# sequences (ZWJ, skin tone, variation selector, flags) are visible.
EMOJI_SAMPLES: list[str] = [
    "\U0001f600",
    "\U0001f603",
    "\U0001f604",
    "\U0001f601",
    "\U0001f606",
    "\U0001f605",
    "\U0001f923",
    "\U0001f602",
    "\U0001f642",
    "\U0001f643",
    "\U0001f609",
    "\U0001f60a",
    "\U0001f970",
    "\U0001f60d",
    "\U0001f618",
    "\U0001f61c",
    "\U0001f92a",
    "\U0001f911",
    "\U0001f917",
    "\U0001f92d",
    "\U0001f914",
    "\U0001f610",
    "\U0001f611",
    "\U0001f636",
    "\U0001f644",
    "\U0001f62c",
    "\U0001f634",
    "\U0001f971",
    "\U0001f634",
    "\U0001f62b",
    "\U0001f44b",
    "\U0001f91d",
    "\U0001f44d",
    "\U0001f44e",
    "\U0001f44f",
    "\U0001f64c",
    "\U0001f450",
    "\U0001f64f",
    "\U0001f4aa",
    "\U0001f9be",
    "\U0001f440",
    "\U0001f441\ufe0f\u200d\U0001f5e8\ufe0f",
    "\U0001f9e0",
    "\U0001f9b7",
    "\U0001f415",
    "\U0001f408",
    "\U0001f431",
    "\U0001f436",
    "\U0001f42d",
    "\U0001f439",
    "\U0001f430",
    "\U0001f98a",
    "\U0001f43b",
    "\U0001f43c",
    "\U0001f428",
    "\U0001f42f",
    "\U0001f981",
    "\U0001f42e",
    "\U0001f437",
    "\U0001f438",
    "\U0001f414",
    "\U0001f427",
    "\U0001f426",
    "\U0001f985",
    "\U0001f986",
    "\U0001f989",
    "\U0001f41d",
    "\U0001f41e",
    "\U0001f98b",
    "\U0001f40c",
    "\U0001f41f",
    "\U0001f420",
    "\U0001f42c",
    "\U0001f433",
    "\U0001f419",
    "\U0001f991",
    "\U0001f980",
    "\U0001f99e",
    "\U0001f339",
    "\U0001f33b",
    "\U0001f33c",
    "\U0001f337",
    "\U0001f332",
    "\U0001f333",
    "\U0001f334",
    "\U0001f335",
    "\U0001f340",
    "\U0001f344",
    "\U0001f35e",
    "\U0001f35c",
    "\U0001f355",
    "\U0001f366",
    "\U0001f36b",
    "\U0001f369",
    "\U0001f370",
    "\U0001f382",
    "\U0001f377",
    "\U0001f37a",
    "\u2615",
    "\U0001f375",
    "\u26bd",
    "\U0001f3c0",
    "\U0001f3c8",
    "\U0001f3be",
    "\U0001f3d0",
    "\U0001f3b1",
    "\U0001f3af",
    "\U0001f3ae",
    "\U0001f3b2",
    "\U0001f3b5",
    "\U0001f3b8",
    "\U0001f3b9",
    "\U0001f3ba",
    "\U0001f3bb",
    "\U0001f3ac",
    "\U0001f3a8",
    "\U0001f3ad",
    "\U0001f680",
    "\U0001f6f8",
    "\U0001f6eb",
    "\U0001f30d",
    "\U0001f30e",
    "\U0001f30f",
    "\U0001f31e",
    "\U0001f31f",
    "\u2b50",
    "\U0001f320",
    "\u26a1",
    "\u2600\ufe0f",
    "\U0001f324\ufe0f",
    "\U0001f327\ufe0f",
    "\u2744\ufe0f",
    "\U0001f308",
    "\U0001f525",
    "\U0001f4a7",
    "\U0001f30a",
    "\U0001f3f3\ufe0f",
    "\U0001f3f4",
    "\U0001f3f3\ufe0f\u200d\U0001f308",
    "\U0001f3f4\u200d\u2620\ufe0f",
    "\U0001f1e8\U0001f1e6",
    "\U0001f1fa\U0001f1f8",
    "\U0001f1ec\U0001f1e7",
    "\U0001f1eb\U0001f1f7",
    "\U0001f1e9\U0001f1ea",
    "\U0001f1ef\U0001f1f5",
    "\U0001f1e8\U0001f1f3",
    "\U0001f1ee\U0001f1f3",
    "\U0001f1e7\U0001f1f7",
    "\U0001f1f2\U0001f1fd",
    "\U0001f1f0\U0001f1f7",
    "\U0001f1f8\U0001f1e6",
    "\U0001f1f9\U0001f1f7",
    "\U0001f1f3\U0001f1f1",
    "\U0001f1e6\U0001f1fa",
    "1\ufe0f\u20e3",
    "2\ufe0f\u20e3",
    "\u2764\ufe0f",
    "\U0001f494",
    "\U0001f495",
    "\U0001f4af",
    "\u2705",
    "\u274c",
    "\u2757",
    "\u2753",
    "\u203c\ufe0f",
    "\u2049\ufe0f",
    "\U0001f469",
    "\U0001f468",
    "\U0001f466",
    "\U0001f467",
    "\U0001f9d1",
    "\U0001f469\U0001f3fb",
    "\U0001f469\U0001f3fd",
    "\U0001f469\U0001f3ff",
    "\U0001f44d\U0001f3fb",
    "\U0001f44d\U0001f3fd",
    "\U0001f44d\U0001f3ff",
    "\U0001f469\u200d\U0001f4bb",
    "\U0001f468\u200d\U0001f4bb",
    "\U0001f469\u200d\U0001f3a8",
    "\U0001f468\u200d\U0001f373",
    "\U0001f9d1\u200d\U0001f33e",
    "\U0001f469\u200d\U0001f4bc",
    "\U0001f468\u200d\U0001f680",
    "\U0001f9d1\u200d\U0001f692",
    "\U0001f415\u200d\U0001f9ba",
    "\U0001f469\u200d\u2764\ufe0f\u200d\U0001f468",
    "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
    "\U0001f469\u200d\U0001f469\u200d\U0001f466",
    "\U0001f468\u200d\U0001f468\u200d\U0001f466\u200d\U0001f466",
    "\U0001f3c3\u200d\u2640\ufe0f",
    "\U0001f3c3\u200d\u2642\ufe0f",
    "\U0001f574\ufe0f",
    "\U0001f6b6\u200d\u2640\ufe0f",
    "\U0001f9d8\u200d\u2642\ufe0f",
    "\U0001f9b8\u200d\u2640\ufe0f",
    "\U0001f6f5",
    "\U0001f6b2",
    "\U0001f697",
    "\U0001f695",
    "\U0001f68c",
    "\U0001f682",
    "\u2708\ufe0f",
    "\U0001f6f6",
    "\U0001f6f3\ufe0f",
    "\U0001f3f0",
    "\U0001f3ef",
    "\U0001f5fc",
    "\U0001f5fd",
    "\U0001f309",
    "\U0001f5fa\ufe0f",
    "\U0001f9f1",
    "\U0001f9f2",
    "\U0001f527",
    "\U0001f528",
    "\U0001f529",
    "\U0001f52c",
    "\U0001f52d",
    "\U0001f4bb",
    "\U0001f5a5\ufe0f",
    "\U0001f5a8\ufe0f",
    "\U0001f4f1",
    "\U0001f4de",
    "\U0001f4e7",
    "\U0001f4e8",
    "\U0001f4e9",
    "\U0001f4e4",
    "\U0001f4e5",
    "\U0001f4e6",
    "\U0001f4e3",
    "\U0001f50b",
    "\U0001f50c",
    "\U0001f4a1",
    "\U0001f526",
    "\U0001f56f\ufe0f",
    "\U0001f9f9",
    "\U0001f9fa",
    "\U0001f9fb",
    "\U0001f9fc",
    "\U0001f9fd",
    "\U0001f9f0",
    "\U0001f4da",
    "\U0001f4d6",
    "\U0001f4d5",
    "\U0001f4d7",
    "\U0001f4d8",
    "\U0001f4d9",
    "\U0001f4d3",
    "\U0001f4d4",
    "\U0001f4f0",
    "\U0001f4f0",
    "\U0001f5de\ufe0f",
]

# Added tokens present in the committed tokenizer.json (ids 151643..151664).
ADDED_TOKENS: list[str] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<tool_call>",
    "</tool_call>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
]

_WHITESPACE = [
    " ",
    "\t",
    "\n",
    "\r",
    "\v",
    "\f",
    "\u0085",
    "\u00a0",
    "\u1680",
    "\u2000",
    "\u2003",
    "\u2009",
    "\u2028",
    "\u2029",
    "\u202f",
    "\u205f",
    "\u3000",
]

_CONTRACTION_STEMS = [
    "it",
    "that",
    "there",
    "here",
    "who",
    "what",
    "she",
    "he",
    "we",
    "they",
    "you",
    "i",
    "let",
    "do",
    "did",
    "does",
    "don",
    "won",
    "can",
    "could",
    "should",
    "would",
    "isn",
    "aren",
    "wasn",
    "weren",
    "hasn",
    "haven",
]

_CONTRACTION_SUFFIXES = ["s", "t", "re", "ve", "m", "ll", "d"]

_DIGIT_SCRIPTS = [
    "0123456789",
    "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669",
    "\u0966\u0967\u0968\u0969\u096a\u096b\u096c\u096d\u096e\u096f",
    "\uff10\uff11\uff12\uff13\uff14\uff15\uff16\uff17\uff18\uff19",
]

_PUNCTUATION = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"

# Base characters used to build combining-mark cases: letters from several
# scripts so the mark follows both precomposed-friendly and other bases.
_COMBINING_BASES = [
    "a",
    "e",
    "i",
    "o",
    "u",
    "n",
    "c",
    "s",
    "z",
    "A",
    "E",
    "O",
    "U",
    "R",
    "\u0430",
    "\u0435",
    "\u0438",
    "\u043e",
    "\u0915",
    "\u0916",
    "\u0924",
    "\u0928",
    "\u0645",
    "\u0647",
    "\u05d0",
    "\u03b1",
    "\u03b5",
]

_COMBINING_MARKS = [
    "\u0300",
    "\u0301",
    "\u0302",
    "\u0303",
    "\u0304",
    "\u0306",
    "\u0307",
    "\u0308",
    "\u030a",
    "\u030b",
    "\u030c",
    "\u0323",
    "\u0324",
    "\u0327",
    "\u0328",
    "\u0331",
    "\u0345",
    "\u093c",
    "\u094d",
    "\u0651",
]


def _case_variants(word: str) -> list[str]:
    return [word.lower(), word.title(), word.upper()]


def _generated_edge_cases() -> list[str]:
    out: list[str] = []
    # Contractions across stems, suffixes and case shapes.
    for stem in _CONTRACTION_STEMS:
        for suffix in _CONTRACTION_SUFFIXES:
            out.append(f"{stem}'{suffix}")
        for suffix in _CONTRACTION_SUFFIXES:
            out.append(f"{stem.upper()}'{suffix.upper()}")
        for suffix in _CONTRACTION_SUFFIXES:
            out.append(f"{stem.title()}'{suffix.title()}")
    for phrase in ["don't stop", "we'll see", "I'm here", "they've gone", "he'd know"]:
        for variant in _case_variants(phrase):
            out.append(variant)
    # Digit runs, per script, growing lengths.
    for digits in _DIGIT_SCRIPTS:
        for length in range(1, 17):
            out.append("".join(digits[index % 10] for index in range(length)))
    # Number shapes with separators.
    for separator in [".", ",", "-", "_", " ", "/", ":"]:
        out.append(f"12{separator}34")
        out.append(f"1{separator}2{separator}3")
        out.append(f"2026{separator}10{separator}17")
    # Whitespace in every context: before, after, between, alone.
    for ws in _WHITESPACE:
        out.append(f"alpha{ws}beta")
        out.append(f"{ws}alpha")
        out.append(f"alpha{ws}")
        out.append(f"{ws}alpha{ws}beta{ws}")
        out.append(f"alpha{ws}{ws}beta")
        out.append(f"123{ws}456")
    # Mixed whitespace runs.
    for ws in _WHITESPACE[1:]:
        out.append(f"a {ws} b")
        out.append(f"a{ws} b")
        out.append(f"a {ws}b")
        out.append(f"a{ws}\n b")
    for length in range(2, 9):
        out.append("a" + " " * length + "b")
        out.append("a" + "\t" * length + "b")
        out.append(" " * length + "b")
        out.append("a" + " " * length)
        out.append("\u00a0" * length + "b")
        out.append("a" + "\u3000" * length + "b")
    # CR/LF permutations.
    for a in ["", " ", "\t", "a"]:
        for b in ["\r", "\n", "\r\n"]:
            for c in ["", " ", "b"]:
                out.append(f"{a}{b}{c}")
    for length in range(1, 7):
        out.append("x" + "\r\n" * length + "y")
        out.append("\n" * length)
        out.append("\r" * length)
    # Punctuation runs and word/punctuation interleavings.
    for ch in _PUNCTUATION:
        for length in [1, 2, 3, 5]:
            out.append(ch * length)
        out.append(f"word{ch}word")
        out.append(f"{ch}word")
        out.append(f"word{ch}")
        out.append(f" {ch}")
        out.append(f" {ch}word")
    # Special tokens in surrounding text.
    for token in ADDED_TOKENS:
        out.append(f"abc{token}def")
        out.append(f"{token}leading")
        out.append(f"trailing{token}")
        out.append(f" {token} ")
        out.append(f"word {token} word")
    for pair in [
        ("<|im_start|>", "<|im_end|>"),
        ("<|vision_start|>", "<|vision_end|>"),
        ("<|fim_prefix|>", "<|fim_suffix|>"),
        ("<|endoftext|>", "<|endoftext|>"),
        ("<tool_call>", "</tool_call>"),
    ]:
        out.append(f"{pair[0]}payload{pair[1]}")
        out.append(f"a{pair[0]}b{pair[1]}c")
    # Combining marks in several arrangements.
    for base in _COMBINING_BASES:
        for mark in _COMBINING_MARKS:
            out.append(base + mark)
        out.append(base + "".join(_COMBINING_MARKS[:3]))
        out.append(base + "".join(_COMBINING_MARKS[3:6]))
        out.append("x" + base + "".join(_COMBINING_MARKS[8:10]) + "y")
    # NFC/NFD pairs generated from precomposed words.
    nfc_sources = [
        "caf\u00e9",
        "na\u00efve",
        "r\u00e9sum\u00e9",
        "\u00c5ngstr\u00f6m",
        "Z\u00fcrich",
        "S\u00e3o Paulo",
        "se\u00f1or",
        "jalape\u00f1o",
        "pi\u00f1ata",
        "\u00fcber",
        "fran\u00e7ais",
        "Cura\u00e7ao",
        "Reykjav\u00edk",
        "M\u00fcnchen",
        "K\u00f6ln",
        "D\u00fcsseldorf",
        "Krak\u00f3w",
        "\u0141\u00f3d\u017a",
        "Budapest",
        "Bucure\u0219ti",
        "\u0130stanbul",
        "\u00c7anakkale",
        "Malm\u00f6",
        "G\u00f6teborg",
        "K\u00f8benhavn",
        "\u00c5rhus",
        "Troms\u00f8",
        "\u00de\u00f3rsh\u00f6fn",
        "\u00d6\u00f6dinen",
        "\u0130zmir",
        "\u0160koda",
        "\u010ce\u0161tina",
        "\u015eehir",
        "\u0100c\u0101rya",
        "H\u0101ngzh\u014du",
        "Hangzhou",
    ]
    for source in nfc_sources:
        nfc = unicodedata.normalize("NFC", source)
        nfd = unicodedata.normalize("NFD", source)
        out.append(nfc)
        out.append(nfd)
        if nfd != nfc:
            out.append(nfc.upper())
            out.append(nfd.lower())
    # Hangul syllables and decomposed jamo.
    for syllable in "\uac00\uac01\uac04\uac10\ud55c\uad6d\uae00\uc790\ub3d9\ucc28\ubc88\ud638":
        out.append(syllable)
        out.append(unicodedata.normalize("NFD", syllable))
    # Emoji alone, repeated, and inside text.
    for emoji in EMOJI_SAMPLES:
        out.append(emoji)
        out.append(f"word{emoji}")
        out.append(f"{emoji}word")
        out.append(f"a{emoji}b")
    for emoji in EMOJI_SAMPLES[:40]:
        out.append(emoji * 3)
        out.append(f"{emoji} {emoji}")
        out.append(f"{emoji}.{emoji}!")
    # Explicit sequences that combine ZWJ / skin tone / flags / selectors.
    out.extend(
        [
            "\U0001f469\U0001f3fd\u200d\U0001f680",
            "\U0001f468\U0001f3fb\u200d\U0001f9b0",
            "\U0001f9d1\U0001f3ff\u200d\U0001f9bd",
            "\U0001f1fa\U0001f1f3\U0001f1e8\U0001f1e6",
            "\U0001f1e6\U0001f1f6\U0001f1e8\U0001f1fa",
            "\u0023\ufe0f\u20e3\u002a\ufe0f\u20e3",
            "\u0030\ufe0f\u20e3\u0039\ufe0f\u20e3",
            "\U0001f441\ufe0f\u200d\U0001f5e8\ufe0f",
            "\U0001f3f3\ufe0f\u200d\u26a7\ufe0f",
            "\U0001f43b\u200d\u2744\ufe0f",
            "\U0001f9d1\u200d\U0001f4bb",
            "\U0001f9d1\u200d\U0001f9b3",
            "\U0001f9d1\u200d\U0001f9af",
            "\U0001f9d1\u200d\U0001f384",
        ]
    )
    return out


def _wikitext_lines_and_paragraphs() -> list[str]:
    text = EXCERPT_PATH.read_text(encoding="utf-8")
    pieces: list[str] = []
    for line in text.splitlines():
        if line.strip():
            pieces.append(line)
    for paragraph in text.split("\n\n"):
        stripped = paragraph.strip("\n")
        if stripped.strip():
            pieces.append(stripped)
    return pieces


def golden_texts() -> list[str]:
    """Return the ordered, de-duplicated golden corpus strings."""
    ordered: list[str] = []
    seen: set[str] = set()

    def push(piece: str) -> None:
        if piece not in seen:
            seen.add(piece)
            ordered.append(piece)

    for text in EDGE_CASE_STRINGS:
        push(text)
    for text in _generated_edge_cases():
        push(text)
    for text in MULTILINGUAL_SENTENCES:
        push(text)
    for text in _wikitext_lines_and_paragraphs():
        push(text)
    return ordered


# ---------------------------------------------------------------------------
# Fuzz corpus
# ---------------------------------------------------------------------------

_FUZZ_ASCII_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_FUZZ_ASCII_DIGITS = "0123456789"
_FUZZ_ASCII_PUNCT = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
_FUZZ_LATIN1 = "".join(chr(cp) for cp in range(0xA0, 0x100))
_FUZZ_LATIN_EXT = "".join(chr(cp) for cp in range(0x100, 0x180))
_FUZZ_CJK = (
    "\u4e00\u4e01\u4e03\u4e07\u4e08\u4e09\u4e0a\u4e0b\u4e0d\u4e0e\u4e0f"
    "\u4e10\u4e11\u4e13\u4e14\u4e15\u4e16\u4e18\u4e19\u4e1a\u4e1b\u4e1c\u4e1d"
    "\u4e24\u4e25\u4e27\u4e28\u4e2a\u4e2b\u4e2c\u4e2d\u4e2e\u4e30\u4e32\u4e34"
    "\u53cb\u53cd\u53d7\u53d8\u53d9\u53db\u53e1\u53f0\u53f3\u53f7\u54c0\u54c1"
    "\u65e5\u65e6\u65e8\u65e9\u65ec\u65ed\u65f1\u65f6\u6606\u660e\u6625\u6628"
    "\u6c34\u6c38\u706b\u706d\u706f\u7075\u7076\u7078\u707c\u707e\u4f60\u597d"
    "\u4e16\u754c\u8c22\u8c22\u518d\u89c1\u65e9\u5b89\u6536\u5230\u660e\u767d"
)
_FUZZ_HANGUL = (
    "\uac00\uac01\uac04\uac10\ud55c\uad6d\uae00\uc790\ub3d9\ucc28\ubc88\ud638"
    "\uc548\ub155\ud558\uc138\uc694\ubc18\uac11\uc2b5\ub2c8\ub2e4"
)
_FUZZ_ARABIC = (
    "\u0627\u0628\u062a\u062b\u062c\u062d\u062e\u062f\u0630\u0631\u0632\u0633"
    "\u0634\u0635\u0636\u0637\u0638\u0639\u063a\u0641\u0642\u0643\u0644\u0645"
    "\u0646\u0647\u0648\u064a\u0623\u0625\u0624\u0626\u0629\u0649\u064a"
)
_FUZZ_DEVANAGARI = (
    "\u0905\u0906\u0907\u0908\u0909\u090a\u090f\u0910\u0913\u0914\u0915\u0916"
    "\u0917\u0918\u0919\u091a\u091b\u091c\u091d\u091e\u091f\u0920\u0921\u0922"
    "\u0923\u0924\u0925\u0926\u0927\u0928\u092a\u092b\u092c\u092d\u092e\u092f"
    "\u0930\u0932\u0935\u0936\u0937\u0938\u0939\u093e\u093f\u0940\u0941\u0942"
)
_FUZZ_COMBINING = "".join(_COMBINING_MARKS)
_FUZZ_EMOJI = "".join(EMOJI_SAMPLES)
_FUZZ_WHITESPACE = "".join(_WHITESPACE) + "\r\n"
_FUZZ_DIGITS = "".join(_DIGIT_SCRIPTS)

_FUZZ_SEGMENTS: list[str] = [
    "hello",
    "world",
    "tokenizer",
    "don't",
    "we'll",
    "I'm",
    "2026",
    "42",
    "3.14",
    "caf\u00e9",
    "e\u0301",
    "\u4e2d\u6587",
    "\u0645\u0631\u062d\u0628\u0627",
    "\u0928\u092e\u0938\u094d\u0924\u0947",
    "\u00a0",
    "\u3000",
    " ",
    "  ",
    "\t",
    "\r\n",
    "\n",
    "\r",
    "!",
    "!!!",
    "...",
    "?",
    "()",
    "<>",
    "\u2014",
    "abc",
    "XYZ",
    "12ab34",
    "\U0001f600",
    "\U0001f44d",
    "\U0001f469\u200d\U0001f4bb",
    "\U0001f1e8\U0001f1e6",
]


def _fuzz_pools() -> dict[str, str]:
    return {
        "ascii": _FUZZ_ASCII_LETTERS + _FUZZ_ASCII_DIGITS + _FUZZ_ASCII_PUNCT,
        "latin1": _FUZZ_LATIN1,
        "latin_ext": _FUZZ_LATIN_EXT,
        "cjk": _FUZZ_CJK + _FUZZ_HANGUL,
        "arabic": _FUZZ_ARABIC,
        "devanagari": _FUZZ_DEVANAGARI,
        "combining": _FUZZ_COMBINING,
        "emoji": _FUZZ_EMOJI,
        "whitespace": _FUZZ_WHITESPACE,
        "digits": _FUZZ_DIGITS,
    }


def _fuzz_string(rng: random.Random, pools: dict[str, str], excerpt: str) -> str:
    mode = rng.randrange(9)
    if mode == 0:
        # Random characters from the mixed pool.
        n = rng.randint(0, 24)
        universe = "".join(pools.values())
        return "".join(rng.choice(universe) for _ in range(n))
    if mode == 1:
        # Concatenated segments: words, whitespace runs, punctuation, emoji.
        n = rng.randint(0, 8)
        return "".join(rng.choice(_FUZZ_SEGMENTS) for _ in range(n))
    if mode == 2:
        # Whitespace and CR/LF runs.
        n = rng.randint(1, 16)
        return "".join(rng.choice(["\r", "\n", "\r\n", " ", "\t", "\u00a0", "\u3000"]) for _ in range(n))
    if mode == 3:
        # Digit runs from several scripts.
        n = rng.randint(1, 24)
        return "".join(rng.choice(pools["digits"]) for _ in range(n))
    if mode == 4:
        # Base characters followed by combining marks, in a few arrangements.
        base = rng.choice(pools["ascii"] + pools["latin_ext"] + pools["devanagari"])
        n_marks = rng.randint(1, 4)
        marks = "".join(rng.choice(pools["combining"]) for _ in range(n_marks))
        tail = rng.choice(["", " ", "b", "\u0301"])
        return base + marks + tail
    if mode == 5:
        # Emoji sequences with the occasional word.
        n = rng.randint(1, 6)
        body = "".join(rng.choice(EMOJI_SAMPLES) for _ in range(n))
        return rng.choice(["", "a", "word "]) + body + rng.choice(["", "!", " b"])
    if mode == 6:
        # A contiguous slice of the WikiText excerpt.
        if not excerpt:
            return ""
        start = rng.randrange(len(excerpt))
        length = rng.randint(0, 40)
        return excerpt[start : start + length]
    if mode == 7:
        # Alternating letter and digit runs.
        out: list[str] = []
        for _ in range(rng.randint(1, 6)):
            out.append(rng.choice(["a", "bc", "word", "\u00e9", "\u4e2d\u6587"]))
            out.append(rng.choice(["1", "42", "2026"]))
        return rng.choice(["", " "]).join(out)
    # A word with mixed whitespace as separators.
    separators = ["", " ", "  ", "\t", "\r\n", "\n", "\u00a0", "\u3000"]
    words = [
        rng.choice(["alpha", "beta", "caf\u00e9", "\u4f60\u597d", "\u0645\u0631\u062d\u0628\u0627", "42", "\U0001f600"])
        for _ in range(rng.randint(1, 5))
    ]
    return "".join(w + rng.choice(separators) for w in words)


def fuzz_texts(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    pools = _fuzz_pools()
    excerpt = EXCERPT_PATH.read_text(encoding="utf-8") if EXCERPT_PATH.is_file() else ""
    return [_fuzz_string(rng, pools, excerpt) for _ in range(n)]


# ---------------------------------------------------------------------------
# Classic-bug cases (named_cases.json)
# ---------------------------------------------------------------------------

_NAMED_CONTRACTIONS = [
    "DON'T",
    "We'Ll",
    "I'M",
    "don't stop",
    "DON'T STOP",
    "It'S Here",
    "You'Re",
    "SHE'D",
    "we've",
    "o'clock",
]

_NAMED_DIGITS = [
    "2026",
    "3.14159",
    "0",
    "42",
    "1,234.56",
    "1234567890",
    "\u0661\u0662\u0663",
    "\u0967\u0968\u0969",
    "v1.2.3",
]

_NAMED_TRAILING_WHITESPACE = [
    "a   b",
    "x  \n",
    "trailing   ",
    "a  b",
    "x ",
    "x\t",
    "\t\t",
    "a\t\tb",
    "x \n ",
    "  ",
]

# ChatML strings (Qwen2.5's chat template) and other added-token spellings.
_NAMED_SPECIAL_TOKENS = [
    "<|im_start|>user\nhello<|im_end|>",
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
    "assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "abc<|endoftext|>def",
    "<|endoftext|>",
    'a<tool_call>{"name": "f"}</tool_call>b',
]

# Strings whose NFC form differs, so normalization must happen before the
# split regex and BPE (canonical composition and canonical reordering).
_NAMED_NFC_BEFORE_SPLIT = [
    "cafe\u0301",
    "q\u0307\u0323",
    "A\u030a",
    "e\u0301",
    "\u1100\u1161",
    "n\u0303",
    "de\u0301ja\u0300 vu",
]


def load_tokenizer_without_added(path: Path) -> Tokenizer:
    """The pinned tokenizer with its added-token list removed.

    Encoding with this instance is the reference for ``parse_special=false``:
    the added-token spellings go through the ordinary BPE path.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    data["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


def named_cases(tokenizer: Tokenizer) -> dict:
    without_added = load_tokenizer_without_added(find_tokenizer_path())

    def simple(texts: list[str]) -> list[dict]:
        return [{"text": text, "ids": encode_ids(tokenizer, text)} for text in texts]

    return {
        "contractions": simple(_NAMED_CONTRACTIONS),
        "digits": simple(_NAMED_DIGITS),
        "trailing_whitespace": simple(_NAMED_TRAILING_WHITESPACE),
        "special_tokens": [
            {
                "text": text,
                "ids_special": encode_ids(tokenizer, text),
                "ids_plain": encode_ids(without_added, text),
            }
            for text in _NAMED_SPECIAL_TOKENS
        ],
        "nfc_before_split": [
            {
                "text": text,
                "nfc": unicodedata.normalize("NFC", text),
                "ids": encode_ids(tokenizer, text),
            }
            for text in _NAMED_NFC_BEFORE_SPLIT
        ],
    }


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _records(texts: Iterable[str], tokenizer: Tokenizer) -> list[dict]:
    records = []
    for text in texts:
        records.append({"text": text, "ids": encode_ids(tokenizer, text)})
    return records


# Unicode line boundaries that must stay escaped so that every record is one
# physical line for line-oriented readers (LF and CR are already escaped by
# json.dumps; these three are not).
_LINE_BOUNDARY_ESCAPES = {
    "\u0085": "\\u0085",
    "\u2028": "\\u2028",
    "\u2029": "\\u2029",
}


def _jsonl_bytes(records: list[dict]) -> bytes:
    lines = []
    for record in records:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        for char, escaped in _LINE_BOUNDARY_ESCAPES.items():
            line = line.replace(char, escaped)
        lines.append(line)
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_golden_bytes(tokenizer: Tokenizer) -> bytes:
    return _jsonl_bytes(_records(golden_texts(), tokenizer))


def build_fuzz_bytes(tokenizer: Tokenizer, seed: int, n: int) -> bytes:
    return _jsonl_bytes(_records(fuzz_texts(seed, n), tokenizer))


def build_named_bytes(tokenizer: Tokenizer) -> bytes:
    text = json.dumps(named_cases(tokenizer), ensure_ascii=False, indent=2)
    for char, escaped in _LINE_BOUNDARY_ESCAPES.items():
        text = text.replace(char, escaped)
    return (text + "\n").encode("utf-8")


def _check_file(path: Path, expected: bytes) -> int:
    if not path.is_file():
        print(f"MISSING {path.relative_to(REPO_ROOT)}", file=sys.stderr)
        return 1
    if path.read_bytes() != expected:
        print(f"DRIFT {path.relative_to(REPO_ROOT)}", file=sys.stderr)
        return 1
    return 0


def check_committed(tokenizer: Tokenizer) -> int:
    failures = 0
    failures += _check_file(GOLDEN_PATH, build_golden_bytes(tokenizer))
    failures += _check_file(FUZZ_PATH, build_fuzz_bytes(tokenizer, DEFAULT_FUZZ_SEED, DEFAULT_FUZZ_N))
    failures += _check_file(NAMED_PATH, build_named_bytes(tokenizer))
    if failures:
        return 1
    print(
        f"OK {GOLDEN_PATH.relative_to(REPO_ROOT)}, {FUZZ_PATH.relative_to(REPO_ROOT)} "
        f"and {NAMED_PATH.relative_to(REPO_ROOT)}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", action="store_true", help="write the golden corpus")
    parser.add_argument("--fuzz", action="store_true", help="write the fuzz corpus")
    parser.add_argument("--named", action="store_true", help="write the named classic-bug cases")
    parser.add_argument("--seed", type=int, default=DEFAULT_FUZZ_SEED, help="fuzz seed")
    parser.add_argument("--n", type=int, default=DEFAULT_FUZZ_N, help="fuzz string count")
    parser.add_argument("--out", type=Path, default=None, help="write --fuzz output to this path")
    parser.add_argument(
        "--check", action="store_true", help="verify the committed files byte for byte"
    )
    parser.add_argument("--tokenizer", type=Path, default=None, help="path to the pinned tokenizer.json")
    args = parser.parse_args(argv)

    if not (args.corpus or args.fuzz or args.named or args.check):
        parser.error("pick at least one of --corpus, --fuzz, --named, --check")
    if args.out is not None and not args.fuzz:
        parser.error("--out requires --fuzz")

    tokenizer = load_tokenizer(find_tokenizer_path(args.tokenizer))

    if args.check:
        return check_committed(tokenizer)

    if args.corpus:
        texts = golden_texts()
        if len(texts) < MIN_GOLDEN_STRINGS:
            raise SystemExit(f"golden corpus has {len(texts)} strings; need at least {MIN_GOLDEN_STRINGS}")
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_bytes(build_golden_bytes(tokenizer))
        print(f"wrote {GOLDEN_PATH.relative_to(REPO_ROOT)} ({len(texts)} strings)")

    if args.fuzz:
        target = args.out if args.out is not None else FUZZ_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(build_fuzz_bytes(tokenizer, args.seed, args.n))
        shown = target if args.out is not None else target.relative_to(REPO_ROOT)
        print(f"wrote {shown} ({args.n} strings, seed {args.seed})")

    if args.named:
        CORPUS_DIR.mkdir(parents=True, exist_ok=True)
        NAMED_PATH.write_bytes(build_named_bytes(tokenizer))
        print(f"wrote {NAMED_PATH.relative_to(REPO_ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
