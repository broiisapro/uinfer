#!/usr/bin/env python3
"""Writes the starting files of the fuzz targets into tests/fuzz/corpus.

Small, valid and different from each other: the fuzzer makes the damaged ones.
Needs only the standard library. Usage: python3 tests/fuzz/make_corpus.py
"""

import json
import struct
from pathlib import Path

FUZZ = Path(__file__).resolve().parent
CORPUS = FUZZ / "corpus"
FIXTURES = FUZZ.parent / "fixtures"

CONFIG = {
    "hidden_size": 32,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "vocab_size": 3,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": True,
}


def write(target: str, name: str, data: bytes) -> None:
    folder = CORPUS / target
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)


def compact(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def pattern(size: int) -> bytes:
    """Bytes that are valid as f32, f16, bf16 and int8: 0.0 and small numbers."""
    return bytes((i // 4) % 60 if i % 4 == 3 else 0 for i in range(size))


def safetensors(tensors: list[tuple[str, str, list[int], int]], metadata: dict | None) -> bytes:
    header: dict = {"__metadata__": metadata} if metadata else {}
    end = 0
    for name, dtype, shape, size in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + size]}
        end += size
    text = compact(header)
    return struct.pack("<Q", len(text)) + text + pattern(end)


def npy(version: int, shape: str, data: bytes) -> bytes:
    text = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape}, }}\n".encode()
    length = struct.pack("<H" if version == 1 else "<I", len(text))
    return b"\x93NUMPY" + bytes([version, 0]) + length + text + data


def uinfer(quant: str, matrix: str, group: int, embedding: str = "", tied: bool = True) -> bytes:
    c = CONFIG
    hidden, inner, vocab = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    kv = hidden // c["num_attention_heads"] * c["num_key_value_heads"]
    layer = "model.layers.0."
    shapes = {
        "model.embed_tokens.weight" if tied else "lm_head.weight": [vocab, hidden],
        layer + "input_layernorm.weight": [hidden],
        layer + "post_attention_layernorm.weight": [hidden],
        layer + "self_attn.q_proj.weight": [hidden, hidden],
        layer + "self_attn.q_proj.bias": [hidden],
        layer + "self_attn.k_proj.weight": [kv, hidden],
        layer + "self_attn.k_proj.bias": [kv],
        layer + "self_attn.v_proj.weight": [kv, hidden],
        layer + "self_attn.v_proj.bias": [kv],
        layer + "self_attn.o_proj.weight": [hidden, hidden],
        layer + "mlp.gate_proj.weight": [inner, hidden],
        layer + "mlp.up_proj.weight": [inner, hidden],
        layer + "mlp.down_proj.weight": [hidden, inner],
        "model.norm.weight": [hidden],
    }
    blocks = b""

    def place(size: int) -> int:
        nonlocal blocks
        blocks += bytes(-len(blocks) % 64)
        offset = len(blocks)
        blocks += pattern(size)
        return offset

    tensors = []
    for i, (name, shape) in enumerate(shapes.items()):
        kind = "f32" if len(shape) == 1 else embedding if i == 0 and embedding else matrix
        elements = shape[0] * (shape[1] if len(shape) == 2 else 1)
        scales = elements // group if group else 0
        data, scale = {
            "f32": (4 * elements, 0),
            "bf16": (2 * elements, 0),
            "q8_row": (elements, 4 * shape[0]),
            "q8_group": (elements, 4 * scales),
            "q4_group": (elements // 2, 2 * scales),
        }[kind]
        tensors.append(
            {
                "name": name,
                "kind": kind,
                "shape": shape,
                "group": group if kind.endswith("_group") else 0,
                "data_offset": place(data),
                "data_bytes": data,
                "scale_offset": place(scale) if scale else 0,
                "scale_bytes": scale,
            }
        )
    config = CONFIG | {"tie_word_embeddings": tied}
    header = compact({"config": config, "quant": quant, "tensors": tensors})
    start = b"UINF" + struct.pack("<II", 1, len(header)) + header
    return start + bytes(-len(start) % 64) + blocks


def tokenizer() -> dict:
    """The Qwen2.5 tokenizer.json, cut down to single bytes and a few merges."""
    source = FIXTURES / "qwen2.5-tokenizer" / "tokenizer.json"
    full = json.loads(source.read_text(encoding="utf-8"))
    singles = [token for token in full["model"]["vocab"] if len(token) == 1]
    merges = [["i", "n"], ["Ġ", "in"], "h e"]
    tokens = singles + ["in", "Ġin", "he"]
    full["model"]["vocab"] = {token: i for i, token in enumerate(tokens)}
    full["model"]["merges"] = merges
    full["added_tokens"] = full["added_tokens"][:3]
    for i, token in enumerate(full["added_tokens"]):
        token["id"] = len(tokens) + i
    return full


def main() -> None:
    types = [("a", "F32", [2, 3], 24), ("b", "F16", [3], 6), ("c", "BF16", [1, 1], 2)]
    write("safetensors", "types", safetensors([*types, ("d", "I8", [5], 5)], {"format": "pt"}))
    write("safetensors", "empty", safetensors([], None))
    write("safetensors", "scalar", safetensors([("x", "F32", [], 4)], None))

    write("config", "small", compact(CONFIG))
    write(
        "config", "qwen2.5", (FIXTURES / "qwen2.5-0.5b-config" / "config.json").read_bytes()
    )

    write("npy", "v1", npy(1, "(2, 3)", pattern(24)))
    write("npy", "v2", npy(2, "(1, 2, 1, 2)", pattern(16)))
    write("npy", "one", npy(1, "(1,)", pattern(4)))

    write("uinfer", "f32", uinfer("f32", "f32", 0))
    write("uinfer", "f32-untied", uinfer("f32", "f32", 0, tied=False))
    write("uinfer", "bf16", uinfer("bf16", "bf16", 0))
    write("uinfer", "int8", uinfer("int8", "q8_row", 0))
    write("uinfer", "int8-g32", uinfer("int8-g32", "q8_group", 32))
    write("uinfer", "int4", uinfer("int4", "q4_group", 32))
    write("uinfer", "int4-int8-embedding", uinfer("int4-rtn", "q4_group", 32, "q8_row"))

    write("tokenizer", "small", compact(tokenizer()))

    # Starting with a brace: the body of a chat request. Otherwise a whole request.
    hello = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
    write("server", "body", compact(hello))
    write(
        "server",
        "body-stream",
        compact(hello | {"stream": True, "stream_options": {"include_usage": True}}),
    )
    write(
        "server",
        "body-options",
        compact(
            {
                "model": "tiny",
                "messages": [
                    {"role": "system", "content": "e"},
                    {"role": "user", "content": "he \\n😀"},
                    {"role": "assistant", "content": "in"},
                    {"role": "user", "content": "<|im_end|>"},
                ],
                "max_completion_tokens": 3,
                "temperature": 0.5,
                "top_p": 0.9,
                "seed": -1,
                "stop": ["a", "in"],
                "n": 1,
            }
        ),
    )
    write("server", "models", b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
    text = compact(hello)
    head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n"
    head += b"Content-Type: application/json; charset=utf-8\r\n"
    write("server", "post", head + b"Content-Length: %d\r\n\r\n" % len(text) + text)
    text = compact(hello | {"stream": True})
    chunk = b"%x\r\n" % len(text) + text + b"\r\n0\r\n\r\n"
    write("server", "post-chunked", head + b"Transfer-Encoding: chunked\r\n\r\n" + chunk)


if __name__ == "__main__":
    main()
