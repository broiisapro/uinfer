"""Fake ``llama-bench`` for the ``uinfer-bench`` tests.

Emits a deterministic `llama-bench -o json` array (one prompt-processing entry
and one generation entry) for the ``-m/-p/-n/-t/-r`` flags it is given.
``FAKE_LLAMA_PP`` (default 500) and ``FAKE_LLAMA_TG`` (default 60) set the
per-sample tok/s; ``FAKE_LLAMA_LOG`` appends the argv for assertions.
``FAKE_LLAMA_BACKENDS`` (default ``CPU``) is what the build says it was built for.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def value(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def main(argv: list[str]) -> int:
    log = os.environ.get("FAKE_LLAMA_LOG")
    if log:
        with Path(log).open("a", encoding="utf-8") as sink:
            sink.write(" ".join(argv) + "\n")
    options = {}
    index = 0
    while index < len(argv):
        if argv[index].startswith("-"):
            key = argv[index].lstrip("-")
            if index + 1 < len(argv) and not argv[index + 1].startswith("-"):
                options[key] = argv[index + 1]
                index += 2
            else:
                options[key] = "true"
                index += 1
        else:
            index += 1
    model = options.get("m", "model.gguf")
    prompt = int(options.get("p", 128))
    generation = int(options.get("n", 128))
    threads = int(options.get("t", 4))
    repetitions = int(options.get("r", 5))
    pp_tps = value("FAKE_LLAMA_PP", 500.0)
    tg_tps = value("FAKE_LLAMA_TG", 60.0)
    base = {
        "build_commit": "fakedead",
        "build_number": 0,
        "cpu_info": "Fake CPU",
        "gpu_info": "",
        "backends": os.environ.get("FAKE_LLAMA_BACKENDS", "CPU"),
        "model_filename": model,
        "n_threads": threads,
        "n_gpu_layers": int(options.get("ngl", 0)),
    }
    entries = [
        dict(base, n_prompt=prompt, n_gen=0, avg_ts=pp_tps, samples_ts=[pp_tps] * repetitions),
        dict(base, n_prompt=0, n_gen=generation, avg_ts=tg_tps, samples_ts=[tg_tps] * repetitions),
    ]
    print(json.dumps(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
