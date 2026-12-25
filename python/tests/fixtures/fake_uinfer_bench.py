"""Fake ``uinfer`` for the ``uinfer-bench`` tests: implements ``bench --json``.

Prints exactly one PRD §9 record. Deterministic values come from the
environment so tests can drive the gates:

- ``FAKE_BENCH_PP``: pp128 tok/s median (default 1000).
- ``FAKE_BENCH_TG_F32``: f32 tg128 tok/s median (default 30).
- ``FAKE_BENCH_TG_INT8``: int8 tg128 tok/s median (default 80).
- ``FAKE_BENCH_LOG``: file to append the argv to (for invocation assertions).

The other subcommands exit 2; this stand-in only exists for the bench harness.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def value(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def main(argv: list[str]) -> int:
    log = os.environ.get("FAKE_BENCH_LOG")
    if log:
        with Path(log).open("a", encoding="utf-8") as sink:
            sink.write(" ".join(argv) + "\n")
    if not argv or argv[0] != "bench":
        print("fake_uinfer_bench: only 'bench' is implemented", file=sys.stderr)
        return 2
    options = {}
    index = 1
    while index < len(argv):
        if argv[index].startswith("--"):
            key = argv[index][2:]
            if index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                options[key] = argv[index + 1]
                index += 2
            else:
                options[key] = "true"
                index += 1
        else:
            index += 1
    quant = options.get("quant", "f32")
    threads = int(options.get("threads", 4))
    pp = int(options.get("pp", 128))
    tg = int(options.get("tg", 128))
    pp_tps = value("FAKE_BENCH_PP", 1000.0)
    tg_tps = value("FAKE_BENCH_TG_INT8" if quant == "int8" else "FAKE_BENCH_TG_F32", 80.0 if quant == "int8" else 30.0)
    record = {
        "schema": 1,
        "prompts": 0,
        "spec_k": 0,
        "engine": "uinfer",
        "variant": quant,
        "backend": options.get("backend", "neon"),
        "threads": threads,
        "pp": pp,
        "tg": tg,
        "pp_tps": {"median": pp_tps, "min": pp_tps, "max": pp_tps},
        "tg_tps": {"median": tg_tps, "min": tg_tps, "max": tg_tps},
        "engine_version": "fake-uinfer",
        "machine": {
            "cpu": "Fake CPU",
            "p_cores": 4,
            "e_cores": 6,
            "os": "fakeOS",
            "compiler": "fakecc",
        },
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
