"""llama.cpp baseline: pinned-build runner and `llama-bench` output mapping.

FR-1.27 compares μInfer against a pinned CPU-only llama.cpp build on GGUF files
converted from the same HF snapshot. `scripts/build_llamacpp.sh` produces the
binaries and the GGUF files and records their sha256s in `bench/llamacpp.lock`;
this module knows how to run `llama-bench` and how to map its JSON output into
the PRD §9 record schema.

`llama-bench -p P -n N -t K -ngl G -r R -o json` emits a JSON array with one
entry for prompt processing (``n_prompt > 0``) and one for token generation
(``n_gen > 0``) per (model, thread count). ``entries_to_records`` merges them
into one record per model and thread count, deriving median/min/max from the
per-repetition ``samples_ts`` (llama-bench's ``avg_ts`` is the mean, which is
not what the harness reports). ``engine_version`` defaults to the tag/commit
pinned in ``bench/llamacpp.lock``.

``G`` is 0 for the CPU rows. A Metal build runs with all layers on the GPU, and
its records say ``backend: "metal"``. A CPU-only build ignores ``-ngl``, so GPU
layers on a build without Metal are an error, not a mislabelled number.

The smoke check is: run `llama-bench` with the pinned binary and parse its
output with ``--parse``; no benchmark number leaves this module unlabelled.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = REPO_ROOT / "bench" / "llamacpp.lock"

SCHEMA = 1
ENGINE = "llama.cpp"


def locked_version() -> str:
    """``llama.cpp <tag> @ <commit>`` from the pinned lock, or ``llama.cpp``."""
    if not LOCK_PATH.is_file():
        return ENGINE
    fields = {}
    for line in LOCK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            fields[key] = value
    if fields.get("tag") and fields.get("commit"):
        return f"{ENGINE} {fields['tag']} @ {fields['commit']}"
    return ENGINE


def _command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _sysctl(name: str) -> str:
    return _command_output(["sysctl", "-n", name])


def machine_description() -> dict:
    """The machine fields recorded in every benchmark record (PRD §5)."""
    brand = _sysctl("machdep.cpu.brand_string")
    p_cores = _sysctl("hw.perflevel0.physicalcpu")
    e_cores = _sysctl("hw.perflevel1.physicalcpu")
    os_version = _command_output(["sw_vers", "-productVersion"])
    compiler = _command_output(["clang", "--version"]).splitlines()
    return {
        "cpu": brand or platform.processor() or platform.machine(),
        "p_cores": int(p_cores) if p_cores.isdigit() else 0,
        "e_cores": int(e_cores) if e_cores.isdigit() else 0,
        "os": f"macOS {os_version}" if os_version else platform.platform(),
        "compiler": compiler[0] if compiler else platform.python_compiler(),
    }


def variant_from_filename(filename: str) -> str:
    """Map a GGUF file name to the PRD variant label (``f32-gguf``, ``q8_0``)."""
    stem = Path(filename).name
    if "q8_0" in stem:
        return "q8_0"
    if "-f32" in stem or stem.endswith(".f32.gguf"):
        return "f32-gguf"
    return Path(stem).stem


def parse_llama_bench_json(text: str) -> list[dict]:
    """Parse `llama-bench -o json` output; raises ValueError on a bad shape."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"llama-bench output is not JSON: {error}") from error
    if not isinstance(data, list) or not all(isinstance(entry, dict) for entry in data):
        raise ValueError("llama-bench output must be a JSON array of objects")
    return data


def entry_backend(entry: dict) -> str:
    """``cpu`` or ``metal``, from the GPU layers asked for and the build's backends."""
    if int(entry.get("n_gpu_layers", 0)) == 0:
        return "cpu"
    built_for = str(entry.get("backends", ""))
    if not {"mtl", "metal"} & {name.strip().lower() for name in built_for.split(",")}:
        raise ValueError(f"llama-bench was built without Metal (backends: {built_for or 'unknown'})")
    return "metal"


def _tps_summary(entry: dict | None) -> dict:
    if entry is None:
        return {"median": 0.0, "min": 0.0, "max": 0.0}
    samples = [float(value) for value in entry.get("samples_ts") or []]
    if samples:
        return {
            "median": float(statistics.median(samples)),
            "min": float(min(samples)),
            "max": float(max(samples)),
        }
    average = float(entry.get("avg_ts", 0.0))
    return {"median": average, "min": average, "max": average}


def entries_to_records(
    entries: list[dict],
    engine_version: str | None = None,
    machine: dict | None = None,
    timestamp: str | None = None,
) -> list[dict]:
    """Merge prompt-processing and generation entries into PRD §9 records."""
    if engine_version is None:
        engine_version = locked_version()
        if engine_version == ENGINE:
            first = entries[0] if entries else {}
            build = first.get("build_commit", "")
            number = first.get("build_number", "")
            engine_version = f"{ENGINE} build {number} @ {build}".strip() if build else ENGINE
    if machine is None:
        machine = machine_description()
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    groups: dict[tuple[str, int], dict] = {}
    for entry in entries:
        key = (str(entry.get("model_filename", "")), int(entry.get("n_threads", 0)))
        group = groups.setdefault(key, {"pp": None, "tg": None})
        if int(entry.get("n_prompt", 0)) > 0:
            group["pp"] = entry
        if int(entry.get("n_gen", 0)) > 0:
            group["tg"] = entry

    records = []
    for (filename, threads), group in sorted(groups.items()):
        pp_entry, tg_entry = group["pp"], group["tg"]
        records.append(
            {
                "schema": SCHEMA,
                "engine": ENGINE,
                "variant": variant_from_filename(filename),
                "backend": entry_backend(pp_entry or tg_entry or {}),
                "threads": threads,
                "pp": int((pp_entry or {}).get("n_prompt", 0)),
                "tg": int((tg_entry or {}).get("n_gen", 0)),
                "pp_tps": _tps_summary(pp_entry),
                "tg_tps": _tps_summary(tg_entry),
                "engine_version": engine_version,
                "machine": machine,
                "timestamp": timestamp,
            }
        )
    return records


def run_llama_bench(
    binary: Path,
    model: Path,
    threads: int,
    pp: int = 128,
    tg: int = 128,
    repetitions: int = 5,
    gpu_layers: int = 0,
    timeout: float = 3600.0,
) -> tuple[list[dict], list[str]]:
    """Run `llama-bench` and return ``(records, command)`` in the PRD schema."""
    command = [
        str(binary),
        "-m",
        str(model),
        "-p",
        str(pp),
        "-n",
        str(tg),
        "-t",
        str(threads),
        "-ngl",
        str(gpu_layers),
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed (exit {result.returncode}): {result.stderr.strip()[-2000:]}"
        )
    entries = parse_llama_bench_json(result.stdout)
    return entries_to_records(entries), command


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parse", type=Path, required=True, help="llama-bench JSON output file ('-' for stdin)")
    parser.add_argument("--engine-version", default=None, help="override the engine version string")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    text = sys.stdin.read() if str(args.parse) == "-" else args.parse.read_text(encoding="utf-8")
    records = entries_to_records(
        parse_llama_bench_json(text), engine_version=args.engine_version
    )
    for record in records:
        print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
