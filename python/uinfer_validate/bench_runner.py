"""End-to-end benchmark harness ``uinfer-bench`` (FR-1.27, FR-1.28, FR-2.x, FR-3.4).

Runs prompt processing (pp=128) and decode (tg=128) for the requested engines,
5 repetitions per point with the median reported (min/max kept), at threads
{1, 4, 10} for the full suite, with a 10-second idle gap between engines. Every
record follows the PRD §9 JSONL schema and carries the machine description, and
all records are appended to ``bench/results/<YYYYMMDD>-<hostslug>.jsonl``.

Engine contracts (fixed here; the engines implement them):

- μInfer::

      uinfer bench --model DIR --backend B
                   --quant f32|int8|int8-dot|int8-g32|bf16|int4
                   --threads K [--threads-e N [--schedule static]]
                   --pp 128 --tg 128 --reps R --json

  prints exactly one PRD §9 record on stdout (``engine: "uinfer"``). With
  ``--threads-e N`` the engine adds N efficiency-core threads; the record's
  ``threads`` is then the total and it also carries ``threads_e`` and
  ``schedule`` (``static``, or ``dynamic``, the default).
- llama.cpp (via ``python/uinfer_validate/bench_llamacpp.py``)::

      llama-bench -m <gguf> -p 128 -n 128 -t K -ngl 0 -r R -o json

  on the F32 and Q8_0 GGUF files pinned in ``bench/llamacpp.lock``.
- PyTorch (via ``python/uinfer_validate/bench_torch.py``)::

      python -m uinfer_validate.bench_torch --model DIR --variant V
             --pp 128 --tg 128 --reps R --threads K

  with ``V`` in ``cpu-f32`` and ``mps-bf16``; the first generated token is
  excluded from decode timing and MPS is synchronized around every timed
  section. PyTorch is never used for goldens here.

Suites: ``full`` = threads {1, 4, 10}, 5 repetitions, 10 s gap; ``quick`` =
thread {4}, 1 repetition, no gap (the <30 s demo run). ``--repetitions``
replaces the number of a suite. Default engines are
``uinfer,llama.cpp,pytorch`` for ``full`` and ``uinfer`` for ``quick``.

``--phase 1`` (the default) runs f32 and int8 as above. ``--phase 2`` also runs
int8-dot, int8-g32 and bf16 on neon, and int8 on three thread mixes taken from
this machine's core counts: performance cores only, all cores with static
shares, and all cores with dynamic chunks. These need an engine that has the
options.

``--check-gates`` evaluates only the FR-1.28 gates from ``thresholds.py`` and
prints ``GATE PASS/FAIL int8_tg128_t4=… (>=50)``, ``GATE PASS/FAIL
int8_over_f32=… (>=2.0)`` and, when llama.cpp q8_0 records exist, ``INFO
uinfer_int8 vs llama.cpp_q8_0 tg128 t4 = …%``. With ``--phase 2`` it also
prints::

    GATE PASS int8_vs_llamacpp_q8_0_tg128_t4=<x>% (>=<limit>%)
    GATE PASS pp128_f32_speedup=<x> (>=<limit>)
    GATE PASS roofline_fraction_int8_t4=<x> (>=<limit>)

(or ``FAIL``; ``=missing`` is a FAIL). The speedup divides this run's f32/neon
pp128 at 4 threads by the one in ``--pp128-baseline``, a Phase 1 results file.
The fraction needs ``--bandwidth``, the JSON of the bandwidth microbenchmark,
and the model's ``config.json`` (see ``bench/roofline.py``). Records from mixed
cores (``threads_e`` above 0) never count towards a gate.

``--suite metal`` compares the GPU: μInfer f32 and int8 on ``metal``, llama.cpp
with every layer on the GPU (``--llama-bench`` must be the Metal build of
``scripts/build_llamacpp.sh --metal``) and PyTorch bf16 on MPS. It has no gates.

``--suite spec`` measures speculative decoding; see ``bench_spec.py``. ``--model``
is the target and ``--draft`` the draft model (default: ``Qwen2.5-0.5B-Instruct``
next to it).

``--phase 3`` instead adds int4/neon from ``--int4-model`` (default
``model-int4.uinfer`` in the model directory, written by ``uinfer-gptq``) and::

    GATE PASS int4_tg_over_int8_tg=<x> (>1.0)

which compares tg128 at 4 threads in the same run. A failed gate exits
1. Without ``--check-gates`` the run only records.

Hygiene: the harness refuses to run (exit 2) when other runner or agent
processes are detected busy, printing what it found, unless ``--allow-noisy``
is given. Benchmarks are only meaningful on an idle machine (PRD §5).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from uinfer_validate import bench_llamacpp, bench_spec
from uinfer_validate.parity import INT4_MODEL_NAME
from uinfer_validate.thresholds import (
    GATE2_INT8_VS_LLAMACPP_Q8_PCT,
    GATE_INT8_OVER_F32,
    GATE_INT8_TG128_T4_TOKS,
    PP128_F32_SPEEDUP_MIN,
    ROOFLINE_FRACTION_INT8_T4,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_GGUF_DIR = REPO_ROOT / "third_party_bench" / "gguf"

SCHEMA = 1
PP = 128
TG = 128
GATE_THREADS = 4

SUITES = {
    "full": {"threads": [1, 4, 10], "repetitions": 5, "gap_seconds": 10},
    "quick": {"threads": [4], "repetitions": 1, "gap_seconds": 0},
    "metal": {"threads": [4], "repetitions": 5, "gap_seconds": 10},
    "spec": {"threads": [bench_spec.THREADS], "repetitions": 5, "gap_seconds": 0},
}

UINFER_VARIANTS = (("f32", "neon"), ("int8", "neon"), ("f32", "accelerate"))
PHASE2_VARIANTS = (("int8-dot", "neon"), ("int8-g32", "neon"), ("bf16", "neon"))
INT4_VARIANT = ("int4", "neon")
METAL_VARIANTS = (("f32", "metal"), ("int8", "metal"))
METAL_GPU_LAYERS = 99  # more than the model has: all of them
THREAD_MIX_VARIANT = ("int8", "neon")
LLAMACPP_VARIANTS = (("f32-gguf", "Qwen2.5-0.5B-f32.gguf"), ("q8_0", "Qwen2.5-0.5B-q8_0.gguf"))
PYTORCH_VARIANTS = ("cpu-f32", "mps-bf16")

RECORD_KEYS = {
    "schema",
    "engine",
    "variant",
    "backend",
    "threads",
    "pp",
    "tg",
    "pp_tps",
    "tg_tps",
    "engine_version",
    "machine",
    "timestamp",
}

BUSY_PATTERNS = (
    "Runner.Listener",
    "runsvc",
    "cmake",
    "ninja",
    "ctest",
    "clang",
    "cc1",
    "pytest",
    "docker",
)
BUSY_CPU_PERCENT = 10.0


def host_slug() -> str:
    return re.sub(r"[^A-Za-z0-9-]+", "-", socket.gethostname()).strip("-") or "host"


def results_path(directory: Path, when: datetime | None = None) -> Path:
    when = when or datetime.now()
    return directory / f"{when.strftime('%Y%m%d')}-{host_slug()}.jsonl"


def validate_record(record: dict) -> None:
    missing = RECORD_KEYS - set(record)
    if missing:
        raise ValueError(f"benchmark record is missing {sorted(missing)}: {record}")
    if record["schema"] != SCHEMA:
        raise ValueError(f"unsupported benchmark schema {record['schema']}")


def is_mixed_core(record: dict) -> bool:
    return record.get("threads_e", 0) > 0


def mix_label(record: dict) -> str:
    """Names the thread mix of a mixed-core record; empty for any other."""
    if not is_mixed_core(record):
        return ""
    return f" ({record['threads_e']} E-core, {record.get('schedule')})"


def run_uinfer(
    engine: Path,
    model: Path,
    quant: str,
    backend: str,
    threads: int,
    repetitions: int,
    timeout: float = 3600.0,
    threads_e: int = 0,
    schedule: str | None = None,
) -> tuple[dict, list[str]]:
    mix = ["--threads-e", str(threads_e)] if threads_e else []
    if threads_e and schedule == "static":
        mix += ["--schedule", "static"]
    command = [
        str(engine),
        "bench",
        "--model",
        str(model),
        "--backend",
        backend,
        "--quant",
        quant,
        "--threads",
        str(threads),
        *mix,
        "--pp",
        str(PP),
        "--tg",
        str(TG),
        "--reps",
        str(repetitions),
        "--json",
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"uinfer bench failed (exit {result.returncode}): {result.stderr.strip()[-2000:]}"
        )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"uinfer bench must print exactly one JSON record, got {len(lines)}")
    record = json.loads(lines[0])
    validate_record(record)
    return record, command


def run_pytorch(
    model: Path,
    variant: str,
    threads: int,
    repetitions: int,
    timeout: float = 3600.0,
) -> tuple[dict, list[str]]:
    command = [
        sys.executable,
        "-m",
        "uinfer_validate.bench_torch",
        "--model",
        str(model),
        "--variant",
        variant,
        "--pp",
        str(PP),
        "--tg",
        str(TG),
        "--reps",
        str(repetitions),
        "--threads",
        str(threads),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"bench_torch failed (exit {result.returncode}): {result.stderr.strip()[-2000:]}"
        )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"bench_torch must print exactly one JSON record, got {len(lines)}")
    record = json.loads(lines[0])
    validate_record(record)
    return record, command


def busy_processes(ps_text: str, own_pids: set[int] | None = None) -> list[str]:
    """Find busy runner/agent/build processes in ``ps`` output (one line each)."""
    own_pids = own_pids or set()
    found = []
    for line in ps_text.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) < 3 or not fields[0].isdigit():
            continue
        pid, cpu, command = int(fields[0]), fields[1], fields[2]
        if pid in own_pids:
            continue
        try:
            if float(cpu) < BUSY_CPU_PERCENT:
                continue
        except ValueError:
            continue
        if any(pattern in command for pattern in BUSY_PATTERNS):
            found.append(f"pid={pid} cpu={cpu}% {command}")
    return found


def load_is_busy(load: float | None = None, cpu_count: int | None = None) -> str | None:
    """A line describing an overloaded machine, or ``None`` when the load is fine."""
    if load is None:
        try:
            load = os.getloadavg()[0]
        except OSError:
            return None
    cpus = cpu_count or os.cpu_count() or 1
    if load > cpus:
        return f"load average {load:.1f} > {cpus} CPUs"
    return None


def detect_busy() -> list[str]:
    """Busy runner/build processes plus an overloaded machine, if any."""
    found: list[str] = []
    try:
        result = subprocess.run(
            ["ps", "-axo", "pid,pcpu,command"], capture_output=True, text=True, timeout=30, check=False
        )
        found += busy_processes(result.stdout, {os.getpid(), os.getppid()})
    except (OSError, subprocess.SubprocessError):
        pass
    overloaded = load_is_busy()
    if overloaded:
        found.append(overloaded)
    return found


def machine() -> dict:
    return bench_llamacpp.machine_description()


def print_uinfer_record(record: dict) -> None:
    print(
        f"BENCH uinfer {record['variant']}/{record['backend']} "
        f"t{record['threads']}{mix_label(record)}: "
        f"pp={record['pp_tps']['median']:.1f} tg={record['tg_tps']['median']:.1f} tok/s"
    )


def thread_mix_records(
    engine: Path, model: Path, suite_threads: list[int], repetitions: int
) -> list[dict]:
    cores = machine()
    performance, efficiency = cores.get("p_cores", 0), cores.get("e_cores", 0)
    if performance <= 0 or efficiency <= 0:
        print("BENCH thread mixes skipped: performance and efficiency core counts unknown")
        return []
    quant, backend = THREAD_MIX_VARIANT
    mixes = [(efficiency, "static"), (efficiency, "dynamic")]
    # Performance cores only is an ordinary row, which the suite may already have.
    if performance not in suite_threads:
        mixes.insert(0, (0, None))
    records = []
    for extra, schedule in mixes:
        record, _ = run_uinfer(
            engine, model, quant, backend, performance, repetitions,
            threads_e=extra, schedule=schedule,
        )
        reported = (record["threads"], record.get("threads_e", 0), record.get("schedule"))
        expected = (performance + extra, extra, schedule)
        if extra and reported != expected:
            raise RuntimeError(
                "uinfer bench did not report the thread mix: expected (threads, threads_e, "
                f"schedule) = {expected}, got {reported}"
            )
        records.append(record)
        print_uinfer_record(record)
    return records


def uinfer_records(
    engine: Path,
    model: Path,
    threads: list[int],
    repetitions: int,
    phase: int = 1,
    int4_model: Path | None = None,
    metal: bool = False,
) -> list[dict]:
    records = []
    variants = UINFER_VARIANTS + (PHASE2_VARIANTS if phase == 2 else ())
    if metal:
        variants = METAL_VARIANTS
    if phase == 3:
        variants += (INT4_VARIANT,)
    for quant, backend in variants:
        source = int4_model if (quant, backend) == INT4_VARIANT else model
        for thread_count in threads:
            record, _ = run_uinfer(engine, source, quant, backend, thread_count, repetitions)
            records.append(record)
            print_uinfer_record(record)
    if phase == 2:
        records += thread_mix_records(engine, model, threads, repetitions)
    return records


def llamacpp_records(
    binary: Path, gguf_dir: Path, threads: list[int], repetitions: int, gpu_layers: int = 0
) -> list[dict]:
    records = []
    for variant, filename in LLAMACPP_VARIANTS:
        model_path = gguf_dir / filename
        if not model_path.is_file():
            raise RuntimeError(
                f"missing {model_path}; run scripts/build_llamacpp.sh first"
            )
        for thread_count in threads:
            variant_records, _ = bench_llamacpp.run_llama_bench(
                binary, model_path, thread_count, pp=PP, tg=TG, repetitions=repetitions,
                gpu_layers=gpu_layers,
            )
            for record in variant_records:
                record["variant"] = variant
                validate_record(record)
                records.append(record)
                print(
                    f"BENCH llama.cpp {variant}/{record['backend']} t{thread_count}: "
                    f"pp={record['pp_tps']['median']:.1f} tg={record['tg_tps']['median']:.1f} tok/s"
                )
    return records


def pytorch_records(
    model: Path,
    threads: list[int],
    repetitions: int,
    variants: tuple[str, ...] = PYTORCH_VARIANTS,
) -> list[dict]:
    records = []
    for variant in variants:
        for thread_count in threads:
            record, _ = run_pytorch(model, variant, thread_count, repetitions)
            validate_record(record)
            records.append(record)
            print(
                f"BENCH pytorch {variant} t{thread_count}: "
                f"pp={record['pp_tps']['median']:.1f} tg={record['tg_tps']['median']:.1f} tok/s"
            )
    return records


def find_record(
    records: list[dict], quant: str, backend: str, threads: int, schedule: str | None = None
) -> dict | None:
    """The first matching μInfer record, never one of the speculative suite.

    ``threads`` is the total. Without ``schedule`` only records without
    efficiency-core threads match; with it, only mixed-core records that used it.
    """
    for record in records:
        mix = record.get("schedule") if is_mixed_core(record) else None
        if (
            mix == schedule
            and record["engine"] == "uinfer"
            and not bench_spec.is_spec(record)
            and record["variant"] == quant
            and record["backend"] == backend
            and record["threads"] == threads
        ):
            return record
    return None


def percent_of_llamacpp(records: list[dict]) -> float | None:
    """int8/neon tg128 as a percent of llama.cpp Q8_0 at the gate thread count."""
    int8 = find_record(records, "int8", "neon", GATE_THREADS)
    if int8 is None:
        return None
    for record in records:
        if (
            record["engine"] == "llama.cpp"
            and record["variant"] == "q8_0"
            and record["backend"] == "cpu"
            and record["threads"] == GATE_THREADS
        ):
            baseline = record["tg_tps"]["median"]
            return int8["tg_tps"]["median"] / baseline * 100.0 if baseline else None
    return None


def gate_result(
    name: str,
    value: float | None,
    threshold: float,
    threshold_text: str,
    fmt: str,
    unit: str = "",
) -> tuple[bool, str]:
    """Whether ``value`` reaches ``threshold``, and the line that says so."""
    if value is None:
        return False, f"GATE FAIL {name}=missing (>={threshold_text})"
    passed = value >= threshold
    status = "PASS" if passed else "FAIL"
    return passed, f"GATE {status} {name}={fmt.format(value)}{unit} (>={threshold_text})"


def evaluate_gates(records: list[dict]) -> tuple[bool, list[str]]:
    lines: list[str] = []
    ok = True

    def gate(
        name: str,
        value: float | None,
        threshold: float,
        threshold_text: str,
        fmt: str,
        unit: str = "",
    ) -> None:
        nonlocal ok
        passed, line = gate_result(name, value, threshold, threshold_text, fmt, unit)
        ok = ok and passed
        lines.append(line)

    int8 = find_record(records, "int8", "neon", GATE_THREADS)
    f32 = find_record(records, "f32", "neon", GATE_THREADS)
    gate(
        "int8_tg128_t4",
        int8["tg_tps"]["median"] if int8 else None,
        GATE_INT8_TG128_T4_TOKS,
        "50",
        "{:.1f}",
        " tok/s",
    )
    ratio = (
        int8["tg_tps"]["median"] / f32["tg_tps"]["median"]
        if int8 and f32 and f32["tg_tps"]["median"]
        else None
    )
    gate("int8_over_f32", ratio, GATE_INT8_OVER_F32, "2.0", "{:.2f}")

    percent = percent_of_llamacpp(records)
    if percent is not None:
        lines.append(f"INFO uinfer_int8 vs llama.cpp_q8_0 tg128 t4 = {percent:.1f}%")
    return ok, lines


def load_roofline():
    """``bench/roofline.py``, which owns the bandwidth and byte-count logic."""
    spec = importlib.util.spec_from_file_location("uinfer_roofline", REPO_ROOT / "bench" / "roofline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_baseline(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            validate_record(record)
            records.append(record)
    return records


def pp128_speedup(records: list[dict], baseline: list[dict]) -> float | None:
    """f32/neon pp128 over the baseline's, at the gate thread count."""
    values = []
    # A results file grows by appending, so its last matching record counts.
    for candidates in (records, baseline[::-1]):
        record = find_record(candidates, "f32", "neon", GATE_THREADS)
        if record is None or record["pp"] != PP:
            return None
        values.append(record["pp_tps"]["median"])
    current, before = values
    return current / before if before else None


def roofline_fraction(
    records: list[dict], bandwidth: dict[int, float] | None, model: Path
) -> float | None:
    """int8 decode's weight bytes/s over the read bandwidth, at the gate threads."""
    record = find_record(records, *THREAD_MIX_VARIANT, GATE_THREADS)
    if record is None or record["tg"] != TG or not bandwidth or GATE_THREADS not in bandwidth:
        return None
    roofline = load_roofline()
    config = roofline.read_model_config(model)
    if config is None:
        return None
    size = roofline.weight_bytes_per_token(config, record["variant"])
    return record["tg_tps"]["median"] * size / bandwidth[GATE_THREADS]


def evaluate_phase2_gates(
    records: list[dict],
    baseline: list[dict],
    bandwidth: dict[int, float] | None,
    model: Path,
) -> tuple[bool, list[str]]:
    gates = (
        (
            "int8_vs_llamacpp_q8_0_tg128_t4",
            percent_of_llamacpp(records),
            GATE2_INT8_VS_LLAMACPP_Q8_PCT,
            f"{GATE2_INT8_VS_LLAMACPP_Q8_PCT:g}%",
            "{:.1f}",
            "%",
        ),
        (
            "pp128_f32_speedup",
            pp128_speedup(records, baseline),
            PP128_F32_SPEEDUP_MIN,
            f"{PP128_F32_SPEEDUP_MIN:g}",
            "{:.2f}",
            "",
        ),
        (
            "roofline_fraction_int8_t4",
            roofline_fraction(records, bandwidth, model),
            ROOFLINE_FRACTION_INT8_T4,
            f"{ROOFLINE_FRACTION_INT8_T4:.2f}",
            "{:.2f}",
            "",
        ),
    )
    ok = True
    lines = []
    for name, value, threshold, text, fmt, unit in gates:
        passed, line = gate_result(name, value, threshold, text, fmt, unit)
        # An infinite measurement is a broken one, not a very good one.
        if passed and not math.isfinite(value):
            passed, line = False, line.replace("GATE PASS", "GATE FAIL", 1)
        ok = ok and passed
        lines.append(line)
    return ok, lines


def evaluate_phase3_gates(records: list[dict]) -> tuple[bool, list[str]]:
    speeds = []
    for quant, backend in (INT4_VARIANT, ("int8", "neon")):
        record = find_record(records, quant, backend, GATE_THREADS)
        if record is None or record["tg"] != TG:
            return False, ["GATE FAIL int4_tg_over_int8_tg=missing (>1.0)"]
        speeds.append(record["tg_tps"]["median"])
    int4, int8 = speeds
    valid = all(math.isfinite(speed) and speed > 0 for speed in speeds)
    ok = valid and int4 > int8
    ratio = int4 / int8 if valid else math.nan
    return ok, [f"GATE {'PASS' if ok else 'FAIL'} int4_tg_over_int8_tg={ratio:.3f} (>1.0)"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=sorted(SUITES), default="quick")
    parser.add_argument("--model", type=Path, required=True, help="model directory")
    parser.add_argument("--engine", type=Path, default=REPO_ROOT / "build" / "release" / "bin" / "uinfer")
    parser.add_argument("--llama-bench", type=Path, default=None, help="llama-bench binary (for the llama.cpp engine)")
    parser.add_argument("--gguf-dir", type=Path, default=DEFAULT_GGUF_DIR)
    parser.add_argument(
        "--engines",
        default=None,
        help="comma-separated uinfer,llama.cpp,pytorch (default: full and metal=all, quick=uinfer)",
    )
    parser.add_argument("--check-gates", action="store_true", help="evaluate the gates and exit 1 on failure")
    parser.add_argument("--phase", type=int, choices=(1, 2, 3), default=1, help="rows to run and gates to check (default: %(default)s)")
    parser.add_argument("--draft", type=Path, default=None, help="draft model for --suite spec (default: %s next to --model)" % bench_spec.DRAFT_NAME)
    parser.add_argument("--spec-k", type=bench_spec.parse_ks, default=None, help="draft tokens per step to measure in --suite spec (default: 2,3,4,5,6,7,8)")
    parser.add_argument("--spec-quant", choices=bench_spec.QUANTS, default=None, help="weight format of both models in --suite spec (default: %s)" % bench_spec.QUANTS[0])
    parser.add_argument("--pp128-baseline", type=Path, default=None, help="Phase 1 results JSONL for the pp128 speedup gate")
    parser.add_argument("--int4-model", type=Path, default=None, help="GPTQ .uinfer file for --phase 3 (default: model-int4.uinfer in --model)")
    parser.add_argument("--bandwidth", type=Path, default=None, help="bandwidth microbenchmark JSON for the roofline gate")
    parser.add_argument("--allow-noisy", action="store_true", help="run even when other processes are busy")
    parser.add_argument("--repetitions", type=int, default=None, help="measured repetitions per point (default: suite)")
    parser.add_argument("--gap-seconds", type=float, default=None, help="idle gap between engines (default: suite)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--timeout", type=float, default=3600.0, help="per-invocation timeout in seconds")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    suite = SUITES[args.suite]
    gap = suite["gap_seconds"] if args.gap_seconds is None else args.gap_seconds
    repetitions = suite["repetitions"] if args.repetitions is None else args.repetitions
    if repetitions < 1:
        print("uinfer-bench: --repetitions must be at least 1", file=sys.stderr)
        return 2
    engines = (
        [engine.strip() for engine in args.engines.split(",") if engine.strip()]
        if args.engines
        else (["uinfer", "llama.cpp", "pytorch"] if args.suite in ("full", "metal") else ["uinfer"])
    )
    unknown = [engine for engine in engines if engine not in ("uinfer", "llama.cpp", "pytorch")]
    if unknown:
        print(f"uinfer-bench: unknown engine(s) {unknown}", file=sys.stderr)
        return 2
    metal, spec = args.suite == "metal", args.suite == "spec"
    if spec and (engines != ["uinfer"] or args.phase != 1):
        print("uinfer-bench: --suite spec has only the uinfer engine and no phases", file=sys.stderr)
        return 2
    if not spec and any(option is not None for option in (args.draft, args.spec_k, args.spec_quant)):
        print("uinfer-bench: --draft, --spec-k and --spec-quant need --suite spec", file=sys.stderr)
        return 2
    if metal and (args.check_gates or args.phase != 1):
        print("uinfer-bench: --suite metal has no gates and no phases", file=sys.stderr)
        return 2
    if args.check_gates and "uinfer" not in engines:
        print("uinfer-bench: --check-gates needs uinfer records; add uinfer to --engines", file=sys.stderr)
        return 2
    if not args.model.is_dir():
        print(f"uinfer-bench: model directory not found: {args.model}", file=sys.stderr)
        return 2

    int4_model = args.int4_model or args.model / INT4_MODEL_NAME
    if args.phase == 3 and "uinfer" in engines and not int4_model.is_file():
        print(f"uinfer-bench: no int4 model at {int4_model}; run uinfer-gptq first", file=sys.stderr)
        return 2

    draft = args.draft or args.model.parent / bench_spec.DRAFT_NAME
    if spec and not draft.is_dir():
        print(f"uinfer-bench: draft model directory not found: {draft}", file=sys.stderr)
        return 2

    # Read before the run: a bad path should not cost a benchmark.
    baseline: list[dict] = []
    bandwidth = None
    try:
        if args.pp128_baseline is not None:
            baseline = read_baseline(args.pp128_baseline)
        if args.bandwidth is not None:
            bandwidth = load_roofline().read_bandwidth(args.bandwidth)
    except (OSError, ValueError) as error:
        print(f"uinfer-bench: cannot read a phase 2 input: {error}", file=sys.stderr)
        return 2

    busy = detect_busy()
    if busy and not args.allow_noisy:
        print("uinfer-bench: refusing to run on a busy machine; found:")
        for line in busy:
            print(f"  {line}")
        print("rerun on an idle machine, or pass --allow-noisy for a smoke run")
        return 2

    records: list[dict] = []
    try:
        for index, engine in enumerate(engines):
            if index > 0 and gap > 0:
                time.sleep(gap)
            if spec:
                records += bench_spec.run(
                    args.engine, args.model, draft, repetitions,
                    args.spec_k or bench_spec.SPEC_KS, args.spec_quant or bench_spec.QUANTS[0],
                )
                for record in records:
                    validate_record(record)
            elif engine == "uinfer":
                records += uinfer_records(
                    args.engine, args.model, suite["threads"], repetitions, args.phase,
                    int4_model, metal,
                )
            elif engine == "llama.cpp":
                if args.llama_bench is None:
                    print("uinfer-bench: --llama-bench PATH is required for the llama.cpp engine", file=sys.stderr)
                    return 2
                records += llamacpp_records(
                    args.llama_bench, args.gguf_dir, suite["threads"], repetitions,
                    gpu_layers=METAL_GPU_LAYERS if metal else 0,
                )
            elif engine == "pytorch":
                variants = ("mps-bf16",) if metal else PYTORCH_VARIANTS
                records += pytorch_records(args.model, suite["threads"], repetitions, variants)
    except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError) as error:
        print(f"uinfer-bench: engine run failed: {error}", file=sys.stderr)
        return 2

    args.results_dir.mkdir(parents=True, exist_ok=True)
    destination = results_path(args.results_dir)
    with destination.open("a", encoding="utf-8") as sink:
        for record in records:
            sink.write(json.dumps(record) + "\n")
    print(f"RESULTS {destination} ({len(records)} records)")

    if args.check_gates:
        ok, lines = bench_spec.evaluate_gate(records) if spec else evaluate_gates(records)
        if args.phase == 2:
            phase2_ok, phase2_lines = evaluate_phase2_gates(records, baseline, bandwidth, args.model)
            ok = ok and phase2_ok
            lines += phase2_lines
        elif args.phase == 3:
            phase3_ok, phase3_lines = evaluate_phase3_gates(records)
            ok = ok and phase3_ok
            lines += phase3_lines
        print("\n".join(lines))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
