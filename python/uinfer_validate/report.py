"""Render the benchmark report: ``latest.md``, ``docs/img/bench.png``, README block.

Reads the newest JSONL under ``bench/results/`` (or ``--results FILE``) and
renders:

- ``bench/results/latest.md``: the machine description and one table row per
  record (median with min/max), for the report and the README.
- ``docs/img/bench.png``: a two-panel bar chart (pp128 and tg128 medians) at
  the gate thread count (4) when present, otherwise at the only thread count.
- with ``--readme``: the block between ``<!-- bench:start -->`` and
  ``<!-- bench:end -->`` in ``README.md`` is replaced in place and nothing else
  in the file is touched. The markers must already exist; the renderer never
  invents README structure.
- with ``--check``: no files are written; exit 1 when the README block differs
  from the freshly rendered one, when only part of the block's markers are there,
  or when the file is missing. A README without a block passes: it shows no
  numbers that could be out of date.

When the records hold both engines, ``latest.md`` and the README block also state
the int8 decode speed as a percent of llama.cpp Q8_0, computed by the same
function as the ``INFO`` line of ``uinfer-bench``.

Records of ``uinfer-bench --suite spec`` also get a table of their own: they are
of another model and only mean something next to its speed without a draft.
Records of the serving load generator (engine ``uinfer-serve``) are measured
through HTTP by several clients at once and are kept apart as well. Neither kind
is in the main table or the chart. Without other records no chart is
written.

Numbers are only ever read from the JSONL records; nothing is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from uinfer_validate import bench_spec  # noqa: E402
from uinfer_validate.bench_runner import (  # noqa: E402
    GATE_THREADS,
    mix_label,
    percent_of_llamacpp,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_LATEST = DEFAULT_RESULTS_DIR / "latest.md"
DEFAULT_PNG = REPO_ROOT / "docs" / "img" / "bench.png"
DEFAULT_README = REPO_ROOT / "README.md"

README_START = "<!-- bench:start -->"
README_END = "<!-- bench:end -->"

TABLE_HEADER = (
    "| Engine | Variant | Backend | Threads | pp128 tok/s (median) | "
    "tg128 tok/s (median) | tg min | tg max |"
)
TABLE_RULE = "|---|---|---|---|---|---|---|---|"

SERVE_ENGINE = "uinfer-serve"
SERVE_HEADER = (
    "| Concurrent requests | Total tok/s | First token p50 ms | First token p95 ms | "
    "Between tokens p50 ms | Between tokens p95 ms |"
)
SERVE_RULE = "|---|---|---|---|---|---|"

SPEC_HEADER = "| Weights | Draft tokens per step (k) | Accepted | tg128 tok/s (median) | Speedup |"
SPEC_RULE = "|---|---|---|---|---|"


def newest_results(directory: Path) -> Path | None:
    candidates = sorted(directory.glob("*.jsonl"))
    return candidates[-1] if candidates else None


def load_records(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    if not records:
        raise SystemExit(f"uinfer-report: {path} holds no records")
    return records


def machine_line(records: list[dict]) -> str:
    # A load generator that talks to another host records no machine.
    machine = next((record["machine"] for record in records if record.get("machine")), {})
    cores = f"{machine.get('p_cores', 0)} P + {machine.get('e_cores', 0)} E cores"
    return (
        f"{machine.get('cpu', 'unknown CPU')}, {cores}, "
        f"{machine.get('os', 'unknown OS')}, {machine.get('compiler', 'unknown compiler')}"
    )


def render_table(records: list[dict]) -> str:
    lines = [TABLE_HEADER, TABLE_RULE]
    for record in records:
        lines.append(
            f"| {record['engine']} | {record['variant']}{mix_label(record)} | {record['backend']} | "
            f"{record['threads']} | {record['pp_tps']['median']:.1f} | "
            f"{record['tg_tps']['median']:.1f} | {record['tg_tps']['min']:.1f} | "
            f"{record['tg_tps']['max']:.1f} |"
        )
    return "\n".join(lines)


def split_records(records: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """The ordinary records, the speculative ones and the serving ones."""
    serving = [record for record in records if record["engine"] == SERVE_ENGINE]
    spec = [record for record in records if bench_spec.is_spec(record)]
    ordinary = [record for record in records if record not in serving and record not in spec]
    return ordinary, spec, serving


def render_spec_table(records: list[dict]) -> str:
    lines = [SPEC_HEADER, SPEC_RULE]
    for record in records:
        k = record["spec_k"]
        accepted = f"{record['acceptance_rate'] * 100:.1f}%" if k else "n/a"
        lines.append(
            f"| {record['variant']} | {k or '0 (target alone)'} | {accepted} | {record['tg_tps']['median']:.1f} | "
            f"{bench_spec.speedup(record, records):.2f} |"
        )
    return "\n".join(lines)


def render_serving_table(records: list[dict]) -> str:
    def cell(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1f}"

    lines = [SERVE_HEADER, SERVE_RULE]
    for record in records:
        first, between = record.get("ttft_ms") or {}, record.get("itl_ms") or {}
        values = [
            record.get("throughput_tps"),
            first.get("p50"),
            first.get("p95"),
            between.get("p50"),
            between.get("p95"),
        ]
        lines.append(f"| {record['concurrency']} | {' | '.join(map(cell, values))} |")
    return "\n".join(lines)


def llamacpp_line(records: list[dict]) -> str | None:
    """One sentence comparing int8 with llama.cpp, or None without both records."""
    percent = percent_of_llamacpp(records)
    if percent is None:
        return None
    return (
        f"μInfer int8 decodes at **{percent:.1f}%** of llama.cpp Q8_0 "
        f"(tg128, {GATE_THREADS} threads)."
    )


def render_results(records: list[dict]) -> str:
    """The tables that have rows, with the llama.cpp comparison when there is one."""
    ordinary, spec, serving = split_records(records)
    parts = [
        render_table(ordinary) if ordinary else None,
        llamacpp_line(ordinary),
        render_spec_table(spec) if spec else None,
        render_serving_table(serving) if serving else None,
    ]
    return "\n\n".join(part for part in parts if part)


def render_markdown(records: list[dict], source: Path) -> str:
    return (
        "# Benchmark results\n"
        "\n"
        f"Source: `bench/results/{source.name}`\n"
        "\n"
        f"Machine: {machine_line(records)}\n"
        "\n"
        f"{render_results(records)}\n"
        "\n"
        "Decode timing excludes the first generated token; each point is the median of its\n"
        "repetitions with min/max. μInfer and llama.cpp use the same thread count; llama.cpp\n"
        "is the pinned CPU-only build from `bench/llamacpp.lock`. Numbers are produced by\n"
        "`uinfer-bench` and rendered by `uinfer-report`; nothing is hand-typed.\n"
    )


def render_readme_block(records: list[dict], source: Path) -> str:
    return (
        f"{README_START}\n"
        f"{render_results(records)}\n"
        "\n"
        f"Produced by `uinfer-report --readme` from `bench/results/{source.name}`; "
        "decode timing excludes the first generated token.\n"
        f"{README_END}\n"
    )


def render_png(records: list[dict], path: Path) -> None:
    threads = GATE_THREADS if any(record["threads"] == GATE_THREADS for record in records) else records[0]["threads"]
    selected = [record for record in records if record["threads"] == threads]
    labels = [f"{record['engine']}\n{record['variant']}{mix_label(record)}" for record in selected]
    positions = list(range(len(selected)))

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, key, title in (
        (axes[0], "pp_tps", f"pp128 tok/s (threads={threads}, median)"),
        (axes[1], "tg_tps", f"tg128 tok/s (threads={threads}, median)"),
    ):
        values = [record[key]["median"] for record in selected]
        axis.bar(positions, values, color="#4C78A8")
        axis.set_title(title)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=8)
        axis.grid(axis="y", alpha=0.3)
        for position, value in zip(positions, values):
            axis.text(position, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def find_block(text: str) -> tuple[int, int] | None:
    """Start and end offsets of the bench block, or None when there is no marker.

    Raises ValueError for anything but exactly one start marker followed by
    exactly one end marker, so a damaged block is never taken for a missing one.
    """
    starts, ends = text.count(README_START), text.count(README_END)
    if starts == 0 and ends == 0:
        return None
    start, end = text.find(README_START), text.find(README_END)
    if starts != 1 or ends != 1 or end < start:
        raise ValueError(f"expected exactly one {README_START} … {README_END} block")
    return start, end + len(README_END)


def rewrite_readme(readme_path: Path, block: str) -> None:
    text = readme_path.read_text(encoding="utf-8")
    try:
        span = find_block(text)
    except ValueError as error:
        raise SystemExit(f"uinfer-report: {readme_path}: {error}") from error
    if span is None:
        raise SystemExit(
            f"uinfer-report: {readme_path} has no {README_START} … {README_END} block"
        )
    updated = text[: span[0]] + block.rstrip("\n") + text[span[1] :]
    readme_path.write_text(updated, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=None, help="JSONL file (default: newest under bench/results/)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--latest", type=Path, default=DEFAULT_LATEST)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--readme", action="store_true", help="rewrite the README block in place")
    parser.add_argument("--check", action="store_true", help="exit 1 when the README block is stale or damaged; write nothing")
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    current = None
    if args.check:
        if not args.readme_path.is_file():
            print(f"uinfer-report: {args.readme_path} not found", file=sys.stderr)
            return 1
        text = args.readme_path.read_text(encoding="utf-8")
        try:
            span = find_block(text)
        except ValueError as error:
            print(f"uinfer-report: {args.readme_path}: {error}", file=sys.stderr)
            return 1
        if span is None:
            print("uinfer-report: the README has no bench block, nothing to check")
            return 0
        current = text[span[0] : span[1]]

    source = args.results or newest_results(args.results_dir)
    if source is None or not source.is_file():
        print("uinfer-report: no benchmark results found", file=sys.stderr)
        return 2
    records = load_records(source)
    block = render_readme_block(records, source)

    if current is not None:
        if current.rstrip("\n") != block.rstrip("\n"):
            print(f"uinfer-report: README bench block is stale ({source.name})", file=sys.stderr)
            return 1
        print("uinfer-report: README bench block is up to date")
        return 0

    args.latest.parent.mkdir(parents=True, exist_ok=True)
    args.latest.write_text(render_markdown(records, source), encoding="utf-8")
    written = str(args.latest)
    ordinary, _, _ = split_records(records)
    if ordinary:
        render_png(ordinary, args.png)
        written += f" and {args.png}"
    print(f"uinfer-report: wrote {written}")
    if args.readme:
        rewrite_readme(args.readme_path, block)
        print(f"uinfer-report: updated the bench block in {args.readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
