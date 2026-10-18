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
  from the freshly rendered one (or the file/markers are missing). This is what
  the ``lint`` job runs in Epic 3.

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

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_LATEST = DEFAULT_RESULTS_DIR / "latest.md"
DEFAULT_PNG = REPO_ROOT / "docs" / "img" / "bench.png"
DEFAULT_README = REPO_ROOT / "README.md"

README_START = "<!-- bench:start -->"
README_END = "<!-- bench:end -->"
GATE_THREADS = 4

TABLE_HEADER = (
    "| Engine | Variant | Backend | Threads | pp128 tok/s (median) | "
    "tg128 tok/s (median) | tg min | tg max |"
)
TABLE_RULE = "|---|---|---|---|---|---|---|---|"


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
    machine = records[0].get("machine", {})
    cores = f"{machine.get('p_cores', 0)} P + {machine.get('e_cores', 0)} E cores"
    return (
        f"{machine.get('cpu', 'unknown CPU')}, {cores}, "
        f"{machine.get('os', 'unknown OS')}, {machine.get('compiler', 'unknown compiler')}"
    )


def render_table(records: list[dict]) -> str:
    lines = [TABLE_HEADER, TABLE_RULE]
    for record in records:
        lines.append(
            f"| {record['engine']} | {record['variant']} | {record['backend']} | "
            f"{record['threads']} | {record['pp_tps']['median']:.1f} | "
            f"{record['tg_tps']['median']:.1f} | {record['tg_tps']['min']:.1f} | "
            f"{record['tg_tps']['max']:.1f} |"
        )
    return "\n".join(lines)


def render_markdown(records: list[dict], source: Path) -> str:
    return (
        "# Benchmark results\n"
        "\n"
        f"Source: `bench/results/{source.name}`\n"
        "\n"
        f"Machine: {machine_line(records)}\n"
        "\n"
        f"{render_table(records)}\n"
        "\n"
        "Decode timing excludes the first generated token; each point is the median of its\n"
        "repetitions with min/max. μInfer and llama.cpp use the same thread count; llama.cpp\n"
        "is the pinned CPU-only build from `bench/llamacpp.lock`. Numbers are produced by\n"
        "`uinfer-bench` and rendered by `uinfer-report`; nothing is hand-typed.\n"
    )


def render_readme_block(records: list[dict], source: Path) -> str:
    return (
        f"{README_START}\n"
        f"{render_table(records)}\n"
        "\n"
        f"Produced by `uinfer-report --readme` from `bench/results/{source.name}`; "
        "decode timing excludes the first generated token.\n"
        f"{README_END}\n"
    )


def render_png(records: list[dict], path: Path) -> None:
    threads = GATE_THREADS if any(record["threads"] == GATE_THREADS for record in records) else records[0]["threads"]
    selected = [record for record in records if record["threads"] == threads]
    labels = [f"{record['engine']}\n{record['variant']}" for record in selected]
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


def readme_block(readme_path: Path) -> str | None:
    if not readme_path.is_file():
        return None
    text = readme_path.read_text(encoding="utf-8")
    start = text.find(README_START)
    end = text.find(README_END)
    if start == -1 or end == -1 or end < start:
        return None
    return text[start : end + len(README_END)]


def rewrite_readme(readme_path: Path, block: str) -> None:
    text = readme_path.read_text(encoding="utf-8")
    start = text.find(README_START)
    end = text.find(README_END)
    if start == -1 or end == -1 or end < start:
        raise SystemExit(
            f"uinfer-report: {readme_path} has no {README_START} … {README_END} block"
        )
    updated = text[:start] + block.rstrip("\n") + text[end + len(README_END):]
    readme_path.write_text(updated, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=None, help="JSONL file (default: newest under bench/results/)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--latest", type=Path, default=DEFAULT_LATEST)
    parser.add_argument("--png", type=Path, default=DEFAULT_PNG)
    parser.add_argument("--readme", action="store_true", help="rewrite the README block in place")
    parser.add_argument("--check", action="store_true", help="exit 1 when the README block is stale; write nothing")
    parser.add_argument("--readme-path", type=Path, default=DEFAULT_README)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.results or newest_results(args.results_dir)
    if source is None or not source.is_file():
        print("uinfer-report: no benchmark results found", file=sys.stderr)
        return 2
    records = load_records(source)
    block = render_readme_block(records, source)

    if args.check:
        current = readme_block(args.readme_path)
        if current is None:
            print(f"uinfer-report: {args.readme_path} has no README bench block", file=sys.stderr)
            return 1
        if current.rstrip("\n") != block.rstrip("\n"):
            print(f"uinfer-report: README bench block is stale ({source.name})", file=sys.stderr)
            return 1
        print("uinfer-report: README bench block is up to date")
        return 0

    args.latest.parent.mkdir(parents=True, exist_ok=True)
    args.latest.write_text(render_markdown(records, source), encoding="utf-8")
    render_png(records, args.png)
    print(f"uinfer-report: wrote {args.latest} and {args.png}")
    if args.readme:
        rewrite_readme(args.readme_path, block)
        print(f"uinfer-report: updated the bench block in {args.readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
