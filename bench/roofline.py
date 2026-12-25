"""Roofline report: how much of the measured read bandwidth each decode uses.

Usage::

    ./build/release/bin/uinfer_micro_bench --benchmark_filter=bandwidth \\
        --benchmark_out=bandwidth.json --benchmark_out_format=json
    uv run --project python bench/roofline.py --bandwidth bandwidth.json --model DIR

Decoding one token reads every weight matrix once, so a configuration reads
``tg_tps * weight bytes per token`` bytes per second. That rate divided by the
read bandwidth measured at the same total thread count is its fraction of the
roofline. ``uinfer-bench --phase 2`` gates the int8 fraction with the same
functions.

Weight bytes per token, over the matrices (rows x cols), with ``H`` the hidden
size, ``I`` the intermediate size and ``K = n_kv_heads * H / n_heads``:

- per layer: q and o ``H x H``, k and v ``K x H``, gate and up ``I x H``,
  down ``H x I``;
- once: the LM head, ``vocab x H`` (the embedding matrix when tied).

Each matrix costs ``rows * cols`` weights of 4 bytes (f32), 2 (bf16) or 1
(int8), plus its 4-byte f32 scales: one per row (int8, int8-dot) or one per
group of G columns in each row (int8-gG). Biases, norm weights and the single
embedding row looked up per token are far below the measurement noise and are
left out.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from uinfer_validate.bench_runner import DEFAULT_RESULTS_DIR, GATE_THREADS, mix_label  # noqa: E402
from uinfer_validate.bench_spec import is_spec  # noqa: E402
from uinfer_validate.thresholds import ROOFLINE_FRACTION_INT8_T4  # noqa: E402

DEFAULT_PNG = REPO_ROOT / "docs" / "img" / "roofline.png"

# (bytes per weight, columns per scale; 0 = one scale per row, None = no scales)
FORMATS = {
    "f32": (4, None),
    "bf16": (2, None),
    "int8": (1, 0),
    "int8-dot": (1, 0),
    "int8-g32": (1, 32),
    "int8-g64": (1, 64),
    "int8-g128": (1, 128),
}
SCALE_BYTES = 4


def threads_in_name(name: str) -> int | None:
    """The thread count in a benchmark name: a ``/t4`` or ``/threads:4`` part."""
    match = re.search(r"(?:^|/)(?:t|threads:)(\d+)(?=/|$)", name)
    return int(match.group(1)) if match else None


def read_rate(entry: dict):
    """Bytes/s of a benchmark row: its fastest pass if it says so, else its average.

    Other programs only ever slow a pass down, and a roof that is too low makes
    the decode fraction look better than it is.
    """
    if "best_GB/s" not in entry:
        return entry.get("bytes_per_second")
    best = entry["best_GB/s"]
    return best * 1e9 if isinstance(best, (int, float)) else None


def read_bandwidth(path: Path) -> dict[int, float]:
    """Read bandwidth in bytes/s per thread count, from Google Benchmark JSON.

    Each benchmark with ``bandwidth`` in its name counts with its median; the
    highest one at a thread count is that count's roof. A count with any
    missing, non-finite or non-positive rate reads as NaN, so that it fails.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("benchmarks"), list):
        raise ValueError(f"{path} is not Google Benchmark JSON")

    iterations: dict[str, list] = {}
    medians: dict[str, list] = {}
    for entry in data["benchmarks"]:
        name = str(entry.get("run_name") or entry.get("name", ""))
        if "bandwidth" not in name.lower() or entry.get("error_occurred"):
            continue
        if entry.get("run_type") != "aggregate":
            iterations.setdefault(name, []).append(read_rate(entry))
        elif entry.get("aggregate_name") == "median":
            medians[name] = [read_rate(entry)]

    roofs: dict[int, list[float]] = {}
    for name, values in {**iterations, **medians}.items():
        threads = threads_in_name(name)
        if threads is None:
            continue
        usable = all(
            isinstance(value, (int, float)) and math.isfinite(value) and value > 0
            for value in values
        )
        roofs.setdefault(threads, []).append(statistics.median(values) if usable else math.nan)
    if not roofs:
        raise ValueError(f"{path} holds no bandwidth benchmark with a thread count")
    return {
        threads: math.nan if any(map(math.isnan, rates)) else float(max(rates))
        for threads, rates in roofs.items()
    }


def read_model_config(model: Path) -> dict | None:
    """The sizes from ``config.json`` that fix the weight shapes, or None."""
    keys = (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    )
    try:
        data = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
        return {key: int(data[key]) for key in keys}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def weight_bytes_per_token(config: dict, quant: str) -> int | None:
    """Bytes of weights and scales read to decode one token (module docstring)."""
    if quant not in FORMATS:
        return None
    weight_bytes, group = FORMATS[quant]
    hidden, inner = config["hidden_size"], config["intermediate_size"]
    kv = config["num_key_value_heads"] * (hidden // config["num_attention_heads"])

    def matrix(rows: int, cols: int) -> int:
        scales = 0 if group is None else rows * (cols // group if group else 1)
        return rows * cols * weight_bytes + scales * SCALE_BYTES

    layer = (
        2 * matrix(hidden, hidden)
        + 2 * matrix(kv, hidden)
        + 2 * matrix(inner, hidden)
        + matrix(hidden, inner)
    )
    return config["num_hidden_layers"] * layer + matrix(config["vocab_size"], hidden)


def decode_points(
    records: list[dict], bandwidth: dict[int, float], config: dict
) -> tuple[list[dict], list[str]]:
    """One point per μInfer configuration (the last record wins), and the skips."""
    points: dict[str, dict] = {}
    skipped: list[str] = []
    for record in records:
        if record["engine"] != "uinfer" or is_spec(record):
            continue
        # "threads" is the total, performance and efficiency cores together.
        threads = record["threads"]
        label = f"{record['variant']} {record['backend']} t{threads}{mix_label(record)}"
        size = weight_bytes_per_token(config, record["variant"])
        if record["backend"] == "metal":
            skipped.append(f"{label}: the bandwidth is the CPU's")
        elif size is None:
            skipped.append(f"{label}: no byte count for this format")
        elif threads not in bandwidth:
            skipped.append(f"{label}: no bandwidth for {threads} threads")
        else:
            rate = record["tg_tps"]["median"] * size
            points[label] = {
                "label": label,
                "bytes_per_second": rate,
                "bandwidth": bandwidth[threads],
                "fraction": rate / bandwidth[threads],
            }
    return list(points.values()), skipped


def draw(points: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fractions = [p["fraction"] if math.isfinite(p["fraction"]) else 0.0 for p in points]
    figure, axis = plt.subplots(figsize=(9, 1.8 + 0.4 * len(points)))
    positions = list(range(len(points)))
    axis.barh(positions, fractions, height=0.6, color="#4C78A8")
    axis.set_yticks(positions)
    axis.set_yticklabels([point["label"] for point in points], fontsize=8)
    axis.invert_yaxis()
    for position, value, point in zip(positions, fractions, points):
        axis.text(value, position, f" {point['fraction']:.2f}", va="center", fontsize=8)
    axis.axvline(ROOFLINE_FRACTION_INT8_T4, color="#555555", linestyle="--", linewidth=1)
    axis.set_xlim(0, 1.1 * max(1.0, *fractions))
    axis.set_xlabel(
        "weight bytes/s ÷ measured read bandwidth at the same thread count\n"
        f"dashed: minimum for int8 at {GATE_THREADS} threads"
    )
    axis.set_title("Decode (tg128) as a fraction of memory bandwidth", fontsize=10)
    axis.grid(axis="x", alpha=0.3)
    axis.set_axisbelow(True)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bandwidth", type=Path, required=True, help="Google Benchmark JSON of the bandwidth run")
    parser.add_argument("--model", type=Path, required=True, help="model directory (for config.json)")
    parser.add_argument("--results", type=Path, default=None, help="JSONL file (default: newest under bench/results/)")
    parser.add_argument("--out", type=Path, default=DEFAULT_PNG, help="chart to write (default: docs/img/roofline.png)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from uinfer_validate.report import load_records, newest_results

    args = parse_args(argv)
    source = args.results or newest_results(DEFAULT_RESULTS_DIR)
    try:
        if source is None:
            raise ValueError("no benchmark results found")
        records = load_records(source)
        bandwidth = read_bandwidth(args.bandwidth)
        config = read_model_config(args.model)
        if config is None:
            raise ValueError(f"no usable config.json in {args.model}")
        points, skipped = decode_points(records, bandwidth, config)
        if not points:
            raise ValueError(f"nothing to plot: {'; '.join(skipped) or 'no uinfer records'}")
    except (OSError, ValueError) as error:
        print(f"roofline: {error}", file=sys.stderr)
        return 2

    for point in points:
        print(
            f"ROOFLINE {point['label']}: {point['bytes_per_second'] / 1e9:.1f} of "
            f"{point['bandwidth'] / 1e9:.1f} GB/s, fraction={point['fraction']:.2f}"
        )
    for reason in skipped:
        print(f"roofline: skipped {reason}", file=sys.stderr)
    draw(points, args.out)
    print(f"roofline: wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
