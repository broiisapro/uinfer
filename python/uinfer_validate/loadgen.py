"""Load generator ``uinfer-loadgen`` for an OpenAI-compatible chat server.

For each concurrency level it sends the same list of streamed
``POST /v1/chat/completions`` requests (temperature 0), with at most that many
in flight, and records one benchmark record per level.

What is measured, all with a monotonic clock on the client:

- A token is one server-sent event whose ``choices[0].delta.content`` is a
  non-empty string. A role-only or empty delta is not a token.
- Time to first token (TTFT) runs from just before a request's first attempt
  (connecting included, and any 503 retries with their waits) to the arrival of
  the read that completes its first token event.
- Inter-token latency (ITL) is the gap between the arrivals of consecutive token
  events of one request, pooled over all requests of a level. Events delivered
  by one read have a gap of zero.
- Throughput is the output tokens of the successful requests divided by the
  wall time of the whole level, from before the first request is submitted to
  after the last one ends. A request's token count is
  ``usage.completion_tokens`` when the stream reports it (it is asked to, with
  ``stream_options.include_usage``), else its number of token events.
- p50 and p95 interpolate linearly between the closest ranks.

A request fails on an HTTP error, a network error or timeout, a malformed or
error event, a stream that ends without ``data: [DONE]``, or 503 responses that
outlast the retry bound. ``refused`` counts every 503 response received.

Records follow the ``uinfer-bench`` JSONL format with ``engine`` set to
``uinfer-serve`` and ``variant`` to ``serve-c<concurrency>``. ``tg`` is the
requested ``max_tokens`` cap and ``tg_tps`` holds the level's aggregate
throughput (one sample, so median, min and max are equal). ``backend``,
``threads``, ``pp``, ``pp_tps`` and ``engine_version`` are null because a client
cannot observe them. ``machine`` describes the client, and is null unless the
server address is a loopback one.

``--check-gates`` needs concurrency 1 and 8. It checks that every request
produced the same text at every level, and that throughput at 8 is at least
``BATCH8_OVER_BATCH1_MIN`` times that at 1.

Exit status: 0 on success, 1 when a request or a gate fails, 2 on bad usage.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import numpy

from uinfer_validate import bench_runner
from uinfer_validate.thresholds import BATCH8_OVER_BATCH1_MIN

ENGINE = "uinfer-serve"
FIRST_RETRY_DELAY_S = 0.05
MAX_RETRY_DELAY_S = 1.0
LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")

DEFAULT_PROMPTS = (
    "Say hello in one short sentence.",
    "What is the capital of Japan?",
    "Name three primary colors.",
    "Explain what a hash table is.",
    "Write a haiku about rain.",
    "What is 17 multiplied by 6?",
    "Give me a synonym for happy.",
    "Why is the sky blue?",
    "Translate 'good morning' into French.",
    "List two uses for a paperclip.",
    "Write a Python function that reverses a string.",
    "What does HTTP stand for?",
    "Suggest a name for a black cat.",
    "Summarize the water cycle.",
    "What comes after Tuesday?",
    "Describe the taste of a lemon.",
)


class StreamError(Exception):
    """A response stream that cannot be taken as a complete answer."""


def percentile(values: list[float], q: float) -> float | None:
    """The ``q``-th percentile with linear interpolation, or None without values."""
    return float(numpy.percentile(values, q)) if values else None


class SSEParser:
    """Incremental server-sent events parser for lines ending in LF or CRLF."""

    def __init__(self) -> None:
        self._pending = b""
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[str]:
        """Return the data of every event completed by ``chunk``."""
        *lines, self._pending = (self._pending + chunk).split(b"\n")
        events = []
        for raw in lines:
            line = raw.removesuffix(b"\r").decode("utf-8")
            if not line:
                if self._data:
                    events.append("\n".join(self._data))
                    self._data = []
                continue
            field, _, value = line.partition(":")
            if field == "data":
                self._data.append(value.removeprefix(" "))
        return events


@dataclass
class Stream:
    text: str
    token_times: list[float]
    usage_tokens: int | None


def consume_stream(chunks: Iterable[bytes], clock: Callable[[], float]) -> Stream:
    """Read a chat completion stream up to ``[DONE]``, timing each token event."""
    parser = SSEParser()
    pieces: list[str] = []
    times: list[float] = []
    usage_tokens = None
    for chunk in chunks:
        arrival = clock()
        for data in parser.feed(chunk):
            if data == "[DONE]":
                return Stream("".join(pieces), times, usage_tokens)
            try:
                payload = json.loads(data)
                if "error" in payload:
                    raise StreamError(f"server sent an error event: {data[:200]}")
                usage = payload.get("usage") or {}
                usage_tokens = usage.get("completion_tokens", usage_tokens)
                choices = payload.get("choices")
                content = choices[0].get("delta", {}).get("content") if choices else None
                if content:
                    pieces.append(content)
                    times.append(arrival)
            except (ValueError, TypeError, AttributeError, KeyError, IndexError) as error:
                raise StreamError(f"malformed event: {data[:200]}") from error
    raise StreamError("stream ended without data: [DONE]")


@dataclass
class Result:
    text: str = ""
    tokens: int = 0
    ttft_s: float | None = None
    gaps_s: tuple[float, ...] = ()
    from_usage: bool = False
    refused: int = 0
    error: str | None = None


@dataclass
class Client:
    base_url: str
    model_id: str = ""
    max_tokens: int = 64
    timeout: float = 120.0
    busy_wait: float = 10.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep

    def _connect(self) -> tuple[http.client.HTTPConnection, str]:
        url = urlsplit(self.base_url)
        kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        return kind(url.hostname, url.port, timeout=self.timeout), url.path.rstrip("/")

    def first_model(self) -> str:
        connection, prefix = self._connect()
        try:
            connection.request("GET", f"{prefix}/v1/models")
            response = connection.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"GET /v1/models returned HTTP {response.status}")
            return str(json.loads(body)["data"][0]["id"])
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError) as error:
            raise RuntimeError(f"cannot get a model id from {self.base_url}: {error!r}") from error
        finally:
            connection.close()

    def _chunks(self, response: http.client.HTTPResponse, deadline: float):
        while chunk := response.read1(65536):
            yield chunk
            if self.clock() > deadline:
                raise StreamError(f"request exceeded {self.timeout:g} s")

    def complete(self, prompt: str) -> Result:
        """Run one streamed chat request, retrying while the server answers 503.

        The delays between retries double from 50 ms up to 1 s and add up to at
        most ``busy_wait`` seconds. ``timeout`` limits each attempt.
        """
        body = json.dumps(
            {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        )
        start = self.clock()
        delay, waited, refused = FIRST_RETRY_DELAY_S, 0.0, 0
        while True:
            connection, prefix = self._connect()
            try:
                deadline = self.clock() + self.timeout
                connection.request(
                    "POST",
                    f"{prefix}/v1/chat/completions",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                response = connection.getresponse()
                if response.status == 200:
                    stream = consume_stream(self._chunks(response, deadline), self.clock)
                    break
                if response.status != 503:
                    detail = response.read(200).decode("utf-8", "replace")
                    return Result(refused=refused, error=f"HTTP {response.status}: {detail}")
            except StreamError as error:
                return Result(refused=refused, error=str(error))
            except (OSError, http.client.HTTPException, UnicodeError) as error:
                return Result(
                    refused=refused,
                    error=f"connection failed or stream cut before [DONE]: {error!r}",
                )
            finally:
                connection.close()
            refused += 1
            pause = min(delay, self.busy_wait - waited)
            if pause <= 1e-9:
                return Result(
                    refused=refused,
                    error=f"HTTP 503: server still full after {self.busy_wait:g} s of retries",
                )
            self.sleep(pause)
            waited += pause
            delay = min(delay * 2, MAX_RETRY_DELAY_S)

        times = stream.token_times
        from_usage = stream.usage_tokens is not None
        return Result(
            text=stream.text,
            tokens=stream.usage_tokens if from_usage else len(times),
            ttft_s=times[0] - start if times else None,
            gaps_s=tuple(later - earlier for earlier, later in zip(times, times[1:])),
            from_usage=from_usage,
            refused=refused,
        )


@dataclass
class Level:
    concurrency: int
    results: list[Result]
    wall_s: float

    @property
    def completed(self) -> list[Result]:
        return [result for result in self.results if result.error is None]

    @property
    def failed(self) -> int:
        return len(self.results) - len(self.completed)

    @property
    def refused(self) -> int:
        return sum(result.refused for result in self.results)

    @property
    def output_tokens(self) -> int:
        return sum(result.tokens for result in self.completed)

    @property
    def throughput(self) -> float | None:
        tokens = self.output_tokens
        return tokens / self.wall_s if tokens and self.wall_s > 0 else None

    def ttft_ms(self, q: float) -> float | None:
        values = [r.ttft_s * 1000 for r in self.completed if r.ttft_s is not None]
        return percentile(values, q)

    def itl_ms(self, q: float) -> float | None:
        return percentile([gap * 1000 for r in self.completed for gap in r.gaps_s], q)


def run_level(client: Client, requests: list[str], concurrency: int) -> Level:
    start = client.clock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(client.complete, requests))
    return Level(concurrency, results, client.clock() - start)


def build_record(level: Level, client: Client, machine: dict | None) -> dict:
    throughput = level.throughput
    sources = {"usage" if result.from_usage else "events" for result in level.completed}
    record = {
        "schema": bench_runner.SCHEMA,
        "engine": ENGINE,
        "variant": f"serve-c{level.concurrency}",
        "backend": None,
        "threads": None,
        "pp": None,
        "tg": client.max_tokens,
        "pp_tps": None,
        "tg_tps": None
        if throughput is None
        else {"median": throughput, "min": throughput, "max": throughput},
        "engine_version": None,
        "machine": machine,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": client.model_id,
        "concurrency": level.concurrency,
        "requests": len(level.results),
        "completed": len(level.completed),
        "failed": level.failed,
        "refused": level.refused,
        "output_tokens": level.output_tokens,
        "token_count_source": "mixed" if len(sources) > 1 else next(iter(sources), None),
        "wall_s": level.wall_s,
        "throughput_tps": throughput,
        "ttft_ms": {"p50": level.ttft_ms(50), "p95": level.ttft_ms(95)},
        "itl_ms": {"p50": level.itl_ms(50), "p95": level.itl_ms(95)},
    }
    bench_runner.validate_record(record)
    return record


def format_table(levels: list[Level]) -> str:
    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}"

    rows = [
        ("conc", "ok", "failed", "503", "tok/s", "ttft p50 ms", "ttft p95 ms", "itl p50 ms", "itl p95 ms")
    ]
    for level in levels:
        rows.append(
            (
                str(level.concurrency),
                str(len(level.completed)),
                str(level.failed),
                str(level.refused),
                cell(level.throughput),
                cell(level.ttft_ms(50)),
                cell(level.ttft_ms(95)),
                cell(level.itl_ms(50)),
                cell(level.itl_ms(95)),
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return "\n".join(
        "  ".join(value.rjust(width) for value, width in zip(row, widths)) for row in rows
    )


def evaluate_gates(levels: list[Level]) -> tuple[bool, list[str]]:
    total = len(levels[0].results)
    identical = 0
    for results in zip(*(level.results for level in levels)):
        identical += all(r.error is None and r.text == results[0].text for r in results)
    same = identical == total

    by_concurrency = {level.concurrency: level for level in levels}
    one, eight = by_concurrency[1], by_concurrency[8]
    ratio = eight.throughput / one.throughput if one.throughput and eight.throughput else None
    failed = one.failed + eight.failed
    # A level with failed requests did not do the whole workload, so its ratio cannot pass.
    faster = ratio is not None and failed == 0 and ratio >= BATCH8_OVER_BATCH1_MIN
    measured = "n/a" if ratio is None else f"{ratio:.2f}"
    if failed:
        measured += f", {failed} requests failed"

    return same and faster, [
        f"GATE {'PASS' if same else 'FAIL'} identical_outputs={identical}/{total}",
        f"GATE {'PASS' if faster else 'FAIL'} batch8_over_batch1>={BATCH8_OVER_BATCH1_MIN} "
        f"(measured {measured})",
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="uinfer-loadgen", description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--concurrency", default="1,4,8,16", help="comma-separated levels")
    parser.add_argument("--requests", type=int, default=64, help="requests per level")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--model-id", default=None, help="default: the first of GET /v1/models")
    parser.add_argument("--prompts", type=Path, default=None, help="text file, one prompt per line")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per request attempt")
    parser.add_argument("--busy-wait", type=float, default=10.0, help="seconds of retry delay allowed on 503")
    parser.add_argument("--output", type=Path, default=None, help="JSONL file to append records to")
    parser.add_argument("--check-gates", action="store_true", help="exit 1 when a serving gate fails")
    args = parser.parse_args(argv)

    try:
        args.concurrency = [int(item) for item in args.concurrency.split(",")]
    except ValueError:
        parser.error("--concurrency takes comma-separated integers")
    if min(args.concurrency) < 1 or len(set(args.concurrency)) != len(args.concurrency):
        parser.error("--concurrency levels must be positive and distinct")
    if args.requests < 1 or args.max_tokens < 1:
        parser.error("--requests and --max-tokens must be positive")
    if not args.timeout > 0 or not args.busy_wait >= 0:
        parser.error("--timeout must be positive and --busy-wait not negative")
    try:
        url = urlsplit(args.base_url)
        valid = url.scheme in ("http", "https") and bool(url.hostname) and url.port != 0
    except ValueError:
        valid = False
    if not valid:
        parser.error(f"--base-url must be an http or https URL, got {args.base_url!r}")
    if args.check_gates and not {1, 8} <= set(args.concurrency):
        parser.error("--check-gates needs concurrency 1 and 8")
    if args.prompts is None:
        args.prompt_list = list(DEFAULT_PROMPTS)
    else:
        try:
            lines = args.prompts.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as error:
            parser.error(f"cannot read --prompts: {error}")
        args.prompt_list = [line.strip() for line in lines if line.strip()]
        if not args.prompt_list:
            parser.error("--prompts holds no prompts")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client = Client(
        args.base_url,
        model_id=args.model_id or "",
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        busy_wait=args.busy_wait,
    )
    requests = [args.prompt_list[i % len(args.prompt_list)] for i in range(args.requests)]
    loopback = urlsplit(args.base_url).hostname in LOOPBACK_HOSTS
    machine = bench_runner.machine() if loopback else None

    levels = []
    try:
        if args.model_id is None:
            client.model_id = client.first_model()
        for concurrency in args.concurrency:
            level = run_level(client, requests, concurrency)
            levels.append(level)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps(build_record(level, client, machine)) + "\n")
    except (RuntimeError, OSError) as error:
        print(f"uinfer-loadgen: {error}", file=sys.stderr)
        return 1

    print(format_table(levels))
    for level in levels:
        errors = [result.error for result in level.results if result.error is not None]
        for message in sorted(set(errors))[:3]:
            print(f"FAILED concurrency={level.concurrency} x{errors.count(message)}: {message}")
    if args.output is not None:
        print(f"RESULTS {args.output} ({len(levels)} records)")

    ok = not any(level.failed for level in levels)
    if args.check_gates:
        passed, lines = evaluate_gates(levels)
        print("\n".join(lines))
        ok = ok and passed
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
