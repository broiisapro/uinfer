"""Load generator tests against a small fake OpenAI-compatible server.

The fake listens on port 0. Throughput in the gate tests is set by replacing
each level's measured wall time, so no result depends on machine speed.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from uinfer_validate import bench_runner, loadgen
from uinfer_validate.thresholds import BATCH8_OVER_BATCH1_MIN

MACHINE = {"cpu": "Fake CPU", "p_cores": 4, "e_cores": 6, "os": "macOS 0", "compiler": "clang 0"}


def event(payload: dict) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def delta(**fields) -> bytes:
    return event({"choices": [{"index": 0, "delta": fields}]})


DONE = b"data: [DONE]\n\n"


class FakeServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.lock = threading.Lock()
        self.bodies: list[dict] = []
        self.in_flight = 0
        self.peak = 0
        self.refuse = 0  # answer this many chat requests with 503 first
        self.status = 200
        self.truncate = False
        self.barrier: threading.Barrier | None = None
        self.barrier_requests = 0  # how many of the first requests meet at the barrier
        self.text_follows_load = False
        self.usage_tokens: int | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeServer

    def log_message(self, *args) -> None:
        pass

    def reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self) -> None:
        assert self.path == "/v1/models"
        self.reply(200, json.dumps({"data": [{"id": "fake-model"}]}).encode())

    def do_POST(self) -> None:
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = self.server
        with server.lock:
            if server.refuse > 0:
                server.refuse -= 1
                refused = True
            else:
                refused = False
                index = len(server.bodies)
                server.bodies.append(body)
                server.in_flight += 1
                server.peak = max(server.peak, server.in_flight)
        if refused:
            self.reply(503, b'{"error": "server full"}')
            return
        batched = server.barrier is not None and index < server.barrier_requests
        try:
            if batched:
                server.barrier.wait(timeout=5)
        finally:
            with server.lock:
                server.in_flight -= 1
        if server.status != 200:
            self.reply(server.status, b'{"error": "broken"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        prompt = body["messages"][-1]["content"]
        suffix = " (batched)" if batched and server.text_follows_load else ""
        first = delta(role="assistant", content="")
        self.chunk(b": keepalive\n\n" + first[:9])
        self.chunk(first[9:])
        self.chunk(delta(content="echo: "))
        self.chunk(delta(content=prompt + suffix))
        if server.truncate:
            self.close_connection = True
            return
        if server.usage_tokens is not None:
            self.chunk(event({"choices": [], "usage": {"completion_tokens": server.usage_tokens}}))
        self.chunk(DONE)
        self.wfile.write(b"0\r\n\r\n")


@pytest.fixture()
def server():
    fake = FakeServer()
    thread = threading.Thread(target=fake.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield fake
    fake.shutdown()
    fake.server_close()


@pytest.fixture(autouse=True)
def fixed_machine(monkeypatch):
    monkeypatch.setattr(bench_runner, "machine", lambda: dict(MACHINE))


def set_wall_times(monkeypatch, seconds: dict[int, float]) -> None:
    """Replace each level's measured wall time with a chosen one."""
    measured = loadgen.run_level

    def run_level(*args, **kwargs):
        level = measured(*args, **kwargs)
        return dataclasses.replace(level, wall_s=seconds[level.concurrency])

    monkeypatch.setattr(loadgen, "run_level", run_level)


def run_main(server: FakeServer, *args: str) -> int:
    return loadgen.main(["--base-url", server.url, *args])


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def timed(clock: FakeClock, chunks: list[tuple[float, bytes]]):
    for when, data in chunks:
        clock.now = when
        yield data


def test_percentile_on_known_values():
    assert loadgen.percentile([4.0, 1.0, 3.0, 2.0], 50) == pytest.approx(2.5)
    assert loadgen.percentile(list(range(1, 101)), 95) == pytest.approx(95.05)
    assert loadgen.percentile([7.0], 95) == 7.0
    assert loadgen.percentile([], 50) is None


def test_sse_events_split_across_reads_and_comments():
    parser = loadgen.SSEParser()
    stream = ': ping\r\n\r\nevent: message\ndata: {"a": "é"}\r\n\r\ndata: one\ndata:two\n\n'.encode()
    events = []
    for offset in range(len(stream)):
        events += parser.feed(stream[offset : offset + 1])
    assert events == ['{"a": "é"}', "one\ntwo"]


def test_stream_times_skip_role_only_delta():
    clock = FakeClock()
    token = delta(content="b")
    stream = loadgen.consume_stream(
        timed(
            clock,
            [
                (1.0, delta(role="assistant")),
                (2.0, delta(role="assistant", content="")),
                (3.0, delta(content="a")),
                (4.0, token[:7]),
                (6.0, token[7:]),
                (7.0, event({"choices": [], "usage": {"completion_tokens": 9}}) + DONE),
            ],
        ),
        clock,
    )
    assert stream.text == "ab"
    assert stream.token_times == [3.0, 6.0]
    assert stream.usage_tokens == 9


@pytest.mark.parametrize(
    "chunks",
    [
        [delta(content="a")],
        [delta(content="a"), b"data: [DONE]\n"],
        [event({"error": {"message": "out of memory"}}), DONE],
    ],
)
def test_incomplete_or_failed_stream_is_an_error(chunks):
    with pytest.raises(loadgen.StreamError):
        loadgen.consume_stream(iter(chunks), FakeClock())


def client(server: FakeServer, **options) -> loadgen.Client:
    return loadgen.Client(server.url, model_id="fake-model", max_tokens=8, **options)


def test_503_is_retried_and_the_wait_counts_towards_first_token(server):
    server.refuse = 2
    clock = FakeClock()
    result = client(server, clock=clock, sleep=clock.sleep).complete("hi")
    assert result.error is None
    assert result.text == "echo: hi"
    assert result.refused == 2
    assert result.ttft_s == pytest.approx(0.05 + 0.1)


def test_503_beyond_the_bound_is_a_failure(server):
    server.refuse = 1000
    clock = FakeClock()
    result = client(server, busy_wait=2.0, clock=clock, sleep=clock.sleep).complete("hi")
    assert "503" in result.error
    assert clock.now == pytest.approx(2.0)
    assert result.refused == 1000 - server.refuse
    assert not server.bodies


def test_http_error_and_truncated_stream_fail_the_request(server):
    server.status = 500
    assert "HTTP 500" in client(server).complete("hi").error
    server.status = 200
    server.truncate = True
    assert "[DONE]" in client(server).complete("hi").error


def test_run_passes_both_gates_and_writes_valid_records(server, tmp_path, monkeypatch, capsys):
    set_wall_times(monkeypatch, {1: 8.0, 4: 4.0, 8: 2.0, 16: 2.0})
    server.usage_tokens = 10
    server.barrier = threading.Barrier(8)
    server.barrier_requests = 32
    output = tmp_path / "out" / "serve.jsonl"
    code = run_main(
        server,
        "--concurrency", "8,1,4,16",
        "--requests", "32",
        "--max-tokens", "12",
        "--output", str(output),
        "--check-gates",
    )
    out = capsys.readouterr().out
    assert code == 0, out
    lines = out.splitlines()
    assert "GATE PASS identical_outputs=32/32" in lines
    assert f"GATE PASS batch8_over_batch1>={BATCH8_OVER_BATCH1_MIN} (measured 4.00)" in lines
    assert server.peak >= 8

    assert len(server.bodies) == 128
    body = server.bodies[0]
    assert body["model"] == "fake-model"
    assert body["stream"] is True and body["temperature"] == 0
    assert body["max_tokens"] == 12
    sent = [[b["messages"][-1]["content"] for b in server.bodies[i : i + 32]] for i in range(0, 128, 32)]
    assert all(sorted(level) == sorted(sent[0]) for level in sent)

    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [record["concurrency"] for record in records] == [8, 1, 4, 16]
    for record in records:
        bench_runner.validate_record(record)
        assert record["engine"] == "uinfer-serve"
        assert record["variant"] == f"serve-c{record['concurrency']}"
        assert record["pp_tps"] is None and record["threads"] is None
        assert record["tg"] == 12
        assert record["requests"] == record["completed"] == 32
        assert record["failed"] == record["refused"] == 0
        assert record["output_tokens"] == 320
        assert record["machine"] == MACHINE
        assert record["throughput_tps"] == pytest.approx(320 / record["wall_s"])
        assert record["tg_tps"]["median"] == record["throughput_tps"]
        assert set(record["ttft_ms"]) == set(record["itl_ms"]) == {"p50", "p95"}
    assert records[1]["throughput_tps"] == pytest.approx(40.0)

    assert run_main(server, "--concurrency", "1", "--requests", "2", "--output", str(output)) == 0
    assert len(output.read_text(encoding="utf-8").splitlines()) == 5


def test_requests_in_flight_match_the_concurrency(server):
    server.barrier = threading.Barrier(4)
    server.barrier_requests = 12
    assert run_main(server, "--concurrency", "4", "--requests", "12") == 0
    assert server.peak == 4


def test_output_that_depends_on_load_fails_only_the_identity_gate(server, monkeypatch, capsys):
    set_wall_times(monkeypatch, {1: 8.0, 8: 2.0})
    server.barrier = threading.Barrier(8)
    server.barrier_requests = 16
    server.text_follows_load = True
    assert run_main(server, "--concurrency", "8,1", "--requests", "16", "--check-gates") == 1
    out = capsys.readouterr().out
    assert "GATE FAIL identical_outputs=0/16" in out.splitlines()
    assert f"GATE PASS batch8_over_batch1>={BATCH8_OVER_BATCH1_MIN}" in out


def test_no_speedup_fails_only_the_throughput_gate(server, monkeypatch, capsys):
    set_wall_times(monkeypatch, {1: 2.0, 8: 2.0})
    assert run_main(server, "--concurrency", "1,8", "--requests", "8", "--check-gates") == 1
    lines = capsys.readouterr().out.splitlines()
    assert "GATE PASS identical_outputs=8/8" in lines
    assert f"GATE FAIL batch8_over_batch1>={BATCH8_OVER_BATCH1_MIN} (measured 1.00)" in lines


def test_failed_requests_fail_the_run_and_both_gates(server, monkeypatch, capsys):
    set_wall_times(monkeypatch, {1: 8.0, 8: 1.0})
    server.status = 500
    assert run_main(server, "--concurrency", "1,8", "--requests", "4", "--check-gates") == 1
    out = capsys.readouterr().out
    assert "GATE FAIL identical_outputs=0/4" in out
    assert f"GATE FAIL batch8_over_batch1>={BATCH8_OVER_BATCH1_MIN}" in out
    assert "HTTP 500" in out

    assert run_main(server, "--concurrency", "1", "--requests", "4") == 1


def test_unreachable_server_exits_1(capsys):
    fake = FakeServer()
    url = fake.url
    fake.server_close()
    assert loadgen.main(["--base-url", url, "--requests", "1"]) == 1
    assert "uinfer-loadgen:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        ["--concurrency", "0"],
        ["--concurrency", "1,x"],
        ["--concurrency", "1,1"],
        ["--requests", "0"],
        ["--max-tokens", "0"],
        ["--timeout", "0"],
        ["--base-url", "ftp://host"],
        ["--base-url", "http://host:port"],
        ["--prompts", "/nonexistent/prompts.txt"],
        ["--concurrency", "1,4", "--check-gates"],
        ["--no-such-option"],
    ],
)
def test_bad_usage_exits_2(args):
    with pytest.raises(SystemExit) as error:
        loadgen.main(args)
    assert error.value.code == 2


def test_prompts_file_is_cycled(server, tmp_path):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("alpha\n\nbeta\n", encoding="utf-8")
    assert run_main(server, "--concurrency", "1", "--requests", "3", "--prompts", str(prompts),
                    "--model-id", "chosen") == 0
    assert [b["messages"][-1]["content"] for b in server.bodies] == ["alpha", "beta", "alpha"]
    assert server.bodies[0]["model"] == "chosen"
