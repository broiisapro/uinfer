"""``uinfer serve`` answers the official ``openai`` client.

The ``python`` CI job does not build C++, so these tests skip when no built
``uinfer`` binary is present. The tiny fixture model gets a tokenizer cut down
to its 512 ids. The two tests of the real model skip when its folder is missing.
"""

from __future__ import annotations

import json
import os
import re
import select
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import openai
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures"
BINARY_CANDIDATES = (
    REPO_ROOT / "build" / "release" / "bin" / "uinfer",
    REPO_ROOT / "build" / "debug" / "bin" / "uinfer",
    REPO_ROOT / "build" / "asan" / "bin" / "uinfer",
)
REAL_MODEL = "Qwen2.5-0.5B-Instruct"
TEXT_IDS = 509  # The tiny model's vocabulary without the three special tokens.
START_TIMEOUT_S = 120
STOP_TIMEOUT_S = 60


def engine() -> Path:
    override = os.environ.get("UINFER_BIN")
    candidates = (Path(override),) if override else BINARY_CANDIDATES
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    pytest.skip("no built uinfer binary; the python CI job does not build C++")


def write_tiny_model(folder: Path) -> Path:
    for name in ("config.json", "model.safetensors"):
        shutil.copy(FIXTURES / "tiny-qwen2" / name, folder / name)
    source = json.loads((FIXTURES / "qwen2.5-tokenizer" / "tokenizer.json").read_text("utf-8"))
    model = source["model"]
    model["vocab"] = {text: id for text, id in model["vocab"].items() if id < TEXT_IDS}
    # The ids after the 256 bytes are the results of the merges, in their order.
    model["merges"] = model["merges"][: TEXT_IDS - 256]
    source["added_tokens"] = [
        {"id": TEXT_IDS + index, "content": text, "special": True}
        for index, text in enumerate(("<|endoftext|>", "<|im_start|>", "<|im_end|>"))
    ]
    (folder / "tokenizer.json").write_text(json.dumps(source), encoding="utf-8")
    return folder


class Server:
    def __init__(self, process: subprocess.Popen, url: str) -> None:
        self.process = process
        self.url = url

    def client(self) -> openai.OpenAI:
        # No retries: a test must see every error.
        return openai.OpenAI(
            base_url=f"{self.url}/v1", api_key="unused", max_retries=0, timeout=300
        )

    def stop(self, number: signal.Signals) -> int:
        self.process.send_signal(number)
        return self.process.wait(timeout=STOP_TIMEOUT_S)


@contextmanager
def running_server(model: Path, *options: str) -> Iterator[Server]:
    process = subprocess.Popen(
        [str(engine()), "serve", "--model", str(model), "--port", "0", *options],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        ready, _, _ = select.select([process.stdout], [], [], START_TIMEOUT_S)
        assert ready, "the server printed nothing"
        line = process.stdout.readline()
        match = re.fullmatch(r"uinfer serve: listening on (http://127\.0\.0\.1:\d+)\n", line)
        assert match, f"unexpected first line: {line!r}"
        yield Server(process, match[1])
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_tiny_model(tmp_path_factory.mktemp("tiny-model"))


@pytest.fixture(scope="module")
def tiny(tiny_model: Path) -> Iterator[Server]:
    with running_server(tiny_model, "--backend", "ref", "--threads", "1") as server:
        yield server
        assert server.stop(signal.SIGTERM) == 0


def ask(server: Server, text: str = "Tell me the time", **options):
    options = {"model": "tiny", "max_tokens": 40, "temperature": 0} | options
    return server.client().chat.completions.create(
        messages=[{"role": "user", "content": text}], **options
    )


def read_stream(chunks) -> tuple[str, str | None, object]:
    text, reason, usage = "", None, None
    for chunk in chunks:
        usage = chunk.usage or usage
        for choice in chunk.choices:
            text += choice.delta.content or ""
            reason = choice.finish_reason or reason
    return text, reason, usage


def test_models_lists_the_folder_name(tiny: Server, tiny_model: Path):
    assert [model.id for model in tiny.client().models.list()] == [tiny_model.name]


def test_whole_and_streamed_answers_agree(tiny: Server, tiny_model: Path):
    whole = ask(tiny)
    assert whole.object == "chat.completion"
    assert whole.model == tiny_model.name
    assert whole.choices[0].message.role == "assistant"
    assert whole.choices[0].message.content
    assert whole.choices[0].finish_reason == "length"
    assert whole.usage.completion_tokens == 40
    assert whole.usage.total_tokens == whole.usage.prompt_tokens + 40

    text, reason, usage = read_stream(
        ask(tiny, stream=True, stream_options={"include_usage": True})
    )
    assert text == whole.choices[0].message.content
    assert reason == "length"
    assert usage == whole.usage

    text, _, usage = read_stream(ask(tiny, stream=True))
    assert text == whole.choices[0].message.content
    assert usage is None


def test_the_seed_decides_a_sampled_answer(tiny: Server):
    def sampled(seed: int) -> str:
        return ask(tiny, temperature=1.5, seed=seed).choices[0].message.content

    assert sampled(1) == sampled(1)
    assert sampled(1) != sampled(2)


def test_the_answer_goes_back_as_history(tiny: Server):
    first = ask(tiny).choices[0].message
    messages = [
        {"role": "user", "content": "Tell me the time"},
        first,
        {"role": "user", "content": "And now?"},
    ]
    second = tiny.client().chat.completions.create(model="tiny", messages=messages, max_tokens=4)
    assert second.usage.prompt_tokens > ask(tiny).usage.prompt_tokens


def test_errors_reach_the_client(tiny: Server):
    with pytest.raises(openai.BadRequestError) as error:
        ask(tiny, n=2)
    assert error.value.param == "n"
    assert error.value.type == "invalid_request_error"
    with pytest.raises(openai.BadRequestError) as error:
        ask(tiny, max_tokens=100_000)
    assert error.value.code == "context_length_exceeded"
    with pytest.raises(openai.NotFoundError):
        tiny.client().embeddings.create(model="tiny", input="Hi")


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_ends_running_requests_and_the_process(tiny_model: Path, number: signal.Signals):
    with running_server(tiny_model, "--backend", "ref", "--threads", "1") as server:
        first_text = threading.Barrier(4, timeout=START_TIMEOUT_S)
        ended = []

        def read_until_cut() -> None:
            started = False
            try:
                # New requests until the server is gone, so that some are always running.
                while True:
                    for chunk in ask(server, max_tokens=400, stream=True):
                        if not started and chunk.choices[0].delta.content:
                            started = True
                            first_text.wait()
            except openai.APIError as error:
                ended.append(error)

        threads = [threading.Thread(target=read_until_cut) for _ in range(3)]
        for thread in threads:
            thread.start()
        first_text.wait()
        start = time.monotonic()
        assert server.stop(number) == 0
        assert time.monotonic() - start < 30
        for thread in threads:
            thread.join(timeout=STOP_TIMEOUT_S)
            assert not thread.is_alive()
        assert len(ended) == 3


@pytest.fixture(scope="module")
def real() -> Iterator[Server]:
    folder = os.environ.get("UINFER_MODEL_DIR", Path.home() / ".cache" / "uinfer-models")
    model = Path(folder) / REAL_MODEL
    if not (model / "model.safetensors").is_file():
        pytest.skip(f"no {REAL_MODEL} in {folder}")
    with running_server(model) as server:
        yield server
        assert server.stop(signal.SIGTERM) == 0


def test_real_model_whole(real: Server):
    answer = ask(real, "What is the capital of France? Answer with one word.", model=REAL_MODEL)
    assert "Paris" in answer.choices[0].message.content
    assert answer.choices[0].finish_reason == "stop"


def test_real_model_streamed(real: Server):
    text, reason, usage = read_stream(
        ask(
            real,
            "What is the capital of France? Answer with one word.",
            model=REAL_MODEL,
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    assert "Paris" in text
    assert reason == "stop"
    assert usage.completion_tokens > 0
