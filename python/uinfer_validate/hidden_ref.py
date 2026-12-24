# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numpy==2.5.4",
#     "torch==2.14.1",
#     "transformers==4.51.3",
#     "vibevoice @ git+https://github.com/microsoft/VibeVoice@16fb2cb1217c9934a886e1948ffb06120caa2df5",
# ]
# ///
"""Produce the reference hidden states of VibeVoice-Realtime's language model.

This is the reference for FR-7.2: Microsoft's own ``vibevoice`` package in fp32
on CPU, with eager attention and deterministic algorithms. The package needs
transformers 4, which the project's environment does not have, so this file is a
script with its own pinned dependencies (above). Run it with ``--script``::

    uv run --script python/uinfer_validate/hidden_ref.py --model DIR

The language model is two Qwen2.5 decoders in a row. The first turns token ids
into hidden states. The second takes those states plus a type vector, which
marks every position as text here, and gives the states the speech part of the
model would use. For each of the three prompts in
``tests/fixtures/qwen-parity/prompts.json`` (VibeVoice uses the Qwen2.5
tokenizer) both results are kept.

Outputs, float32, in ``<model dir>/../goldens/<model>@<config sha256>/``:

- ``<prompt>.lm.npy``: ``[n, hidden]`` after the first decoder;
- ``<prompt>.tts.npy``: ``[n, hidden]`` after the second decoder;
- ``text_type.npy``: ``[hidden]``, the type vector.

``tests/fixtures/qwen-parity/vibevoice_hidden_summary.json`` (committed) holds their
checksums, which ``uinfer-parity --check hidden`` verifies, and the versions
used. ``--check`` recomputes everything and compares it with that file without
writing anything. Run only one real-model process at a time.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from uinfer_validate.golden_logits import (  # noqa: E402
    PROMPTS_PATH,
    goldens_dir,
    peak_rss_bytes,
    read_lock,
    sha256_file,
)

SUMMARY_PATH = PROMPTS_PATH.with_name("vibevoice_hidden_summary.json")
REPO = "microsoft/VibeVoice-Realtime-0.5B"
PACKAGE_COMMIT = "16fb2cb1217c9934a886e1948ffb06120caa2df5"
TEXT_TYPE = 1
DEFAULT_THREADS = 4


def verify_model(model_dir: Path) -> dict:
    """Check the model files against ``scripts/models.lock``."""
    pins = read_lock().get(REPO)
    if not pins:
        raise SystemExit(f"hidden_ref: scripts/models.lock has no record of {REPO}")
    for name in ("config.json", "model.safetensors"):
        path = model_dir / name
        if not path.is_file():
            raise SystemExit(
                f"hidden_ref: {path} is missing; run scripts/fetch_model.sh --with vibevoice-rt"
            )
        digest = sha256_file(path)
        if digest != pins[name][1]:
            raise SystemExit(f"hidden_ref: {path} has sha256 {digest}, pinned is {pins[name][1]}")
    return {
        "repo": REPO,
        "revision": pins["config.json"][0],
        "config_sha256": pins["config.json"][1],
        "weights_sha256": pins["model.safetensors"][1],
    }


def refuse_random_weights(missing: list[str]) -> None:
    """Raise when a tensor this reference uses was not in the checkpoint.

    transformers fills missing tensors with random numbers and only warns. The
    checkpoint does lack a part of the speech encoder, which is not used here.
    """
    used = ("model.language_model.", "model.tts_language_model.", "model.tts_input_types.")
    random = sorted(name for name in missing if name.startswith(used))
    if random:
        raise SystemExit(f"hidden_ref: not in the checkpoint: {', '.join(random[:3])}")


def reference_states(model, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The hidden states after the first and after the second decoder."""
    import torch

    tokens = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        first = model.forward_lm(input_ids=tokens, use_cache=False, return_dict=True)
        first_states = first.last_hidden_state
        second = model.forward_tts_lm(
            input_ids=tokens,
            lm_last_hidden_state=first_states,
            tts_text_masks=torch.full((1, 1), TEXT_TYPE),
            use_cache=False,
            return_dict=True,
        )
    return first_states[0].numpy(), second.last_hidden_state[0].numpy()


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, np.ascontiguousarray(array, dtype="<f4"))
    return buffer.getvalue()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="VibeVoice-Realtime-0.5B directory")
    parser.add_argument("--out-dir", type=Path, default=None, help="where the arrays go (default: next to the model)")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch threads (default: %(default)s)")
    parser.add_argument("--check", action="store_true", help="recompute and compare with the committed summary; write nothing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start = time.time()
    model_dir = args.model.resolve()
    identity = verify_model(model_dir)

    import torch
    import transformers
    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)
    model, loading = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    refuse_random_weights(loading["missing_keys"])
    model.eval()

    arrays = {"text_type": model.model.tts_input_types.weight[TEXT_TYPE].detach().numpy()}
    prompts = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))["prompts"]
    for prompt in prompts:
        first, second = reference_states(model, prompt["ids"])
        arrays[f"{prompt['name']}.lm"], arrays[f"{prompt['name']}.tts"] = first, second

    files = {f"{name}.npy": npy_bytes(array) for name, array in arrays.items()}
    summary = {
        "schema": 1,
        "model": {**identity, "dtype": "float32", "device": "cpu", "attn_implementation": "eager"},
        "environment": {
            "vibevoice_commit": PACKAGE_COMMIT,
            "torch": torch.__version__.split("+", 1)[0],
            "transformers": transformers.__version__,
        },
        "files": {
            name: {
                "shape": list(arrays[name.removesuffix(".npy")].shape),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            for name, data in files.items()
        },
    }
    largest = max(float(np.abs(array).max()) for array in arrays.values())
    print(
        f"hidden_ref: {len(prompts)} prompts, largest |value| {largest:.4g}, "
        f"wall={time.time() - start:.1f}s peak_rss={peak_rss_bytes() / (1 << 20):.0f}MB"
    )

    if args.check:
        if json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) != summary:
            print(f"hidden_ref: the results differ from {SUMMARY_PATH}")
            return 1
        print("hidden_ref: the results match the committed summary")
        return 0

    dest = args.out_dir or goldens_dir(model_dir, identity["config_sha256"])
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"hidden_ref: wrote {len(files)} arrays to {dest} and {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
