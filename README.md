# μInfer

**μInfer** is a from-scratch C++20 inference engine for **Qwen2.5-0.5B**, a 24-layer, 896-wide decoder. It reads the official safetensors weights, tokenizes with its own byte-level BPE, runs the full transformer forward pass with a KV cache, and decodes with greedy or top-p sampling. It has int8 weight-only quantization and hand-written NEON and AVX2 kernels, and its logits match PyTorch fp32 within 0.0003.

## Results

<!-- bench:start -->
<!-- bench:end -->

![Prompt processing and decode throughput by engine](docs/img/bench.png)

## Does it match PyTorch?

`uinfer-parity` compares the engine with Hugging Face Transformers in fp32: every logit of three fixed prompts, 32 greedy tokens for each, and perplexity over 8,176 scored WikiText-2 tokens. This is its output at commit `7fa8006`, from a [GitHub-hosted Apple silicon runner](https://github.com/broiisapro/uinfer/actions/runs/51518222871):

```
PARITY PASS backend=neon dtype=f32 max_abs_diff=0.000282764 top1=100.00%
PARITY PASS backend=ref dtype=f32 max_abs_diff=0.00018698 top1=100.00%
PARITY PASS backend=accelerate dtype=f32 max_abs_diff=0.00017643 top1=100.00%
GREEDY PASS prompts=3 tokens=32 identical=3
PPL PASS uinfer=20.2888 hf=20.2867 rel=0.000100928
INT8 PASS ppl_f32=20.2888 ppl_int8=20.3455 ratio=1.0028 top1_vs_f32=96.82%
```

The limits are fixed in [`thresholds.py`](python/uinfer_validate/thresholds.py): 0.001 for any logit, 0.1% for perplexity, and a perplexity ratio of 1.03 for int8. The same comparison runs every night.

## Quick start

On an Apple silicon Mac with Xcode's command-line tools:

```bash
brew install cmake ninja uv
git clone https://github.com/broiisapro/uinfer.git && cd uinfer

cmake --preset release && cmake --build --preset release
ctest --preset release

./scripts/fetch_model.sh        # about 2 GB, every file checked against a pinned SHA-256

./build/release/bin/uinfer chat --model models/Qwen2.5-0.5B-Instruct --quant int8
```

`chat` keeps the conversation until you type `/exit`. For one answer, pass the question:

```bash
./build/release/bin/uinfer chat --model models/Qwen2.5-0.5B-Instruct --quant int8 \
  --temp 0 -n 32 --prompt "What is the capital of Canada? Answer in one word."
```

On Linux, install `git`, `curl`, `clang`, `cmake` 3.28 or newer and `ninja` (the package is called `ninja-build` on Ubuntu, and 24.04 has all of them), and use the preset `linux-x64` or `linux-arm64` in place of `release`. The program is then in `build/<preset>/bin/`.

`serve` answers many clients at once, through the chat API that OpenAI's client libraries use:

```bash
./build/release/bin/uinfer serve --model models/Qwen2.5-0.5B-Instruct --quant int8
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of Canada?"}]}'
```

The other commands are `run`, `bench`, `ppl`, `dump-logits`, `dump-hidden`, `convert` and `info`; each one explains itself with `--help`. `convert` writes a model as one `.uinfer` file, which loads without converting the weights again.

To repeat the PyTorch comparison:

```bash
uv sync --project python --frozen
uv run --project python python python/uinfer_validate/golden_logits.py --model models/Qwen2.5-0.5B
git checkout -- tests/fixtures/qwen-parity/goldens_summary.json   # keep the committed reference
uv run --project python uinfer-parity --model models/Qwen2.5-0.5B \
  --engine build/release/bin/uinfer --check logits,greedy,ppl,int8 --backends neon,ref,accelerate
```

## Architecture

[`docs/architecture.md`](docs/architecture.md) describes the modules, the data flow, the memory layouts and the reasons behind them. The public headers in [`include/uinfer/`](include/uinfer) are the contract between modules.

## Kernels

One table of functions per CPU backend holds all the math, and the backend is chosen once, when the model loads. The Metal backend runs the whole forward pass on the GPU instead.

| Backend | Runs on | f32 | int8 |
|---|---|---|---|
| `ref` | everything | yes | yes |
| `neon` | arm64 | yes | yes |
| `avx2` | x86-64 with AVX2 and FMA | yes | yes |
| `accelerate` | macOS | yes | no |
| `metal` | Apple silicon GPU, only in the preset `release-metal` | yes | yes |

- `ref` is plain scalar code, checked against NumPy. Every other backend is tested against it.
- The NEON and AVX2 kernels are written by hand with intrinsics. A check in CI inspects the built libraries and fails if they call Accelerate, BLAS or ggml.
- `--quant int8` is weight-only and symmetric, with one scale per output row; activations stay in f32. There are more formats, such as bf16 and int4: [`docs/epic-04-performance.md`](docs/epic-04-performance.md) lists them.
- `accelerate` calls Apple's library and is there for comparison.

More on [the int4 format](docs/epic-05-int4-gptq.md), [the server](docs/epic-06-serving.md), [speculative decoding](docs/epic-07-speculative.md) and [Metal](docs/epic-08-metal.md).

## Reproducing the benchmarks

Close everything else and plug the machine in. `uinfer-bench` stops if it finds other heavy processes running. PyTorch and llama.cpp are measured in the same run; llama.cpp is a CPU-only build of a pinned version.

```bash
./scripts/build_llamacpp.sh
uv run --project python uinfer-bench --suite full --check-gates
uv run --project python uinfer-report --readme
```

The last command rewrites the table above from the newest file in `bench/results/`. No number in it is typed by hand, and CI fails if one is changed.

## Data and licenses

μInfer is under the [MIT license](LICENSE).

- **Qwen2.5-0.5B** (Alibaba Cloud), Apache-2.0. The weights are downloaded, not included. Its tokenizer and configuration files are in `tests/fixtures/` with their license.
- **WikiText-2** (Salesforce Research), CC BY-SA 3.0 and GFDL. A short excerpt of the test split is in `tests/fixtures/`, with its [license note](tests/fixtures/LICENSE.wikitext2.txt).
- **Libraries**, fetched at build time: [nlohmann/json](https://github.com/nlohmann/json), [utf8proc](https://github.com/JuliaStrings/utf8proc) and [cpp-httplib](https://github.com/yhirose/cpp-httplib) (all MIT) in the program, Apple's [metal-cpp](https://github.com/apple/metal-cpp) (Apache-2.0) with the Metal backend, [GoogleTest](https://github.com/google/googletest) (BSD-3-Clause) and [Google Benchmark](https://github.com/google/benchmark) (Apache-2.0) for tests and microbenchmarks.

## Thanks

To the Qwen team for the model, to Hugging Face Transformers for the reference implementation, and to [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) for the baseline. No llama.cpp code is linked into μInfer.
