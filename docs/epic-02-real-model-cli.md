# Epic 02 — Real model, CLI and end-to-end parity

## Goal

Epic 01 built every independent component of μInfer and validated it against committed goldens. Epic 02
connects them into one binary: it loads the real Qwen2.5-0.5B checkpoint in f32 and int8, exposes the
CLI that both users and the Python harness drive, turns the forward pass into generation and ChatML
chat, records prefill/decode throughput, and closes the loop with the first real-model parity run
against PyTorch fp32 (#86–#101). By the end of the epic `uinfer` loads the 988 MB checkpoint, matches
Hugging Face logits within `2.9e-4` on every backend with 100% top-1 agreement, reproduces the reference
perplexity within 0.011%, and runs the int8 model at a 1.0028 perplexity ratio with 96.82%
teacher-forced top-1 agreement (#93).

| Issue | PR | Delivered |
|---|---|---|
| #72 load Qwen2 from safetensors | #86 | HF tensor-name mapping, BF16→F32 per tensor, shape validation, `Qwen2Model::load` |
| #73 int8 weight-only path | #87 | Per-row int8 linears and embedding, q8 forward branches, backend rejection |
| #74 real-model parity | #93 | PyTorch fp32 logits/greedy/perplexity/int8 comparison over the real Qwen2.5-0.5B |
| #75 decode hot path | #96 | Allocation-free warm decode and threaded attention heads |
| #76 CLI skeleton | #88 | The first subcommands, shared option parsing, `info`, `dump-logits`, `ppl` |
| #77 generation loop | #90 | `Generate`, `uinfer run`, streaming UTF-8, exact summary line |
| #78 chat | #94 | ChatML template, interactive and one-shot chat, multi-turn KV reuse |
| #79 benchmark record | #95 | `uinfer bench` table/JSON record and the demo tape |
| #80 CI cost | #84 | One run per pull request at ready, single-core container budget |
| #81 link order and strict suite | #89 | GNU ld link fix, no skips for missing backend entries, ccache |
| #82 self-contained references | #91 | Header comments and planning-label cleanup |
| #92 perplexity offset | #99 | Logits at position `p` score token `p + 1`; golden-logits regression test |
| #97 peak memory | #100, #102 | Additive `pread` tensor reads, row-blocked int8 quantization, measured RSS |
| #98 int8 CLI coverage | #101 | int8 dump/run/ppl contract tests and the profiling model argument |
| #83 this record | this PR | Epic 02 documentation |

Final state on merged `main` (`a63dace`), measured in this checkout: `ctest --preset release` 231/231,
`ctest --preset asan` 231/231, `ctest --preset tsan -R 'Determinism|Generate|Chat'` 11/11,
`ctest --preset x86_64-rosetta` 236/236 under Rosetta 2, `pytest python/tests -q` 145 passed,
`clang-format --dry-run --Werror` clean over every tracked C++ source, `scripts/gen_thresholds.py
--check` up to date, and `scripts/check_no_foreign_kernels.sh build/release` OK (#86–#102). The two
documented accelerate q8 entries are the only skipped tests (#89).

## How it works

### Real-model loading (#86, #87, #100, #102)

`Qwen2Model::load(dir, options)` reads `config.json`, opens `model.safetensors`, maps the Hugging Face
tensor names into `Weights`, converts each BF16 tensor to f32 exactly (a 16-bit left shift), validates
every shape against the config, and closes the file before returning (#86). Tied checkpoints need no
`lm_head.weight`; a checkpoint with a separate output matrix is refused with an error (since #114),
because `Weights` has room for only one. Missing and unexpected tensor names are reported together, sorted within each group, and an unsupported
dtype is rejected with the tensor name. A backend that is not compiled in or not supported at runtime
fails before the checkpoint is opened, so a bad `--backend` is a fast error (#86).

Tensor data is not read through the mapping (#102). Each tensor is streamed with the `pread`-based
`SafetensorsFile::read_tensor_range` added in #100, in 4 MiB blocks, and each block is converted directly
into its destination buffer, so at most one block of the checkpoint is resident at a time (#102). The
source and converted blocks share one reusable buffer for the whole load; only the small tensor headers
are ever touched through the mapping (#102). The f32 path therefore owns one `std::vector<float>` per
tensor plus one block buffer, and the int8 path converts and quantizes row blocks straight from BF16,
never materializing a full f32 copy of any matrix, including the 151,936 × 896 embedding (#102).
Per-block quantization is bit-identical to quantizing the whole matrix because the scale is per output
row; `Qwen2.Int8LoadMatchesInMemoryQuantize` passes unchanged (#102). Norm weights and the q/k/v biases
always stay f32; every linear and the embedding become q8 (#87).

Measured on the real checkpoint with `max_seq 2048` and one process at a time (#102): f32 peak resident
set size **2,091,925,504 bytes (2.09 GB)** against the 2.6 GB target (previously 2.97 GB), int8 **616,382,464
bytes (0.62 GB)** against the 1.0 GB target (previously 2.06 GB), and warm f32 load 0.207–0.347 s against
the 3.0 s target. Peak memory footprint is 2,069,072,056 bytes (f32) and 592,757,912 bytes (int8). The
f32 weights alone are 1.98 GB, so the loader adds about 0.11 GB; the q8 weights are 496 MB (#102).

### The int8 path (#87)

Quantization is symmetric, weight-only and per output row: `scale[r] = max_j |W[r,j]| / 127`,
`q[r,j] = round_half_away_from_zero(W[r,j] / scale[r])`, and `group` stays 0 (one scale per row).
Weights keep the HF `[out, in]` orientation, so a scale belongs to one row and a GEMV reads contiguous
rows (#87). Activations, RMSNorm, RoPE, attention and the KV cache remain f32. The loader quantizes one
row block at a time and folds the block results into the destination matrix (#102).

The forward pass has two int8 branches: decode (`n == 1`) calls `gemv_q8`, prefill and `all_logits`
call `gemm_q8`, and the embedding lookup dequantizes exactly one row (#87). An `all_logits` pass uses a
single `gemm_q8` for the tied LM head instead of one GEMV per position (#87). Selecting
`--quant int8 --backend accelerate` is rejected with an error naming both the backend and int8, because
Accelerate has no q8 entries (#87, #89). On the tiny fixture `Qwen2.Int8TinyCloseToF32` measures a
maximum |Δlogit| of `3.709e-02` and 98.93% teacher-forced top-1 agreement with the f32 engine (gate
95%); the real-text gate is reported under parity below (#87).

### Real-model parity (#93)

`uinfer-parity --model $UINFER_MODEL_DIR/Qwen2.5-0.5B --engine build/release/bin/uinfer
--check logits,greedy,ppl,int8 --backends neon,ref,accelerate` compares the engine with Hugging Face
fp32 references over the three fixed prompts and the WikiText-2 excerpt, and talks to the engine only
through the CLI (`dump-logits` → `.npy`, `ppl`, the `run` summary line) (#93). List `neon` first: greedy
decoding, perplexity and the int8 check use only the first backend, and `ref` is very slow there. It reports
`PARITY PASS` per backend, `GREEDY PASS`, `PPL PASS` and `INT8 PASS`; the AVX2 backend is checked
separately under Rosetta 2 with `ROSETTA_ADVERTISE_AVX=1` and is informational because Rosetta timings
are emulated (#93).

The reference logits are too large to commit: the repository holds only their hashes and a summary
(`tests/fixtures/qwen-parity/goldens_summary.json`). Create them once, after downloading the model and
before the first `uinfer-parity`. The script also rewrites the summary, which records the thread count and
the Python version of the machine, so restore the committed one afterwards:

```
uv run --project python python python/uinfer_validate/golden_logits.py --model "$UINFER_MODEL_DIR/Qwen2.5-0.5B"
git checkout -- tests/fixtures/qwen-parity/goldens_summary.json
```

The output is from the `model-parity` workflow on 2026-12-24, at `f1f1365`:

```
$ uv run --project python uinfer-parity --model ~/.cache/uinfer-models/Qwen2.5-0.5B \
    --engine build/release/bin/uinfer --check logits,greedy,ppl,int8 --backends neon,ref,accelerate
PARITY PASS backend=neon dtype=f32 max_abs_diff=0.000190735 top1=100.00%
PARITY DETAIL backend=neon mean_abs_diff=1.24667e-05 kl_hf_uinfer=9.90335e-11
PARITY PASS backend=ref dtype=f32 max_abs_diff=0.00018698 top1=100.00%
PARITY DETAIL backend=ref mean_abs_diff=1.33108e-05 kl_hf_uinfer=9.47031e-11
PARITY PASS backend=accelerate dtype=f32 max_abs_diff=0.00017643 top1=100.00%
PARITY DETAIL backend=accelerate mean_abs_diff=1.14493e-05 kl_hf_uinfer=9.12504e-11
GREEDY PASS prompts=3 tokens=32 identical=3
PPL PASS uinfer=20.2888 hf=20.2867 rel=0.000100856
INT8 PASS ppl_f32=20.2888 ppl_int8=20.3455 ratio=1.0028 top1_vs_f32=96.82%
exit=0
```

The AVX2 backend, checked separately under Rosetta 2 with `ROSETTA_ADVERTISE_AVX=1`, is informational
because Rosetta timings are emulated (#93):

```
$ ROSETTA_ADVERTISE_AVX=1 uv run --project python uinfer-parity --model ~/.cache/uinfer-models/Qwen2.5-0.5B \
    --engine build/x86_64-rosetta/bin/uinfer --check logits --backends avx2
PARITY PASS backend=avx2 dtype=f32 max_abs_diff=0.000278428 top1=100.00%
PARITY DETAIL backend=avx2 mean_abs_diff=1.39873e-05 kl_hf_uinfer=1.05619e-10
exit=0
```

Hidden-state diagnostics from `--dump-hidden` over 25 recorded states put the maximum |Δ| between
`8.5e-4` and `1.4e-3` with logits inside `2.9e-4`; layer 0 is exact and layer 1 is about `3e-5`, so
there is no layer jump and the residual is f32 accumulation rounding inside the `1e-3` gate (#93).

On the Instruct checkpoint, the int8 chat smoke test answers correctly and prints the required summary
line (#93):

```
$ build/release/bin/uinfer chat --model ~/.cache/uinfer-models/Qwen2.5-0.5B-Instruct \
    --quant int8 --temp 0 -n 32 --prompt "What is the capital of Canada? Answer in one word."
 Ottawa
[uinfer] prompt=41 tok (302.9 tok/s) gen=2 tok (103.2 tok/s) backend=neon quant=int8 threads=4
```

The first real-model run also exercised the perplexity gate end to end and exposed an off-by-one in
`uinfer ppl`: logits at position `p` were scored against token `p` instead of `p + 1`, which read
`ppl=36476.1` against the Hugging Face value `20.2867` (#92). The fix scores `p + 1`, makes the first
token of each window context only, and adds `Cli.PplScoresNextTokenFromGoldenLogits`, which derives the
expected perplexity from the committed `golden_logits.npy` with the same windowing (#99). The
re-measured value matches the reference within 0.1% (#93).

### CLI subcommands and their contract (#88, #90, #94, #95, #99, #101)

One executable dispatches every subcommand from `tools/uinfer/main.cpp`: the ones below, and `convert`,
which was added later and writes a model as one `.uinfer` file (#114). Every subcommand accepts
`--help`, and the shared options are `--model`, `--backend`, `--quant`, `--threads` and `--max-seq` (#88). Exit codes are 0 for success, 2 for a usage error (unknown flag, stray argument, missing or
invalid value) and 1 for a runtime failure (#88).

- **`info [--json]`** prints the CPU brand, detected features (NEON/DotProd/I8MM/BF16/SME on arm64;
  AVX2/FMA/F16C on x86), P/E core counts, the compiled backends, the backend `auto` resolves to, and
  the version (#88). JSON always carries `backends` and `version`, plus `auto_backend` and `cpu`.
- **`dump-logits --model DIR --ids 1,2,3 --out FILE.npy [--all] [--hidden DIR]`** writes f32 logits as
  `[1, vocab]` or `[n, vocab]` in NumPy v1.0 format (#88). `--hidden DIR` additionally writes
  `hidden_00.npy` … for every layer, where layer 0 is the embedding output and the last layer the
  post-final-norm state (#88).
- **`ppl --model DIR (--file FILE | --ids 1,2,3) [--ctx 512 --stride 512] [--json]`** cuts
  non-overlapping windows advanced by `--stride`, treats the first token of each window as context
  only, and prints `exp(mean NLL)` with the natural log (#88, #99). The logits at window position `p`
  score token `p + 1`, so a 512-token window scores 511 positions (#99). `--json` prints
  `{"ppl": x, "n_scored": n}`; with `--quant int8` it also scores the f32 model sequentially and adds
  the teacher-forced `top1_vs_f32` percentage (#88). `Cli.PplScoresNextTokenFromGoldenLogits` checks the
  windowing against the committed goldens, and `Cli.PplInt8JsonHasTop1VsF32` covers the int8 JSON keys
  (#99, #101).
- **`run --model DIR (--prompt TEXT | --ids 1,2,3) [-n N] [--temp T] [--top-p P] [--seed S]
  [--print-ids]`** prefills and streams decoded UTF-8 to stdout, prints a newline at the end, and
  writes the exact summary line to stderr (#90). `--print-ids` makes stdout the comma-separated ids and
  suppresses decoded text (#90).
- **`chat --model DIR [--prompt TEXT]`** runs one ChatML turn with `--prompt` or an interactive session
  that keeps the KV cache across turns; `/exit` leaves (#94).
- **`bench --model DIR [--pp 128] [--tg 128] [--reps 5] [--json]`** warms up once, measures `--reps`
  prefill/decode repetitions, prints a short table or one JSON record, and excludes the first generated
  token from decode throughput (#95).

The exact stderr summary line, used by the Python harness, is
`[uinfer] prompt=%d tok (%.1f tok/s) gen=%d tok (%.1f tok/s) backend=%s quant=%s threads=%d` (#90).
`gen` counts every generated token including a sampled stop token (#90).

### Generation and chat (#90, #94)

The generation loop prefills the whole prompt at the current KV-cache boundary in one `forward` pass
(GEMM kernels), then feeds one token per decode step (#90). It stops after `-n` tokens or when a stop id
is sampled; a sampled stop token is part of the generated ids but is not handed to the text callback, so
`<|endoftext|>`/`<|im_end|>` never leak into stdout (#90). The max-sequence check reserves
`prompt + n - 1` positions up front, so a run that cannot fit fails before emitting anything (#90).
Prefill time covers one forward pass; decode time is the sum of the decode passes and excludes the pass
that produced the first token (#90). `Generate.StopsAtEos`, `Generate.MaxNewTokensCaps`,
`Generate.SummaryLineFormat` and `Determinism.SameOutputTwice` cover the loop (#90).

`uinfer chat` builds the Qwen2.5 ChatML prompt in C++ without Jinja: the default system message is
inserted when the first message is not a system message, and `add_generation_prompt` appends
`<|im_start|>assistant\n` (#94). A new user turn reuses the cached conversation and prefills only the
new turn plus the assistant prefix (`Chat.MultiTurnReusesKv`) (#94). A stop token that is `<|im_end|>`
is fed once as the first closing token, followed by the newline; an answer that hits the token limit
still has its last token put into the cache before the closing sequence (#94). `Chat.TemplateMatchesHF`
compares the C++ prompt ids with `apply_chat_template(..., add_generation_prompt=True)` for three
committed conversations (#94).

### Benchmark record (#95)

`uinfer bench --json` prints exactly one record with `schema: 1`, `engine: "uinfer"`, `variant`,
resolved `backend`, `threads`, `pp`, `tg`, `pp_tps` and `tg_tps` (median, min, max), `engine_version`
(the commit baked at configure time or `unknown`), `machine` (CPU brand, P/E cores, OS, compiler) and an
ISO-8601 UTC `timestamp` (#95). `python/tests/test_cli_bench_record.py` runs the binary on the tiny
fixture through the record validator (#95). The prompt is the deterministic in-vocabulary stream
`index % vocab`, so throughput does not depend on prompt content (#95). A warm-up repetition runs before
the measured ones, and even repetition counts take the mean of the two middle samples (#95).

The only benchmark-style throughput numbers measured in this epic come from the decode hot-path work and
were taken on the shared development Mac while other builds and CI jobs were running. They are
**indicative, not benchmark-grade**, and are not the Epic 03 gate (#96):

```
{"backend":"neon","variant":"int8","pp":128,"tg":128,"pp_tps":{"median":137.6324229954631},"tg_tps":{"median":57.149276015826665},"threads":4,...}
{"backend":"neon","variant":"f32","pp":128,"tg":128,"pp_tps":{"median":134.625297960361},"tg_tps":{"median":29.010255758839413},"threads":4,...}
int8/f32 decode ratio on this run: 1.97 (57.15 / 29.01)
```

### CI changes (#84, #89)

This section describes CI as it was during this epic, on one shared self-hosted Mac. It has since moved
to GitHub's hosted runners and runs on every push; `docs/epic-00-foundation.md` describes the current
setup.

CI ran once per pull request, when it was marked ready for review, and on manual dispatch; a push to an
open pull request started nothing (#84). Seven required checks keep their names: `build-test`,
`sanitizers`, `tsan`, `avx2-x86_64`, `linux-arm64`, `python`, `lint` (#84). A re-run after a fix was an
explicit `gh pr ready <N> --undo && gh pr ready <N>` (#84). The Linux arm64 container honours
`UINFER_CI_CPUS` and receives the build/test parallelism variables, so it respects the same one-core
budget as the macOS jobs (#84). Every C++ job uses a per-runner ccache directory and prints `ccache -s`;
timeouts are 60 minutes for `build-test`, 120 for `sanitizers`/`tsan` and 90 for
`avx2-x86_64`/`linux-arm64` (#89). The kernel suite fails on a null f32 entry or an unexpected null q8
entry instead of skipping, with the two documented accelerate q8 entries as the only permitted skips
(#89).

## Key decisions and reasoning

- **The loader streams tensor bytes instead of reading them through the mapping** (#102): macOS keeps
  file-backed pages resident while the f32 weights are built, which put the f32 peak at 2.97 GB. `pread`
  into a reusable 4 MiB block, converting each block straight into its destination, keeps at most one
  block resident and brought the f32 peak to 2.09 GB.
- **4 MiB blocks** (#102): a 272 MB embedding becomes 68 reads; 1 MiB blocks would double the syscall
  count for no measurable gain because the destination weights dominate the peak.
- **One reusable source and conversion buffer for the whole load** (#102): allocating blocks per matrix
  left retained pages that pushed the int8 peak from 0.62 GB to 0.82 GB.
- **Row-block int8 quantization is bit-identical to whole-matrix quantization** (#102): the scale is per
  output row and each row's codes depend only on that row, which `Qwen2.Int8LoadMatchesInMemoryQuantize`
  and a real-model code/scale comparison confirm.
- **Parity is measured through the binary, not through a Python binding** (#93): the same CLI the user
  runs produces the logits, perplexity and tokens, so a passing gate covers the shipped path. The
  harness never links the engine.
- **The int8 quality gate is measured on real text, not on the tiny fixture** (#93): the tiny test keeps
  top-1 agreement at 100%, but the gate that matters is the WikiText-2 ratio and teacher-forced top-1
  against the f32 engine run, which is what `INT8 PASS` reports.
- **The residual against PyTorch is treated as rounding, not chased with looser thresholds** (#93): the
  per-layer hidden table shows no jump, every backend is inside the `1e-3` logit gate with 100% top-1
  agreement, and neither a golden nor a threshold changed.
- **AVX2 parity is informational** (#93): Rosetta 2 executes AVX2 but emulates it slowly, so the AVX2
  check is a correctness signal only and its timings are never reported as performance.
- **One executable, subcommands, no shared global state** (#88): each command parses its own options and
  owns its model, so `ppl --quant int8 --json` can free the int8 model before loading the f32 one.
- **`dump-logits` builds the internal forward state** rather than calling `Qwen2Model::load` + `forward`
  (#88): the public forward does not expose the residual stream, and the internal path is the same
  `RunForward` code, so logits are identical (the golden test proves it).
- **int8 perplexity is scored sequentially** (#88): loading and scoring the int8 model first and the f32
  model second would otherwise hold two models at once. One window's `512 × vocab` logits are about
  311 MB, which fits the f32 memory target next to one model.
- **`ppl` gained `--ids`** (#99): the regression test must score the exact token sequence behind the
  committed golden logits, and decoding those ids to text does not re-encode to the same sequence. The
  flag is additive; `--file` remains the documented path for the WikiText-2 gate.
- **The golden-logits regression test recomputes perplexity in the test** (#99): it mirrors the CLI's
  windowing with target token `p + 1`, so a future shift fails the test by orders of magnitude instead
  of merely changing a number.
- **The summary line's decode throughput excludes the first generated token** (#90): that token comes
  from the prefill pass, so counting it as decode would mix the two phases. `gen` still counts it
  because it is a generated token.
- **Chat defaults to temperature 0.7 / top-p 0.8** (#94): the one-shot and interactive paths share one
  option set, and both remain overridable; greedy chat is one flag away.
- **The bench prompt is `index % vocab`** (#95): deterministic, valid for any vocabulary, and not
  dependent on tokenizer files.
- **CI was triggered at ready, not on every push** (#84): the runners were one shared core, and the
  ruleset requires the checks on the head commit, so a push after a run could not merge until the next
  ready cycle. Hosted runners removed the reason, and CI now runs on every push. The rejected
  alternative (run only at the end of an epic) would have removed required checks or let broken pull
  requests merge.
- **Static-library link order is declared at the library** (#89): `uinfer_kernels_neon` now declares its
  dependency on `uinfer_runtime`, so GNU ld sees the archive in the right order; macOS keeps the umbrella
  target.
- **Strict kernel coverage** (#89): a missing f32 kernel is a failure for every available backend; only
  accelerate's two documented null q8 entries may skip.
- **Header comments and references were corrected, not declarations** (#91): the frozen interfaces did
  not change, and self-contained wording replaced internal planning labels.

## Interfaces for future epics

- **CLI contract.** `uinfer run`, `chat`, `bench`, `dump-logits`, `ppl` and `info` with the options
  above, exit codes 0/2/1, the summary line and the JSON record are the stable interface used by the
  Python harness and by later phases (#88, #90, #94, #95, #99, #101).
- **Machine-readable outputs.** `dump-logits` writes `.npy` v1.0/2.0-compatible f32 files;
  `ppl --json` carries `ppl`, `n_scored` and (int8) `top1_vs_f32`; `bench --json` is one record per
  line with the documented schema (#88, #95). Future benchmarks can append these records without
  changing the engine.
- **Model loading.** `Qwen2Model::load(dir, LoadOptions)` accepts f32 or int8, any compiled backend and
  a thread count; `from_weights` remains the in-memory test path (#86, #87). The additive
  `SafetensorsFile::read_tensor_range`/`read_tensor_into` methods are the streaming API the loader uses
  now; future loaders can read a checkpoint without keeping the mapping resident (#100, #102).
- **Generation.** `Generate(model, cache, prompt, options, on_token)` prefills at the cache boundary,
  decodes, and reports ids and phase timings; `BuildChatPrompt`/`RunChatTurn` provide ChatML and
  multi-turn reuse (#90, #94). A future server or speculative decoder can build on these without
  changing the CLI.
- **Profiling.** `scripts/profile.sh <quant> <threads> [--model DIR] [--target bench|micro]` now runs a
  real bench workload and summarizes it through `trace_top.py` (#101).
- **Parity.** `uinfer-parity --check logits,greedy,ppl,int8` talks to the engine only through the CLI,
  so a later backend or quantization mode is validated by the same command (#93).

## Deviations from the plan

- **The loader streams tensor data instead of converting from the whole-file mapping** (#102): the
  original design mapped the checkpoint and converted every tensor from it. Keeping the mapping
  resident made the f32 peak 2.97 GB, so the data path now uses `pread` blocks while the loader still
  takes an open `SafetensorsFile` and the `Weights` layout and validation are unchanged.
- **`ppl` accepts `--ids` in addition to `--file`** (#99): the requirement documents `--file`, but the
  golden-logits regression needs an exact token sequence. The flag is additive and documented in
  `--help`.
- **`dump-logits` uses `src/model/qwen2_internal.h`** (#88): the public header has no hidden-state
  output and is frozen, so the residual-stream dump uses the internal forward state; only the CLI is
  affected.
- **One `gemm_f32` for f32 `all_logits`** (#93): the earlier per-position GEMV loop streamed the
  embedding once per token, which made the 512-token perplexity run impractical; the math is unchanged
  and logits parity still passes.
- **CI's `push` trigger and the `main` backstop were removed** (#84) while CI ran on one shared Mac.
  Both are back now that it runs on hosted runners.
- **The profiling script gained a required model argument** (#101): the CLI requires `--model`, so the
  old command recorded a process that exited during argument parsing instead of a workload.
- **Tests for the int8 CLI live in `tests/contract/cli_test.cpp`** (#101): the contract suite already
  owns the binary, so no new CMake target was added.

## Known limitations and deferred items

- **No benchmark-grade numbers in this epic.** The benchmark record exists and is validated (#95), but
  every number quoted in this document was measured on the shared development Mac while other builds,
  tests and CI jobs were running. They are indications, not Epic 03 results.
- **README, release workflow, idle-machine benchmarks and gates are Epic 03.** This epic ships the
  binary and the record, not the published table.
- **Required CI never loads the real model and never runs benchmarks** (#84): the parity workflow is
  separate, nightly and by hand, and every real-model number in this document comes from a dedicated
  run with the model downloaded, not from CI.
- **`--quant int8 --backend accelerate` is unsupported by design** (#87): Accelerate has no q8 entries,
  and the loader rejects the combination.
- **`uinfer chat` is line-based** (#94): each stdin line is one user turn; there is no streaming prompt
  editor or history editing.
- **The demo tape is committed but the GIF is not rendered** (#95): rendering belongs to the
  documentation/benchmark pass.
- **`ppl` scores windows independently** (#99): each window starts with a fresh KV cache and no context
  from earlier windows, matching the Hugging Face reference and the requirement; a sliding-window
  variant would need a different reference.
- **The parity harness needs the real model and PyTorch** (#93): it is not part of required CI, and only
  one real-model process runs at a time.
- **`include/uinfer/model.h` still describes the int8 load as one tensor at a time** (#102): the frozen
  header's wording is a safe upper bound, but the implementation now uses row blocks. The header owner
  may refresh the sentence.
- **`docs/architecture.md` lists `open/find/names/metadata` for the safetensors loader** (#102): the
  additive `read_tensor_range`/`read_tensor_into` methods are documented in the header but not in that
  module table.
- **Profile captures require Instruments permission** (#101): when `xctrace` is unavailable or denied,
  the script falls back to `sample`, and both outputs land in the gitignored `profiles/`.
