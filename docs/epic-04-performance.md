# Epic 04 — Performance

## Goal

Epics 01 and 02 gave a correct engine with one int8 format and straightforward kernels. This epic makes it
faster without losing the two properties everything else rests on: every kernel is checked against a scalar
reference, and the number of threads never changes a result.

It works on four things: longer prompts (a tiled f32 GEMM), decoding (weight formats that read fewer bytes
or do less arithmetic per weight), all the cores of a chip (a shared chunk queue), and load time (a file in
the kernels' own format). It also adds the measurements that show how close decoding gets to the memory limit.

| PR | Delivered |
|---|---|
| #107 | Declarations for nine weight formats, ten kernel entries, the `.uinfer` file and the thread pool options |
| #110 | Results table with the int8 decode speed as a percent of llama.cpp, and a stricter `uinfer-report --check` |
| #111 | Placeholders for the new functions, so that everything could be built against them |
| #112 | Tiled f32 GEMM for NEON |
| #113 | Efficiency-core workers, `Schedule::Dynamic`, `--threads-e` and `--schedule` |
| #114 | Every format name on the command line, `.uinfer` files as `--model`, `uinfer convert`, `load_ms` in `uinfer bench` |
| #116 | int8 weights with one scale per 32, 64 or 128 columns |
| #117, #132 | Scalar reference for the ten kernel entries, and the shared tests for every backend |
| #118 | NEON int8 dot product, grouped int8, bf16 and fused norm kernels |
| #120 | Experimental f32 GEMM on the SME matrix unit, off by default |
| #122 | Memory bandwidth test and one microbenchmark row per kernel entry |
| #123 | AVX2 versions of the ten kernel entries |
| #125 | Reader and writer for `.uinfer` files |
| #127 | Quality checks and speed gates for the new formats, and the bandwidth report |
| #128 | Packed, cache-blocked f32 GEMM for AVX2 |
| #140 | The model runs every weight format |
| #142 | Tests that run every NEON code path by name |
| #144 | `uinfer convert` replaces nothing but `.uinfer` files |
| #145 | NEON packs the tokens once under the dynamic schedule |
| #146 | int4 kernels for NEON, and int8 decoding without widening the weights |
| #150 | Matrices that read the same input are multiplied at once |

## How it works

### One contract first (#107)

`kernels.h` describes each new `KernelTable` entry completely before any of them existed: the formula, the
order of additions, the rounding, what is an error, and how far a backend may differ from the reference.
The entries start as null, and a caller that needs a missing one gets an error instead of a slow fallback.

| Entry | Weights | Activations |
|---|---|---|
| `gemv_q8_dot`, `gemm_q8_dot` | int8, one scale per row | int8 |
| `gemv_q8g`, `gemm_q8g` | int8, one scale per group | f32 |
| `gemv_bf16`, `gemm_bf16` | bf16 | f32, or rounded to bf16 for BFDOT and BFMMLA |
| `gemv_q4`, `gemm_q4` | int4, one f16 scale per group | f32 |
| `quantize_act_q8` | none | f32 to int8, one scale per vector |
| `rmsnorm_quant_q8` | norm weights | RMSNorm and `quantize_act_q8` in one step |

### Every format through the model (#140)

`src/model/weight_matrix.h` wraps each matrix in one type that knows its format, so the forward pass is written
once.

The query, key and value projections read the same input, and so do the MLP's gate and up projections. When the
model is loaded, each of these groups is stacked into one matrix, for every format (#150). The threads are then
woken once per group, and with `int8-dot` the input is quantized once, by `rmsnorm_quant_q8` in the same step
as the RMSNorm before it. The rows are moved, not copied, so this needs no second copy of the weights.

| `--quant` | Weights | From |
|---|---|---|
| `f32` | f32 | model folder |
| `int8` | int8, one scale per row | model folder |
| `int8-dot` | as `int8`, activations also int8 | model folder |
| `int8-g32`, `int8-g64`, `int8-g128` | int8, one scale per group | model folder |
| `bf16` | bf16 | model folder |
| `int4-rtn` | int4 by plain rounding, embedding int8 | model folder |
| `int4` | int4 with error correction | `.uinfer` file from `uinfer-gptq` |

All of them can be converted to a `.uinfer` file first, except `int4`, which already is one. The loader converts
one block of rows at a time, so it never holds a second copy of a matrix. A weight that is NaN or infinite is
an error in the integer formats, and a backend without the kernels for a format says so by name.

### int8 weights with int8 activations

`quantize_act_q8` divides a vector by `max|x| / 127` and rounds half away from zero. Every backend returns
the same bits, which rules out multiplying by the reciprocal. The products are then summed exactly in int32,
and only the last step (scale and bias) is floating point. So the sum itself has no tolerance: the tests
compare it bit for bit. A row may have at most 133,144 columns, the most for which `cols * 127 * 127` fits
in an int32; more is an error.

`rmsnorm_quant_q8` joins the RMSNorm before a projection with the quantization, so the f32 values in between
are never stored.

On AVX2, `_mm256_maddubs_epi16` needs one unsigned side and saturates at 16 bits. The kernel moves the sign
of the weight to the activation and widens every pair sum to int32 at once, so nothing saturates (#123).

On NEON the kernel uses SMMLA, SDOT or plain Armv8.0 code, chosen by a CPU check at run time. All three give
the same integer sum (#118).

### Grouped int8 (#116)

One scale per row lets a single large weight cost the whole row its precision. With `group` 32, 64 or 128,
each run of that many columns has its own scale, stored row by row next to each other. `group` 0 keeps one
scale per row and gives the same bytes as before.

### The tiled f32 GEMM (#112, #128)

While a prompt is processed, every weight is used once per token. The simple loop reads the tokens' inputs
again for each weight row, so it slows down when they no longer fit in the first cache. Both SIMD backends
now copy ("pack") their inputs into small panels and work through them tile by tile.

On NEON a tile is 8 tokens by 12 weight rows. Its 24 running sums, three weight vectors and two token vectors
use 29 of the 32 registers, and 24 independent sums keep four multiply-add units busy. Tokens and weights are
both packed, in blocks of 512 columns and 128 tokens. It is used from 8 tokens on. Under `Schedule::Dynamic`
the packed tokens are shared by all chunks, because up to four chunks per thread would otherwise pack the same
tokens again; under the static schedule each chunk still packs its own (#145).

On AVX2 `avx2_gemm_f32.cpp` copies the tokens once into panels of 16 and works through them with a kernel of 6 rows
by 16 tokens: 12 running sums, two registers of tokens and one broadcast weight, 15 of the 16 registers.
The weights are read in place, because each one is used only once per token and packing them would cost more
than it saves. Blocks of 256 columns and 48 rows keep the working set in the caches.

It is used from 16 tokens and 128 rows on; smaller products keep the old loop. The panels sit in a buffer
that the calling thread keeps, so nothing is allocated after the first call of a size.

### Decoding on NEON without widening the weights (#146)

A single token needs each weight once, so the cost per weight counts. Turning int8 weights into f32 takes 14
instructions for 16 weights. Instead, `neon_split_gemv.h` writes the activations as a 30-bit fixed-point
number, split into four int8 digits. SDOT multiplies each digit with the stored weights, 4 instructions for
16 weights. The digit sums are exact; only the last few f32 operations of a row round.

The same digits serve int8, grouped int8 and int4, for one token and for a few at once (up to 32 with int8,
16 with int4). A token gets the same bits whether it runs alone or beside others. Longer prompts go through
the f32 tiles. The kernel widens the weights as before when the CPU has no SDOT, a row has more than 8,192
columns, or `x` is not finite or has one element that dwarfs the rest.

Each chunk of a single-token product covers at least 131,072 weights, because waking a thread takes longer
than a smaller product.

### Experimental SME kernel (#120)

`-DUINFER_SME=ON` adds a backend `sme` with an f32 GEMM on the matrix unit, for prompts. Its results equal
those of the tiled NEON GEMM bit for bit. Its other f32 and int8 entries call the NEON kernels. No CI job
builds it, so it was tested only on an M5.

### Threads (#113)

By default `parallel_for` still gives each thread one fixed share. With mixed cores that makes the fast ones
wait for the slow ones, so `Schedule::Dynamic` cuts the range into up to four chunks per thread, and a
thread that finishes early takes the next one. The cuts depend only on the range and the pool, never on
timing; only which thread runs a chunk varies.

The job number, the next chunk and the number of chunks share one atomic word. A thread that wakes up late
therefore cannot take a chunk from the call that came after its own.

`--threads-e N` adds workers at the utility scheduling class. macOS has no way to pin a thread to a core,
but it prefers efficiency cores for that class. On Linux they are ordinary threads. `--threads-e` turns on
the queue unless `--schedule static` is given.

### The `.uinfer` file (#125)

A `.uinfer` file holds the weights exactly as the kernels read them: the bytes `UINF`, a version, a JSON
header with the model configuration and a tensor table, then blocks aligned to 64 bytes. `format.h`
describes it byte by byte.

The reader checks the version, every shape, offset and size, and that no blocks overlap, before it reads any
of them. A damaged file gives an error that names the problem. The writer uses a temporary name and renames
at the end, so a failed write leaves the old file as it was.

`uinfer convert --model DIR --quant Q --out FILE` makes such a file, and every command takes it as `--model`
(#114). The file says which format it holds, and asking for another one is an error. It has no tokenizer;
`run`, `chat` and `ppl` look for `tokenizer.json` next to it or in `--tokenizer DIR`. `convert` refuses to
replace an existing file that is not a `.uinfer` file, so it cannot destroy the model it reads (#144).

### Measuring against the memory limit (#122, #127)

Decoding one token reads every weight once, so memory bandwidth is a ceiling that no kernel can pass.
`uinfer_micro_bench --benchmark_filter=bandwidth` measures it with 1 thread, 4 threads, all performance
cores and all cores, and checks the sum of what it read, so the compiler cannot drop the loop.
`bench/roofline.py` divides the weight bytes a configuration reads per second by that ceiling.

It takes the fastest pass as the ceiling, not the average. On a busy machine the average comes out far too
low, which would make the share look better than it is.

## How it is checked

- **The reference and the tests were written separately** from the same comments in `kernels.h`. `ref` is
  compared with sums in double precision and with NumPy goldens, because comparing it with itself proves
  nothing. Eleven deliberate mistakes in it were each caught by at least one shared test and one golden (#117).
- **Every backend runs the same tests**, `CompiledBackends/QuantKernels.*`. An entry that a backend does not
  have is reported as skipped. The shapes combine wide rows with many tokens, which tiled kernels treat
  separately (#132).
- **Every NEON path runs by name,** `NeonPaths.*`. A CPU picks only its best path, so a mistake in the others
  would show up only on an older machine (#142).
- **Every format runs through the tiny model,** `WeightFormats.*`: against an f32 model with the same rounded
  weights, with one and four threads, and token by token against the whole prompt. The last two must give
  the same bits (#140). `Fused.*` compares the stacked matrices with separate ones (#150).
- **Thread pool tests force the order** instead of waiting for it: `ThreadPool.FreeThreadTakesTheRemainingChunks`
  and `ThreadPool.SlowWorkerIsWaitedForAndHoldsOnlyOneChunk` (#113).
- **`Convert.RoundTripBitExact`** covers every kind of tensor in a `.uinfer` file, and damaged files are
  tried on purpose (#125).
- **Quality on the real model** goes through `uinfer-parity --check int8-dot,bf16`, and **speed** through
  `uinfer-bench --phase 2 --check-gates`. A gate without data fails (#127).

| Limit in `thresholds.py` | Value |
|---|---|
| `INT8DOT_PPL_RATIO`: int8-dot perplexity against f32 | at most 1.04 |
| `BF16_MAX_ABS`: bf16 logits against PyTorch fp32 | at most 0.05 |
| `BF16_TOP1_PCT`: bf16 top-1 agreement | at least 99% |
| `PP128_F32_SPEEDUP_MIN`: f32 prompt processing against the first version | at least 1.5 |
| `ROOFLINE_FRACTION_INT8_T4`: int8 decoding, share of read bandwidth, 4 threads | at least 0.60 |
| `GATE2_INT8_VS_LLAMACPP_Q8_PCT`: int8 decoding against llama.cpp Q8_0 | at least 70% |

## Decisions

- **On Apple CPUs, bf16 prompts are widened to f32** and go through the tiled f32 kernel, although the CPU has
  BFMMLA. Widening is exact, and it was faster on the M5 it was tried on. Other ARM CPUs use BFMMLA where
  they have it (#118).
- **The number of threads never changes a result.** Integer sums are exact, and every f32 output is one fixed
  chain of additions, so tiles, blocks and chunks can be cut anywhere. This is stricter than speed needs, but
  a wrong result can then always be reproduced.
- **Weights are packed only block by block, inside the kernel, or not at all.** The model keeps one copy of
  them, in the format the loader produces.
- **Kernels are chosen by shape only,** never by a measurement at run time, for the same reason.
- **Conversion from f16 is portable integer code** on AVX2, because Rosetta 2 does not translate F16C.
- **The dynamic queue is off by default.** Equal cores gain nothing from it, and the fixed split is simpler
  to reason about.
- **Benchmarks keep a copy of the old loops** (`gemm_f32/<backend>_baseline`), so old and new are measured in
  the same run. Two runs on different days don't show a small change reliably.

## Results

**Speed has not been measured on an idle machine yet**, so this record has no speed numbers, and none of the
speed limits above has been checked. They will be added from `bench/results/`.

**The quality limits hold on the real model.** On Qwen2.5-0.5B, with reference logits from `golden_logits.py`
(Epic 2 shows how to make them):

```
uv run --project python uinfer-parity --model ~/.cache/uinfer-models/Qwen2.5-0.5B \
    --engine build/release/bin/uinfer --backends neon,ref --check int8-dot,bf16
```

| Check | Result (NEON) | Limit |
|---|---|---|
| int8-dot perplexity against f32 | 21.0176 / 20.2888 = 1.0359 | at most 1.04 |
| bf16, largest difference of a logit from PyTorch fp32 | 0.000190735 | at most 0.05 |
| bf16, top-1 agreement | 100% | at least 99% |

int8-dot is close to its limit: rounding the activations as well costs more than int8 weights alone (1.0028).

Peak memory of a short `uinfer run` with Qwen2.5-0.5B and 4 threads, measured for #140, before the matrices
were stacked:

| Format | Peak |
|---|---|
| `f32` | 2.044 GB |
| `bf16` | 1.062 GB |
| `int8` | 0.568 GB |
| `int4-rtn` | 0.394 GB |
| `int4` | 0.389 GB |

`f32`, `int8`, `bf16` and `int4` chose the same first 4 tokens there; `int4-rtn` differed from the third on.

## Known limits

- Efficiency cores are a preference, not a guarantee: macOS decides where a thread runs.
- With the OpenMP build, the scheduling class of the extra threads is left alone.
- The `sme` backend is experimental: no CI job builds or tests it.
- The AVX2 kernels don't use F16C, AVX-512 or VNNI, even where the processor has them.
