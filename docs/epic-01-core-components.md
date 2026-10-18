# Epic 01 — Core components

## Goal

Epic 01 implements every μInfer component that does not depend on any other, so that Epic 02 only
has to wire them together behind the CLI. By the end of the epic the engine can memory-map and
validate a safetensors checkpoint, parse `config.json`, convert BF16 exactly and read/write NumPy
files; quantize weights to symmetric int8 with per-output-row scales; encode and decode text
byte-exactly with its own byte-level BPE; produce exact tiny-model logits through the scalar
reference kernels and the `Qwen2Model::forward` pass; and run the same kernels on NEON, Apple
Accelerate and AVX2 behind one function-pointer table. A Python harness independently produces the
real-model fp32 references and exercises the engine only through the CLI contract that Epic 02's
binary will implement.

| Issue | PR | Merge | Delivered |
|---|---|---|---|
| #17 hermetic contracts | #44 | `173b61f` | Per-run temp directory in the CLI contract test, retired stub assertions, per-job `TMPDIR` |
| #18 safetensors + BF16 | #45 | `2675bc3` | Read-only mmap loader with zero-copy views and strict validation; exact BF16 shift pinned on all 65,536 patterns |
| #19 config + npy | #52 | `cfb07d6` | `ModelConfig::from_json`; NumPy v1.0 writer and v1.0/v2.0 reader; pinned real config fixture |
| #20 int8 quantization | #56 | `9d7290f` | Symmetric per-output-row int8 quantization with a bit-exact NumPy reference |
| #21 tiny fixture I/O | #65 | `c6c4529` | Safetensors ↔ config-derived shapes ↔ per-tensor `.npy` cross-check |
| #22 tokenizer encode | #54 | `9b12b2a` | Token-exact Qwen2 BPE encode, golden and fuzz corpora (8,818 strings) |
| #23 tokenizer decode | #58 | `56027a0` | Lossy `decode` and the streaming UTF-8 `StreamDecoder` |
| #24 tokenizer edge cases | #62 | `c3f8d32` | Named classic-bug cases, extra fuzz harness, WikiText-2 excerpt timing check |
| #25 ref kernels | #46 | `8918dab` | 143 committed NumPy f64 goldens validating the scalar oracle; two stricter tiny thresholds |
| #26 RoPE + KV cache | #49 | `b220bcf` | Internal `RopeTable` and the f32 `KVCache` |
| #27 tiny forward pass | #55 | `ab1166f` | f32 `Qwen2Model::forward` with causal prefill/decode and classic-bug tests |
| #28 NEON f32 | #47 | `e735e38` | Seven NEON f32 kernels and the backend-parameterized kernel suite |
| #29 NEON GEMM | #50 | `09a7825` | NEON prefill GEMM; the backend becomes selectable |
| #30 NEON int8 | #64 | `43d5da1` | NEON q8 GEMV/GEMM and the parameterized `Int8` suite |
| #31 Accelerate | #69 | `fb897fd` | Complete f32 Accelerate table; q8 entries are the int8 rejection point |
| #32 CpuInfo | #48 | `0ea5e93` | CPUID/XCR0-based feature detection and core counts |
| #33 AVX2 f32 | #68 | `d7492c4` | AVX2+FMA f32 kernels incl. a vectorized `exp` |
| #34 AVX2 int8 | #70 | `b1dbc4b` | AVX2 q8 GEMV/GEMM; the AVX2 table is complete |
| #35 ThreadPool | #51 | `d0f672e` | Persistent `std::thread` pool with a static partition; optional OpenMP path |
| #36 Sampler | #57 | `0fed99e` | Greedy/temperature/top-p sampling over the project RNG |
| #37 microbenchmarks | #61 | `0a8140d` | Google Benchmark GEMV/GEMM matrix across backend × precision × threads |
| #38 profiling | #67 | `e2dc3ac` | `scripts/profile.sh` with xctrace and `sample` fallback; trace summarizer |
| #39 HF references | #53 | `4f47c10` | PyTorch fp32 real-model logits/hidden goldens and the HF perplexity reference |
| #40 parity harness | #63 | `92bced0` | `uinfer-parity` against the documented CLI contract, with a fake engine |
| #41 bench + report | #66 | `4e39f58` | `uinfer-bench` suites and the README/report renderer with a staleness check |
| #42 llama.cpp baseline | #59 | `d35ba25` | Pinned CPU-only llama.cpp build, GGUF conversion and JSON parser |

Final state on merged `main` (`b1dbc4b`), measured in a checkout of this Mac: `ctest --preset
release` 186/186, `asan` 186/186, `tsan` 186/186, `x86_64-rosetta` 191/191 (the x86_64 binaries run
under Rosetta 2), `pytest python/tests -q` 135 passed, clang-format clean, thresholds and both
fixture generators up to date, `check_no_foreign_kernels.sh` OK for the release archive and the
sources.

## How it works

### Weights I/O: safetensors, BF16, config, NumPy (#45, #52)

`SafetensorsFile::open` opens the file read-only and `mmap`s it (`PROT_READ | MAP_PRIVATE`); the
`Impl` destructor unmaps and closes. It decodes the 8-byte little-endian u64 header length
byte-wise, parses the JSON header with nlohmann/json, and exposes zero-copy `TensorView`s for
`F32`, `F16`, `BF16` and `I8`. `data_offsets` are interpreted relative to the first byte after the
header. Validation rejects, with the tensor or field named in the message: headers over 100 MB or
past EOF, malformed JSON, non-object entries, unknown dtypes, negative or fractional fields,
checked-64-bit shape-product overflow, `END-BEGIN != prod(shape) * dtype_size`, data past EOF,
holes between tensors or before the first, and overlapping ranges. `names()` is sorted and `find()`
returns stable pointers into a heap-owned map, so views survive a move of the loader. The
corruption fixtures are hand-serialized so each file violates exactly one rule; the good file comes
from the Python `safetensors` library and carries a single `__metadata__` entry (the Rust
serializer emits metadata keys in non-reproducible hash order) (#45).

`bf16_to_f32` is the exact `uint32(bits) << 16` bit shift; `Bf16.ConversionIsBitShiftNotRounding`
feeds all 65,536 patterns and compares every result bitwise against both a scalar reference and the
NumPy table `bf16_all.npy`, NaNs included (#45).

`ModelConfig::from_json` requires the ten Qwen2 keys, names a missing key, rejects non-positive or
mistyped values, derives `head_dim = hidden_size / num_attention_heads` with exact division,
requires `num_attention_heads % num_key_value_heads == 0`, and rejects `use_sliding_window: true`
and `use_mrope: true` (#52). The pinned Qwen2.5-0.5B `config.json`
(sha256 `479dcf0c…484b`) and its Apache-2.0 `LICENSE` are committed under
`tests/fixtures/qwen2.5-0.5b-config/`; `Config.Qwen25_05B` asserts hidden 896, intermediate 4864,
24 layers, 14 heads, 2 KV heads, head_dim 64, n_kv_groups 7, eps 1e-6, theta 1e6, vocab 151936,
tied embeddings and max_pos 32768, and the derived `head_dim = 64` / `n_kv_groups = 7` required by
FR-1.3 (#52).

`write_npy_f32` emits NumPy format v1.0 (`<f4`, C order, data starting on a 64-byte boundary,
newline-terminated); `read_npy_f32` reads v1.0 and v2.0, only little-endian `<f4` C order, 1 to 4
dimensions, and rejects `f8`, `>f4`, Fortran order, bad magic/version and data sections that are
truncated or longer than the shape (#52). A committed C++-written file (`cpp_written_f32.npy`) is
loaded by `numpy.load` in the Python tests and pinned byte-for-byte by
`Npy.CppWrittenFixtureMatchesWriter`, so both languages are known to agree on the format (#52).
`Npy.ReadsTinyGoldenLogits` reads the tiny model's `[280, 512]` golden logits (#52), and
`Safetensors.TinyFixtureMatchesNpy` proves the loader sees the tiny checkpoint exactly as PyTorch
did: for all 26 tensors it derives names and shapes from `config.json` (no `lm_head.weight`; the
fixture is tied), converts BF16 → F32 and compares bit-exactly against the per-tensor `.npy`
copies; the parameter count is checked against the config-derived sum and the fixture's 107072
total (#65).

### int8 quantization (#56)

`quantize_rows_q8` computes `scale[r] = max_j |W[r,j]| / 127` and
`q[r,j] = round_half_away_from_zero(W[r,j] / scale[r])`, clamped to `[-127, 127]`, using the
division form exactly as specified rather than multiplication by a reciprocal, so the NumPy
reference matches bit-for-bit. An all-zero row keeps scale 0 and codes 0; `group != 0` throws an
error naming Phase 2; negative `rows`/`cols` throw. The committed fixtures are a 7×8 matrix
covering rows 10^4 apart in magnitude, exact .5 ratios (a row whose max is `127 * 2^-8`, making the
scale a power of two), an all-zero row, negative extremes and values that quantize to zero, plus a
deterministic PCG64(1234) 200×37 matrix; each ships the f32 input, the int8 codes and the f32
scales, regenerated byte-identically by `--check`. `Int8.MatchesNumpyReference` compares codes
elementwise and scales bitwise on both fixtures. `Int8.PerOutputChannelScaleOrientation` keeps
both 10^4-apart rows under `INT8_ROW_REL_ERR` with per-row scales and shows that a per-column
implementation provided in the test exceeds the same 1% gate on the small row.
`Int8.RoundTripError` checks `|dequant − W| ≤ scale/2` plus one f32 ulp of the product (at exact
ties the f32 division can land on the tie and the product rounds one ulp over the mathematical
bound). Quantizing a 151936×896 matrix takes 0.15–0.28 s of process CPU time (the test gates on CPU
time because wall time on a shared machine swings to 2.8 s while several builds and tests compete
for cores; the printed wall time was 1.0 s in quieter runs) (#56).

### Tokenizer (#54, #58, #62)

Encoding normalizes the input to NFC with utf8proc, applies the fixed GPT-2 byte-to-unicode map,
splits on added tokens with longest-match semantics, runs the hand-written leftmost-first Qwen2
pre-tokenizer regex, then BPE by merge rank with a mutex-guarded per-word cache, so `encode` is
const and thread-safe. The loader accepts only the exact Qwen2 tokenizer shape (BPE, no unk token,
empty continuing prefix / end-of-word suffix, no byte fallback, zero dropout) and errors naming
the offending section otherwise. `golden.jsonl` holds 3,818 reference strings (hand-written edge
cases for all cases of contractions, digit runs including Arabic-Indic/Devanagari/fullwidth, `\r\n`
runs, combining marks, NFC/NFD and Hangul pairs, emoji with ZWJ/skin-tone/flags, CJK, all 22 added
tokens embedded, plus multi-lingual sentences and WikiText-2 lines) and `fuzz.jsonl` 5,000 seeded
fuzz strings; all 8,818 reference id sequences from `tokenizers==0.23.3` are matched exactly, and
the byte table covers all 256 bytes (#54). `decode` inverts the byte table and replaces invalid or
incomplete UTF-8 units with U+FFFD, so
`concat(push…) + flush() == decode(all ids)` holds for every corpus string; `StreamDecoder::push`
returns every complete UTF-8 unit and holds back a trailing 1–3-byte prefix, `flush()` finalizes
and resets, and unknown token ids throw (#58). Named cases assert, among others, `2026` → 4 tokens,
`3.14159` → 7, case-insensitive contractions (`DON'T`, `We'Ll`, …), NFC canonical reordering, and
`ids_special` vs `ids_plain` for every added token; the 8,193-token WikiText-2 excerpt encodes in
7.32 ms (printed, not asserted; the release budget is 200 ms) (#62).

### Reference kernels (#46)

The scalar `ref` table implemented in Epic 0 is validated against 143 committed NumPy f64 goldens
(~636 KB) covering GEMV, GEMM, q8 GEMV/GEMM (dequantized reference), RMSNorm (normal, magnitude
1e4, all-zero, n = 1), softmax (normal, large-magnitude, uniform), SiLU·mul, dot, axpy and RoPE at
positions {0, 1, 17, 4095} for head_dim 64 and theta 1e6, with shapes including K = 1 and sizes
that are not multiples of 16. Tolerance is the scale-aware
`|a − b| ≤ KERNEL_REL_TOL * max(1, Σ|w_k x_k|)`. GEMV/GEMM output is bit-identical across 1, 2 and
4 threads, and the two tiny-model thresholds `TINY_LOGITS_MAX_ABS = 1e-4` and
`TINY_HIDDEN_MAX_ABS = 1e-4` were added for the tiny-model parity tests, stricter than the
real-model FR-1.18 tolerance (#46).

### Model: RoPE table, KV cache, forward pass (#49, #55)

The internal `RopeTable(max_pos, head_dim, theta)` precomputes f32 `cos`/`sin [max_pos][head_dim/2]`
rows from double-precision angles `pos * theta^(−2i/head_dim)`, rounded once (the real model's
32768×32 table is ~8 MB). The f32 `KVCache` allocates `[n_layers][n_kv_heads][max_seq][head_dim]`
once, supports `set_size` in `[0, max_seq]` and `truncate` in `[0, size()]` that never grows, and
`clear() = truncate(0)`; `max_seq < 1` is rejected (#49).

`Qwen2Model::forward` implements the Phase 1 data flow: prefill (`n > 1`) uses the GEMM kernels,
single-token decode uses GEMV; q/k/v biases are added before RoPE; RoPE uses the non-interleaved
rotate_half convention at each token's own position; K/V are written at `pos0 + i` before attention
reads them; attention is causal over `[0, pos0 + i]` with scale `1/√head_dim` and a stable softmax;
query head `h` reads KV head `h / n_kv_groups()`; the final RMSNorm precedes the tied LM head. On
the tiny fixture the measured deltas are: logits max |Δ| = 1.431e-06 and hidden max |Δ| = 1.669e-06
(both against the 1e-4 tiny thresholds), causal prefill 0.0, incremental decode 0.0, tied LM head
0.0; the GQA mismatch test measures `h % n_kv_heads` differing by 3.646e+00, and zeroing the
deliberately large q/k/v biases moves logits by 3.862e+00, so both classic bugs are actually
caught (#55). Hidden-state capture lives in an internal `detail::` header and mirrors the HF
layout `[embed, after each layer except the last, post-final-norm]` (#55).

### Kernel backends (#47, #50, #64, #68, #69, #70)

All backends share the same frozen `KernelTable` and the row-major `[out, in]` weight layout
(D-ARCH-2); GEMV and GEMM partition output rows with grain 16 through the `ThreadPool`, and every
backend keeps a fixed accumulation order so results are bit-identical for 1 and 4 threads
(asserted with `memcmp` in the parameterized suites) (#47).

NEON (`arm_neon.h`): GEMV with four `float32x4_t` accumulators and `vfmaq_f32`; prefill GEMM with
four-token register blocking and 16 accumulators; RMSNorm and softmax reductions in double; RoPE,
SiLU·mul, dot and axpy vectorized with scalar tails for remainders including K = 1. In an isolated
200-repetition 896×4864 GEMV measurement on the shared machine the kernel was 4.3× faster than ref
at one thread (34,670 vs 148,206 µs/rep) and 11.0× at four threads (8,129 vs 89,580 µs/rep); the
phase-0 serial pool was still in place, and absolute bandwidth was limited by concurrent load
(#47). The q8 path widens eight int8 weights per load to f32, applies the per-row scale once per
output element, and shares the GEMM token blocking; against the dequantize-then-f32 reference a
4864×896 q8 GEMV used 4.4 MB of weight bytes versus 17.4 MB for f32 and was 1.2× faster in the best
of three runs on a cache-resident shape (#64).

AVX2+FMA implements the same structure with 8-lane accumulators over 32-element blocks; `dot` and
`gemm_f32` use four accumulators, RMSNorm accumulates the mean of squares in f64, and softmax uses
a vectorized `exp` (exact `2^n` scaling plus a degree-7 polynomial, about 2 ulp against `std::exp`).
`gemv_q8`/`gemm_q8` widen via `_mm256_cvtepi8_epi32 → _mm256_cvtepi32_ps`, apply the scale once per
output row, and reject `group != 0` before partitioning. The backend is compiled with
`-mavx2 -mfma` and no `-mf16c` (D-ROSETTA-1/2) (#68, #70).

Accelerate provides the f32 baseline only: `cblas_sgemv`/`cblas_sgemm` (`CblasNoTrans`/`CblasTrans`,
so no transposed weight materialization), vDSP/vForce for the elementwise kernels, with the two
contract-mandated double reductions kept scalar because vDSP's reductions are f32-only. Every entry
ignores the pool argument and documents that Accelerate manages its own BLAS threading; the q8
entries stay null and are the kernel-table rejection point for `--quant int8 --backend accelerate`
(#69).

`kernels_for()` returns `nullptr` for a backend that is not compiled in, incomplete on f32, or not
supported by the CPU; `resolve_auto()` prefers neon, then avx2, then ref (#47, #50, #69).

### Runtime: CpuInfo, ThreadPool, Sampler (#48, #51, #57)

`CpuInfo::get()` is a function-local static (thread-safe, verified by racing it from 8 threads). On
arm64 it reports `neon` always and dotprod/i8mm/bf16/sme from `sysctl hw.optional.arm.FEAT_*` /
`getauxval`. On x86_64 it uses CPUID only, after confirming OSXSAVE and XCR0 XMM+YMM state; under
Rosetta 2 those features are true only with `ROSETTA_ADVERTISE_AVX=1`, as the CI preset sets. The
probe on this machine reports `arm64: neon=1 dotprod=1 i8mm=1 bf16=1 sme=1`, and under the Rosetta
preset `avx2=1 fma=1 f16c=1` (#48).

`ThreadPool(n)` keeps `n − 1` workers that spin briefly (1,024 yield/pause hints) and then park on a
condition variable; the caller runs chunk 0; a monotonic generation counter publishes work and no
allocation happens per call. The static partition depends only on `(begin, end, grain, size())`,
nested calls run serially, and a worker takes its chunk and callback copy in one locked section (a
lifetime bug a 20× stress run exposed and the fix removed). An empty `parallel_for` costs about
17 µs per call at four threads on the loaded development machine (1-chunk serial path ~0.011 µs);
that is the per-token threading floor while the benchmarks that use it are not part of Epic 01.
`UINFER_OPENMP=ON` swaps in a static-scheduled OpenMP loop behind the same interface (#51).

`Sampler::sample` is greedy for `temperature <= 0` (argmax, ties to the lowest id, no randomness
consumed); otherwise temperature scaling, a stable double softmax, top-p selection by a heap-based
partial sort with lowest-id tie-break and the crossing token included, then one `Rng::next_double`
draw by inverse CDF. The project RNG is xoshiro256** seeded through SplitMix64; a committed
reference (first 1,000 u64 outputs and doubles for seeds 0, 1, 42 and 2^63+5) pins it. The
chi-square test uses 100,000 samples over a 16-token distribution against
`CHISQUARE_P_MIN = 0.001` (#57).

### Microbenchmarks and profiling (#61, #67)

`uinfer_micro_bench` covers GEMV (`896×896`, `128×896`, `4864×896`, `896×4864`, `151936×896`) and
prefill GEMM (`128×896×4864`) across backend × precision × threads {1, 4}, with a plain
`bytes_per_second` counter (weight bytes over wall-clock call time, deliberately not
`Counter::kIsRate`, which would measure caller-thread CPU time and hide pool workers). Backends
come from `backends.h`; incomplete tables are skipped, so the matrix grows automatically as
backends land. A representative local row on the heavily loaded machine: `gemv_f32/neon/896x896/t1`
0.064 ms/call (50.46 GB/s of weights) and `gemv_f32/ref/896x896/t1` 2.096 ms/call (1.53 GB/s);
four-thread rows were often slower because workers were not scheduled. These numbers are a
smoke-level sanity check; the benchmark suite is rerun on an idle machine in Epic 03 (#61).

`scripts/profile.sh <quant> <threads> [--target bench|micro]` records with
`xcrun xctrace record --template 'Time Profiler'` and exports the `time-profile` table, falling
back to `sample <pid>` when xctrace is unavailable or fails; `trace_top.py` summarizes either
format to self-time lines. A 60-second int8 micro-benchmark profile on the shared machine showed
70.11% self time in the ref q8 invoke with the remainder in benchmark setup and pool
synchronization, i.e. the harness, not the kernel; the `sample` fallback reported 91.56% for the
same function. The `--target bench` mode is already wired to the documented Epic 02 CLI command so
the script needs no change when it lands (#67).

### Python validation harness (#53, #63, #66, #59)

`golden_logits.py` loads `Qwen2ForCausalLM` in fp32 on CPU with eager attention and deterministic
algorithms, pins torch 2.14.1 / transformers 5.20.1, checks the model files against
`scripts/models.lock` by sha256, and writes logits `[n, 151936]` and hidden states `[25, n, 896]`
into `$UINFER_MODEL_DIR/goldens/` (gitignored); only a small `goldens_summary.json` is committed.
For the three committed prompts the real-model run took 9.7 s wall with 2407 MB peak RSS and
recorded first greedy tokens 576 / 1350 / 576 with top-2 margins 0.0836 / 0.0064 / 0.0292 (#53).
`ppl_ref.py` scores the first 8,192 tokens of the committed WikiText-2 excerpt in sixteen
non-overlapping 512-token windows: **ppl = 20.286722** over 8,176 scored tokens, 12.1 s wall,
3260 MB peak RSS on this machine (#53). These are correctness references, not benchmark numbers
(D-12; the real model is loaded one process at a time).

`uinfer-parity` drives the engine only through the CLI contract (D-ARCH-4), which is documented in
`parity.py` for Epic 02: `dump-logits` (f32 `.npy`, `[1, vocab]` or `[n_positions, vocab]` with
`--all`, optional per-layer hidden dumps), `ppl` (with `--quant int8 --json` also
`top1_vs_f32`), `run … --temp 0 --print-ids` (greedy ids), `info --json`, plus the engine's
`bench --json`. The harness reports `PARITY PASS/FAIL` with `max_abs_diff`/`top1`, `GREEDY` with
divergence margins against `GREEDY_MARGIN_EXCEPTION`, and `PPL`/`INT8` against the `thresholds.py`
gates; it exits 0 only when every requested check passes on every requested backend. Eighteen
hermetic tests exercise it against an injectable fake engine that can be told to emit noise, a
wrong RoPE, a wrong greedy stream, perplexity drift, bad int8 quality or a hidden-state jump; for
example, the fake-demo run printed `PPL PASS uinfer=20.2867 hf=20.2867 rel=0` and
`INT8 PASS ppl_f32=20.2867 ppl_int8=20.4896 ratio=1.0100 top1_vs_f32=99.50%` (fake numbers) (#63).

`uinfer-bench` runs `uinfer`, llama.cpp and PyTorch rows (pp 128 / tg 128, medians over 5
repetitions, threads {1, 4, 10} in the full suite, a 10-second idle gap between engines) into
`bench/results/*.jsonl` with the machine description in every record, refusing to start while other
heavy processes are detected unless `--allow-noisy`. Gate values come from `thresholds.py` only; no
real benchmark was run during Epic 01 — the fakes' end-to-end run shows `GATE PASS
int8_tg128_t4=80.0 tok/s (>=50)` and `INFO uinfer_int8 vs llama.cpp_q8_0 tg128 t4 = 133.3%` and
then the real suites run on an idle machine in Epic 03 (#66). The llama.cpp baseline is pinned to
v0.7.0 (`620d2225`) and built CPU-only (`GGML_METAL=OFF`, `GGML_BLAS=OFF`), with the Qwen2.5-0.5B
snapshot converted to GGUF F32 (sha256 `4c73ffe6…8a70`) and Q8_0 (sha256 `a77ce910…6753`) in a
throwaway virtual environment that never touches the project lockfile; a smoke `llama-bench` run
was taken on the shared machine with **no benchmark numbers claimed** (#59).

`report.py` renders `bench/results/latest.md` and `docs/img/bench.png` from the newest JSONL and
rewrites exactly the `<!-- bench:start --> … <!-- bench:end -->` block of `README.md`, with
`--check` failing when that block is stale and writing nothing; the fake demo rewrote only the
marked block and `--check` detected the stale state before the rewrite (#66).

### Contract hygiene and CI (#44)

The CLI contract test now writes into a private `mkdtemp` directory (`uinfer_cli_test_<pid>_XXXXXX`
under the system temp directory) removed by an RAII destructor; the earlier fixed names caused
parallel CI jobs on one Mac to overwrite each other's files (red `main` run 39004706399). Every
other contract test was audited for fixed paths or ports (none). `stubs_test.cpp` keeps only
`Qwen2Model::load` and is renamed `Contract.RemainingStubsThrowNotImplemented`; the eight retired
stub assertions are gone. Every CI job exports `TMPDIR=${{ runner.temp }}` through `$GITHUB_ENV`
(the `runner` context is unavailable in a job-level `env:` block). Ten concurrent asan+tsan
iterations completed with all 20 runs green (#44).

## Key decisions and reasoning

- **int8 uses the division form** `W / scale` with half-away-from-zero rounding and a per-row
  `max|W|/127` scale (#56): it is the form the requirement fixes, and it makes the NumPy reference
  bit-identical; a reciprocal multiply would not.
- **Throughput gates use CPU time, not wall time** (#56): several test binaries and CI jobs share
  this Mac, so wall time is not a stable property; the same quantization measured 1.0 s wall in
  quiet runs and up to 2.8 s under load while using only 0.15–0.28 s of CPU.
- **The safetensors good fixture carries one metadata entry** (#45): the Rust serializer emits
  `__metadata__` keys in hash order, so multiple entries cannot be regenerated byte-identically.
- **A committed C++-written `.npy`** with one ignored file in the fixture comparison gives the
  Python suite a real engine-produced file to load, because the `python` CI job does not build C++
  (#52).
- **`names()` is backed by a `std::map`** (#45): sorted listing and stable `find()` pointers, so
  views remain valid across a move of the loader (documented as the implementation's stronger
  behaviour).
- **Tokenizer strictness and coverage** (#54): NFC first, the fixed GPT-2 byte map, all added
  tokens split when requested, exact-match goldens plus seeded fuzz; the loader refuses any
  tokenizer shape it does not fully support rather than silently approximating.
- **Decode is lossy by maximal subparts** (#58): U+FFFD for invalid units keeps the round-trip
  invariant for every corpus string; this follows the issue's rule where the frozen header's
  wording differs (recorded as a deviation below).
- **`ref` determinism is a contract** (#46): fixed sequential accumulation, double for RMSNorm and
  softmax, no threads inside reductions; the same rule is applied in every SIMD backend so bitwise
  equality holds across thread counts and the `Determinism.*` tests stay meaningful.
- **Register blocking instead of cache tiling** (#50, #64, #68, #70): four-token blocks with 4×4
  (NEON) or 4×8 (AVX2) accumulators fit the register budget and reuse each weight row across
  tokens; cache-blocked GEMM stays Phase 2 (FR-2.4).
- **Accelerate ignores the pool and keeps double reductions** (#69): its BLAS threads internally
  and its reductions are f32-only; the two reductions the contract puts in double stay scalar to
  preserve precision.
- **CPUID honesty with XCR0** (#48): x86 features are claimed only after OSXSAVE and XCR0 confirm
  the OS saves the state, and Rosetta advertises AVX only when `ROSETTA_ADVERTISE_AVX=1`.
- **Persistent pool with a static partition** (#51): partition depends only on
  `(begin, end, grain, size())`, the worker copies chunk and callback under one lock, and nested
  calls fall back to serial so kernel partitioning stays deterministic.
- **Top-p by heap selection** (#57): `O(V + k log V)` instead of a full sort of the 151,936-token
  vocabulary, with lowest-id tie-break and the crossing token included, matching the documented
  semantics exactly.
- **The harness talks to the engine only through the CLI** (#63): no Python bindings, so the
  no-hidden-reference property stays auditable; an injectable fake engine keeps the harness tests
  hermetic until the real binary exists.
- **Benchmarks are never required CI** (#61, #66, #59): the microbench and the suites exist and are
  verified with fakes/local runs, but the numbers that go into the README come from an idle machine
  in Epic 03.

## Interfaces for future epics

Epic 02 integrates the components through the frozen public headers; no header changed in Epic 01.

- **Loader path.** `SafetensorsFile::open(path)` → `find(name)` views + `bf16_to_f32` +
  `ModelConfig::from_json` → `Weights` in HF `[out, in]` row-major layout (D-ARCH-2). `Weights`,
  `Qwen2Model::load` and the int8 load path in `src/model/weights.cpp` are the Epic 02 work; the
  f32 path converts per tensor, the int8 path converts and quantizes one tensor at a time to keep
  peak RSS bounded (D-ARCH-1). `--quant int8` with the accelerate backend must be rejected (its q8
  entries are null) (#69).
- **int8 hook.** `quantize_rows_q8` + `Q8Matrix::view()` feed the q8 kernel entries; the tables now
  hold q8 entries for ref, neon and avx2 (`ref` since Epic 0, neon #64, avx2 #70).
- **Kernels.** `kernels_for(backend)` / `resolve_auto()` select a complete table: ref, neon and
  avx2 have all ten entries; accelerate has eight f32 entries and deliberately null q8 entries
  (#47, #50, #64, #68, #70, #69). Kernel tolerance semantics are the scale-aware form from
  D-WAVE-2.6 (#46).
- **Runtime.** `ThreadPool` (grain-16 row partitioning), `Sampler` and the `Rng` reference values
  are ready for the generation loop; OpenMP remains a non-CI comparison build (#51, #57).
- **Harness CLI contract.** Epic 02's `tools/uinfer` must implement the documented surface:
  `dump-logits --model DIR --ids … --out f.npy [--backend B] [--quant f32|int8] [--threads K]
  [--all] [--hidden DIR]`, `ppl --model DIR --file F --ctx 512 --stride 512 [… --json]`,
  `run … --temp 0 -n N --print-ids`, `info --json`, `bench --model … --pp 128 --tg 128 --reps R
  --json` (#63, #66). `uinfer-parity --check logits,greedy,ppl[,int8]` then runs against the real
  binary; `scripts/profile.sh --target bench` is already wired to it (#67).
- **Goldens.** Tiny-fixture goldens live in `tests/fixtures/tiny-qwen2/`; real-model fp32 goldens
  (229 MB) live under `$UINFER_MODEL_DIR/goldens/` with only `goldens_summary.json` and
  `hf_ppl.json` committed in `tests/fixtures/qwen-parity/`; the engine never reads them (#53).
- **Benchmarks.** `bench/llamacpp.lock` + `scripts/build_llamacpp.sh` (#59), the microbench matrix
  (#61), `uinfer-bench`/`uinfer-report` (#66) and the profiling script (#67) are ready for the
  Epic 03 idle-machine runs.

## Deviations from the plan

- **Internal headers were added** (`src/model/qwen2_internal.h`, `src/model/rope_table.h`,
  `tests/model/npy_reader.h`, `tests/io/test_temp_dir.h`) because the public headers are frozen:
  the internal forward state, the RoPE table class and small test helpers live outside
  `include/uinfer/` (#49, #55, #52).
- **The throughput sanity gate uses CPU time** (#56); wall time is printed but not asserted, for
  the shared-machine reason above.
- **The good safetensors fixture has a single metadata entry** for byte-identical regeneration
  (#45).
- **`cpp_written_f32.npy` is excluded from the fixture comparison** and pinned by a C++ test
  instead (#52).
- **`src/kernels/avx2/CMakeLists.txt` declares a link dependency on `uinfer_runtime`** so GNU ld
  orders the static archives for linux-x64 (the x86_64 counterpart of the neon fix in #60) (#68).
- **The registry's frozen CPUID check does not inspect XCR0** while `CpuInfo` does; on every target
  built in this epic the two agree, and the nuance is recorded in the `CpuInfo` test (#48).
- **`decode` follows the issue's rule** (unknown ids throw; invalid units become U+FFFD) where the
  frozen header's comment says unknown ids are "skipped with the byte fallback"; the header was not
  edited, and the wording is a candidate for the Epic 02 interface change (#58).
- **`--dump-hidden` is diagnostic, not gating** (#63): no hidden-state threshold exists in
  `thresholds.py`, so the harness reports the first layer whose maximum delta jumps by more than
  10× above 1e-5 and always exits 0 for that check.
- **`TMPDIR` is exported through `$GITHUB_ENV`** rather than a job-level `env:` block, which cannot
  reference the `runner` context (#44).
- **`linux-x64` was exercised only as an emulated `--platform linux/amd64` container** for the AVX2
  q8 correctness sanity (#70); the hosted x86_64 job runs after ship (D-3).

## Known limitations and deferred items

- `Qwen2Model::load` and the real-model int8 load path (`Weights::quantize_q8`) are still stubs;
  the CLI subcommands print `not implemented` and exit 2. Real-model parity, perplexity and
  benchmark runs are Epic 02/03 work (#55, #63, #66).
- `--quant int8` on `accelerate` is unsupported by design; the q8 entries stay null and the load
  path must reject it (#69).
- The `openmp` preset builds and passes locally but is not a CI job (#51).
- All timings quoted in this document were measured on the shared development Mac while several
  builds and tests were running; they are sanity checks, not benchmark-grade numbers. The
  thread-pool per-call overhead, the microbench matrix and every README number are remeasured on an
  idle machine in Epic 03 (#47, #51, #61, #64, #67).
- Profile traces and exports stay in the gitignored `profiles/`; `--target bench` profiling waits
  for the Epic 02 CLI (#67).
- The `model-parity` workflow remains manual until the CLI exists (#63).
- `include/uinfer/threadpool.h` still carries the Epic 0 "serial" phase note (#51), and the
  tokenizer decode-comment wording noted above (#58) — both belong in the Epic 02 interface change,
  not in a frozen-header edit.
- The sampler allocates one small vector per call because the frozen header has no scratch member;
  if Epic 03 profiling shows it matters, a header change is required (#57).
- No hidden-state parity threshold exists yet; `--dump-hidden` is a diagnostic until one is defined
  (#63).
- Benchmark gates in `thresholds.py` are reported but not enforced until Epic 03 runs the real
  suites (#66).
