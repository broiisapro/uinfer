# μInfer architecture

### 1. What μInfer is

A from-scratch C++20 inference engine for Qwen2.5-0.5B (24 layers, hidden 896, 14 query heads / 2 KV
heads, head_dim 64, SwiGLU MLP 4864, vocab 151,936, tied embeddings). It reads the official safetensors
weights, tokenizes with its own byte-level BPE, runs the forward pass with a KV cache, and samples. Kernel
backends: `ref` (scalar oracle), `neon` (hand-written `arm_neon.h`), `accelerate` (Apple vendor baseline,
f32 only), `avx2` (AVX2+FMA intrinsics). The model runs f32, int8 weight-only (one scale per output
row or per group), int8 with int8 activations, bf16 and int4; section 6 says which backend has which kernels.
Python (`python/`) is used only to produce goldens beforehand and to evaluate dumps/benchmarks afterwards.

### 2. Module map

| Directory | Library target | Responsibility |
|---|---|---|
| `include/uinfer/` | `uinfer::uinfer` (INTERFACE) | Public headers; the frozen interface contracts below |
| `src/io/` | `uinfer_io` | safetensors reader (mmap for the header and views, `pread` for tensor data), `config.json`, BF16→F32, `.npy` read/write, `.uinfer` weight files (`write_uinfer`, `read_uinfer`) |
| `src/tokenizer/` | `uinfer_tokenizer` | NFC, special-token split, Qwen2 pre-tokenizer (hand-written matcher), byte-level map, BPE merges, streaming UTF-8 decode |
| `src/kernels/registry.cpp` + `src/kernels/ref/` | `uinfer_kernels_ref` | `kernels_for()` dispatch; scalar reference kernels (the oracle) |
| `src/kernels/neon/` | `uinfer_kernels_neon` | NEON kernels (arm64 only) |
| `src/kernels/accelerate/` | `uinfer_kernels_accelerate` | `cblas_sgemv/sgemm`, vDSP/vForce (Apple only, f32 only) |
| `src/kernels/avx2/` | `uinfer_kernels_avx2` | AVX2+FMA kernels (x86_64 only, compiled with `-mavx2 -mfma`) |
| `src/kernels/sme/` | `uinfer_kernels_sme` | Experimental f32 GEMM for the SME matrix unit (only with `UINFER_SME`) |
| `src/kernels/metal/` | `uinfer_kernels_metal` | `MetalForward`, the GPU kernels and their shader source (only with `UINFER_METAL`) |
| `src/quant/` | `uinfer_quant` | int8 quantization per row or per group of 32, 64 or 128 columns, int4 rounding (`quantize_rows_q4_rtn`), bf16 matrices |
| `src/model/` | `uinfer_model` | `Weights` loading/mapping, `KVCache`, `PagedKVPool`, RoPE tables, `Qwen2Model::forward` |
| `src/runtime/` | `uinfer_runtime` | `ThreadPool`, `Rng`, `Sampler`, generation loop, `Scheduler` (continuous batching), ChatML template, `CpuInfo` |
| `src/spec/` | `uinfer_spec` | Speculative decoding: proposals, acceptance, rollback of both caches |
| `src/serve/` | `uinfer_serve` | `uinfer serve`: HTTP server with an OpenAI-compatible API, one thread for the model |
| `tools/uinfer/` | `uinfer` (exe) | CLI: `run`, `chat`, `bench`, `dump-logits`, `dump-hidden`, `ppl`, `convert`, `info`, `serve` |
| `tests/<module>/` | `uinfer_<module>_tests` (exe) | GoogleTest, discovered by `gtest_discover_tests` |
| `bench/micro/` | `uinfer_micro_bench` (exe) | Google Benchmark kernel microbenchmarks and a memory bandwidth test |
| `python/uinfer_validate/` | `uinfer-parity`, `uinfer-bench`, `uinfer-report`, `uinfer-gptq`, `uinfer-loadgen` | goldens, parity, perplexity, benchmarks, report, GPTQ int4 codes, server load |
| `scripts/` | — | `fetch_model.sh`, `models.lock`, `gen_thresholds.py`, `check_no_foreign_kernels.sh`, `build_llamacpp.sh`, `profile.sh`, `ci/` (one script per CI job) |

All binaries are written to `build/<preset>/bin/`. Each module adds its own sources in its own
`CMakeLists.txt`; the root `CMakeLists.txt` already includes every directory.

### 3. Data flow

```
scripts/fetch_model.sh ──► models/<repo>/{config.json, model.safetensors, tokenizer.json}
                                   │
Qwen2Model::load(dir, opts)        ▼
  ModelConfig::from_json ─► SafetensorsFile::open (mmap, parse header) ─► Weights::from_safetensors
                                   tensor bytes: read_tensor_range (pread, 4 MiB blocks)
                                   f32:  block ─► bf16→f32 into the tensor's buffer
                                   int8: row block ─► bf16→f32 scratch ─► quantize_rows_q8 ─► Q8Matrix
Tokenizer::from_file ─► encode(text) ─► ids
Generate(): forward(prompt ids, pos0=cache.size()) [prefill: gemm_* kernels]
            loop: forward(1 id, pos0=pos)      [decode:  gemv_* kernels]
                  Sampler::sample(logits) ─► id ─► StreamDecoder::push(id) ─► UTF-8 text
All math: const KernelTable& (chosen once at load) ; work split: ThreadPool::parallel_for over output rows (and query heads in decode attention)
```

`SafetensorsFile::open` still maps the whole file, and `find()` returns views into that mapping, but
the loader takes only names, dtypes and shapes from them. It reads the header through the mapping and
copies tensor data out with `read_tensor_range` (`read_tensor_into` is the whole-tensor form), so the
checkpoint's data pages are not pulled in through the mapping. The int8 path quantizes one block of rows
at a time and never builds an f32 copy of a whole matrix; norms and biases stay f32. `load` closes the
file before returning. A checkpoint with a separate output matrix (`tie_word_embeddings` false) is refused.

`load` also takes a `.uinfer` file, which `uinfer convert` writes: `read_uinfer` then copies the stored blocks
into `Weights` without converting anything. The file names its weight format, and loading it as another one is
an error, except that `int8` and `int8-dot` share their storage. It has no tokenizer, so the commands that need
one look for `tokenizer.json` next to the file or in `--tokenizer DIR`.

### 4. Forward pass (per layer, FR-1.8)

```
xn = RMSNorm(x; attn_norm, eps)                       # eps inside sqrt, accumulate in f32 or wider
q = Wq·xn + bq ; k = Wk·xn + bk ; v = Wv·xn + bv      # q/k/v have biases; o_proj and MLP do not
RoPE(q), RoPE(k) at positions pos0..pos0+n-1          # non-interleaved rotate_half: pair i with i+32
write k, v into KVCache at pos0+i  (before attending)
for each query head h: kv = h / 7 ; attend over cache positions 0..t inclusive, scale 1/sqrt(64),
                       stable softmax (subtract max)
x = x + Wo·attn
hn = RMSNorm(x; mlp_norm, eps)
x = x + Wdown·( silu(Wgate·hn) ⊙ (Wup·hn) )
final: RMSNorm(x; final_norm) then logits = E·x   (E = embed_tokens, tied LM head [151936, 896])
```

Positions are 0-based everywhere (KV cache, RoPE table, `forward`'s `pos0`). Logits are pre-softmax f32.

### 5. Memory layouts

- Linear weights: HF orientation `[out, in]`, row-major, f32 or int8. Output rows are both the threading
  axis and the int8 scale axis.
- int8: `q` row-major `[rows, cols]` int8 in [-127, 127]; `scale[r] = max_j |W[r,j]| / 127`;
  `q = round_half_away_from_zero(W / scale)`; group size 0 = one scale per row. With a group of 32, 64 or 128,
  `scale` is `[rows, cols / group]` and each scale covers that many neighbouring columns.
- int4: two codes per byte (even column in the low half), stored as `code + 8`, codes in [-8, 7]; one f16
  scale per group, `[rows, cols / group]`.
- bf16: row-major `[rows, cols]`, the upper 16 bits of each f32.
- `.uinfer` files: a JSON header and 64-byte-aligned blocks in these layouts; `format.h` has the byte layout.
- Embedding / LM head: one `[vocab, hidden]` matrix used twice. The lookup copies (f32) or dequantizes
  (int8) a single row.
- KV cache: f32 `[layer][kv_head][pos][head_dim]`, capacity `max_seq` fixed at construction.
- RoPE tables: `cos`/`sin` f32 `[max_pos][head_dim/2]`, computed from double-precision angles
  `pos * rope_theta^(-2i/head_dim)`.

### 6. Kernels and backends

`KernelTable` is a struct of function pointers; each backend exports one `const KernelTable&` and fills
only its own table. `kernels_for(Backend)` returns `nullptr` for a backend that is not compiled in or not
supported at runtime (AVX2 requires CPUID AVX2+FMA; Accelerate only on Apple). `Backend::Auto` resolves to
`neon` on arm64, `avx2` on x86_64 with AVX2+FMA, else `ref`. A backend may leave an entry `nullptr` only
where the contract says so: the f32 entries are required, those for other weight formats are not.
`accelerate` has f32 only (`--quant int8 --backend accelerate` is an error); `ref`, `neon` and
`avx2` fill every entry. `neon` checks the CPU at run time and uses the int8 and bf16 dot product and matrix
instructions (SDOT, SMMLA, BFDOT, BFMMLA) only where they exist.

Two more backends are off by default. No pull request builds them; Metal is built and tested every night:

- `sme` (`-DUINFER_SME=ON`, arm64 with SME) has an experimental f32 GEMM on the matrix unit. Its other f32
  and int8 entries call the NEON kernels, and the newer formats are missing.
- Metal (`-DUINFER_METAL=ON` or the preset `release-metal`, Apple only) has no `KernelTable`, so `kernels_for`
  returns `nullptr` for it. `MetalForward` in `metal.h` runs the whole model on the GPU for one sequence, in
  f32, bf16 or per-row int8. `--backend metal` uses it in `run`, `chat`, `ppl`, `bench` and `dump-logits`.
  Batches, paged caches and hidden states are errors there.

The `neon` and `avx2` libraries never call Accelerate, BLAS or ggml; a CI check inspects their
symbol tables.

Every backend's kernels are tested against `ref` on randomized shapes including sizes that are not
multiples of 16 and K = 1 (`CompiledBackends/Kernels.*`, `CompiledBackends/Int8.*` for the per-row
int8 entries and `CompiledBackends/QuantKernels.*` for the other formats, parameterized over the compiled
backends). `ref` is itself validated against NumPy-produced goldens.

### 7. Threading and determinism

`ThreadPool(n)` is persistent (n includes the calling thread; workers spin briefly then park on a
condition variable). `parallel_for(begin, end, grain, fn)` splits `[begin, end)` into at most n contiguous
chunks whose sizes (except possibly the last) are multiples of `grain`; the partition depends only on
(range, grain, n), never on timing. That is the default, `Schedule::Static`. `Schedule::Dynamic` cuts up to
four chunks per thread, by the same rule, and lets a thread that finishes early take the next one: which
thread runs a chunk then depends on timing, the chunks and the results do not. `--threads-e N` adds workers at
a lower scheduling class, which macOS places mainly on efficiency cores, and turns on `Dynamic` unless
`--schedule` says otherwise. The `ref`, `neon` and `avx2` GEMV/GEMM pass `grain = 16` rows so no two threads write the same
64-byte cache line of the output; decode attention splits the query heads (`grain = 1`). Reductions are
never split across threads in Phase 1, so with these backends a given thread count + binary produces
bit-identical logits run to run (`Determinism.SameOutputTwice` requires bit equality for `ref` and
`DETERMINISM_NEON_LOGITS_TOL` for `neon` and `avx2`). `accelerate` ignores the pool, leaves GEMV/GEMM
threading to the vendor library, and is not covered by that test. The default thread count is the number
of performance cores (`hw.perflevel0.physicalcpu`), else `std::thread::hardware_concurrency()`. `-DUINFER_OPENMP=ON` swaps the
implementation for `#pragma omp parallel for` behind the same interface.

### 8. Correctness harness

Goldens come from Hugging Face `Qwen2ForCausalLM` in float32 on CPU with `attn_implementation="eager"`
and `torch.use_deterministic_algorithms(True)`; MPS and bf16 are never used for goldens. Unit tests use
only committed fixtures: a tiny random Qwen2 (hidden 64, 2 layers, 4 heads, 2 KV heads, vocab 512, tied
embeddings, deliberately large q/k/v biases, seed 1234) with logits/greedy goldens, the Qwen
`tokenizer.json`, tokenizer golden + fuzz corpora, and an 8,192-token WikiText-2-raw test excerpt.
Real-model checks (`uinfer-parity --check logits,greedy,ppl,int8`) talk to the engine only through the CLI
(`dump-logits` → `.npy`, `run --print-ids`, `ppl`, `info --json`). Every numeric gate lives in
`python/uinfer_validate/thresholds.py` and is mirrored into `tests/thresholds.h` by
`scripts/gen_thresholds.py`; CI fails if they differ.

### 9. Build, presets and CI

CMake ≥ 3.28 + Ninja + `CMakePresets.json`. Presets (configure, build and test share names): `debug`,
`release`, `release-metal` (sets `UINFER_METAL`), `asan` (ASan+UBSan), `tsan`, `x86_64-rosetta` (`CMAKE_OSX_ARCHITECTURES=x86_64`, AVX2 backend,
tests run under Rosetta 2 with `ROSETTA_ADVERTISE_AVX=1` so CPUID reports AVX/AVX2), `linux-arm64`, `linux-x64`, `linux-asan`, `linux-tsan`, `openmp`. Dependencies come from `FetchContent`
pinned to tag + commit SHA, with a SHA256 of each downloaded archive, in `cmake/Dependencies.cmake`
(GoogleTest, Google Benchmark, nlohmann/json, utf8proc, cpp-httplib, and metal-cpp when `UINFER_METAL` is on); no submodules, no package manager. Warnings: `-Wall -Wextra -Wpedantic`, plus `-Werror` in every
preset (`cmake/Warnings.cmake` lists exceptions; there are none); formatting: `clang-format` from the pinned PyPI wheel.

CI checks (required on `main`): `build-test`, `sanitizers`, `tsan`, `avx2-x86_64`, `linux-arm64`,
`python`, `lint`, all on GitHub's hosted runners, and `required`, which is green only when the other
seven succeeded. Benchmarks and real-model downloads never run in required CI; three
separate, optional workflows run every night and by hand. `model-parity` compares with PyTorch. `fuzz` feeds
damaged files to every reader and damaged requests to the server. `macos-sanitizers` runs the sanitizers on macOS, where Accelerate and the
thread scheduling classes exist, tests the Metal backend, and builds the presets that no pull request uses.

### 10. Interface contracts

The headers in `include/uinfer/` are the contract between modules (full doc comments live in the headers).
Summary:

- `error.h` — `uinfer::Error : std::runtime_error`.
- `tensor.h` — `DType {F32, F16, BF16, I8}`, `dtype_size()`, `TensorView` (zero-copy view into an mmap),
  `QMatrix8`, `QMatrix4`, `QMatrixBF16` (non-owning matrix views), `f16_to_f32`, `f32_to_f16`.
- `safetensors.h` — `SafetensorsFile::open/find/names/metadata/read_tensor_range/read_tensor_into`; `bf16_to_f32`.
- `config.h` — `ModelConfig::from_json` (+ derived `head_dim`, `n_kv_groups()`).
- `npy.h` — `write_npy_f32`, `read_npy_f32`.
- `threadpool.h` — `FunctionRef`, `Schedule`, `ThreadPoolOptions`, `ThreadPool`.
- `kernels.h` — `KernelTable`, `Backend`, `kernels_for`, `backend_name`, `parse_backend`, `resolve_auto`.
- `quant.h` — `Q8Matrix`, `Q4Matrix`, `BF16Matrix` (owning), `quantize_rows_q8`, `dequantize_row_q8`,
  `quantize_rows_q4_rtn`, `dequantize_row_q4`, `to_bf16_matrix`.
- `format.h` — `write_uinfer`, `read_uinfer`.
- `kv_cache.h` — `KVCache`.
- `model.h` — `LayerWeights`, `Weights`, `LoadOptions`, `quant_name`, `parse_quant`, `BatchItem`, `Qwen2Model`.
- `tokenizer.h` — `Tokenizer`, `Tokenizer::StreamDecoder`.
- `rng.h` / `sampler.h` — `Rng` (xoshiro256** seeded by SplitMix64), `SamplerConfig`, `Sampler`.
- `cpu_info.h` — `CpuInfo` (brand, features, P/E core counts).
- `metal.h` — `metal_available()`, `MetalForward`; without `UINFER_METAL` the first is false and the second throws.
- `paged_kv.h` — `BlockTable`, `PagedKVPool`: caches of several sequences in one pool of blocks. `forward_paged` and
  `forward_batch` in `model.h` use it.
- `scheduler.h` — `GenRequest`, `Scheduler`: requests join and leave the batch between steps.
- `serve.h` — `ServeOptions`, `serve`.
- `speculative.h` — `SpecOptions`, `SpecStats`, `speculative_generate`: a draft model guesses, the target checks.

Interface changes go through a dedicated interface PR before any dependent work.

### 11. Key decisions

| Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|
| Tokenizer | Own byte-level BPE + utf8proc tables | `tokenizers-cpp` (Rust FFI); `std::regex` pre-tokenizer | Rust toolchain on every target (incl. x86_64/Rosetta and Linux Docker) and a weaker from-scratch claim; `std::regex` lacks `\p{L}`/lookahead and is slow. |
| Threading | Own persistent `std::thread` pool, static contiguous row chunks | OpenMP (Homebrew libomp); GCD `dispatch_apply` | Apple clang ships no OpenMP and arm64 libomp cannot link into the x86_64 build; GCD is Apple-only and hides partitioning. Static chunks give determinism and cache-line-safe output writes. OpenMP stays an optional comparison build. |
| Kernel dispatch | Function-pointer table per backend, chosen once at load | Virtual interface; templates/compile-time backend | One indirect call per kernel is negligible against 0.5–2 GB of weight traffic per token; lets one binary hold several backends for runtime selection and parameterized tests. |
| Weight precision at rest | One copy in the format of `--quant`, f32 by default | Keep the bf16 checkpoint mapped and widen on the fly | The f32 path is a clean baseline to measure the other formats against. |
| Tensor data access | `pread` into a reused 4 MiB block | Convert straight from the whole-file mapping | Mapped pages of the checkpoint would stay resident next to the converted weights. |
| int8 load path | Quantize row blocks as they are read | Load all f32 then quantize; quantize tensor-by-tensor from the mmap | Keeps int8 peak RSS ≤ 1.0 GB. Scales are per row, so the result is the same as quantizing the whole matrix. |
| Weight orientation | HF `[out, in]` | Transpose to `[in, out]` | GEMV reads contiguous rows; output-row partitioning and per-row scales fall out naturally. |
| KV layout | `[layer][kv_head][pos][head_dim]` | `[layer][pos][kv_head][head_dim]` | Attention for one KV head streams contiguous positions; seven query heads share it. |
| Prefill | Separate GEMM entry | Loop GEMV per token | Reuses each weight row across all prompt tokens. For longer prompts `neon` (`neon_gemm.cpp`) and `avx2` (`avx2_gemm_f32.cpp`) also pack the tokens and work in cache-sized blocks. |
| Engine ↔ Python | CLI + `.npy`/JSON files | pybind11 module | No Python inside the engine (keeps the no-hidden-reference rule auditable); the same CLI is what users and benchmarks run. |
| Golden reference | PyTorch fp32 CPU, eager, deterministic | MPS; bf16 | MPS is not bit-reproducible and bf16 hides real bugs. |
| Dependencies | FetchContent, tag + SHA | git submodules; vcpkg/Homebrew | Builds identically for arm64, x86_64 (Rosetta) and Linux with no extra tooling; submodules are fragile across worktrees. |

