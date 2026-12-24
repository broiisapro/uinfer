# Epic 00 — Foundation

## Goal

Epic 0 turns an empty repository into a buildable, testable, CI-verified skeleton for every
Phase 1 module, so that later work only adds sources inside its own directory and never edits
shared build files, headers or harness contracts. Six issues delivered it:

| Issue | PR | Merge | What it delivered |
|---|---|---|---|
| #1 scaffold | #9 | `e0d3ec1` | CMake project, all Phase 1 directories and targets, presets, pinned FetchContent dependencies, formatting config, environment template |
| #2 headers | #11 | `676e608` | All public headers with doc-comment contracts, stub sources, kernel registry, naive reference kernels, contract tests |
| #3 architecture | #14 | `3657b27` | `docs/architecture.md`, the cross-cutting architecture text |
| #4 Python project | #8 | `990af22` | `python/` uv project with locked Phase 1 dependencies, `thresholds.py`, `scripts/gen_thresholds.py` and generated `tests/thresholds.h` |
| #5 fixtures | #10 | `a54b7eb` | Committed tiny Qwen2 fixture, pinned model lockfile and fetch script, WikiText-2 test excerpt with manifest and license |
| #6 CI | #15 | `fc045f8` | `ci.yml` with the seven final check names and per-job scripts, `model-parity.yml` |
| (#12) fix | #13 | `26839eb` | Comment-only fix in `include/uinfer/tokenizer.h` so the tracked tree passes the attribution scan |

## How it works

### Build layout

`CMakeLists.txt` requires CMake >= 3.28 and defines `project(uinfer VERSION 0.1.0 LANGUAGES C CXX)`
with C++20 required and compiler extensions off. It includes `cmake/Options.cmake`,
`cmake/Warnings.cmake` and `cmake/Dependencies.cmake`, then adds every planned directory. Later
work never edits it.

| Directory | Target | Responsibility |
|---|---|---|
| `include/uinfer/` | `uinfer::uinfer` (INTERFACE) | Public headers; carries the include directory, the backend compile definitions and links every module |
| `src/io/` | `uinfer_io` (static) | safetensors mmap reader, `config.json`, BF16 to F32, `.npy` read/write |
| `src/tokenizer/` | `uinfer_tokenizer` | byte-level BPE tokenizer and streaming UTF-8 decode (links utf8proc, nlohmann/json) |
| `src/kernels/registry.cpp` + `src/kernels/ref/` | `uinfer_kernels_ref` | `kernels_for()` dispatch; scalar reference kernels |
| `src/kernels/neon/` | `uinfer_kernels_neon` | NEON kernels (arm64 builds only) |
| `src/kernels/accelerate/` | `uinfer_kernels_accelerate` | Apple Accelerate baseline (Apple builds only, f32 only) |
| `src/kernels/avx2/` | `uinfer_kernels_avx2` | AVX2+FMA kernels (x86_64 builds only, compiled with `-mavx2 -mfma`, no `-mf16c`) |
| `src/quant/` | `uinfer_quant` | int8 per-output-row quantization |
| `src/model/` | `uinfer_model` | weights loading, `KVCache`, RoPE tables, `Qwen2Model::forward` |
| `src/runtime/` | `uinfer_runtime` | `ThreadPool`, `Rng`, `Sampler`, generation loop, ChatML template, `CpuInfo` (links `Threads::Threads`) |
| `tools/uinfer/` | `uinfer` (exe) | CLI |
| `tests/<module>/` | `uinfer_<module>_tests` (exe) | GoogleTest, discovered with `gtest_discover_tests(... DISCOVERY_MODE PRE_TEST)` |
| `bench/micro/` | `uinfer_micro_bench` (exe) | Google Benchmark microbenchmarks |

Every executable lands in `build/<preset>/bin/`. Each module's `CMakeLists.txt` globs its own
directory with `file(GLOB ... CONFIGURE_DEPENDS)`, so adding source files does not require
touching any CMake file. The test helper adds `UINFER_FIXTURES_DIR` (absolute `tests/fixtures`
path) and `UINFER_BIN_DIR` (the bin directory, used by the CLI contract test) as compile
definitions.

Backend availability is decided once in `cmake/Options.cmake`: `UINFER_HAVE_NEON` on arm64,
`UINFER_HAVE_AVX2` on x86_64, `UINFER_HAVE_ACCELERATE` on Apple, exported as compile definitions.
The target architecture is taken from `CMAKE_OSX_ARCHITECTURES` when present (the macOS host
processor is not the target for the Rosetta preset). `uinfer_kernels_ref` links whichever backend
libraries are compiled, because `registry.cpp` dispatches to all of them.

### Presets

`CMakePresets.json` defines configure, build and test presets with identical names; the generator
is Ninja and the binary directory is `build/<preset>/`. All presets set `UINFER_WERROR=ON` and
export compile commands; macOS presets pin `/usr/bin/clang`, Linux presets pin `clang`. The cache
variable `UINFER_PRESET_NAME` lets `cmake/Dependencies.cmake` place FetchContent downloads under
`$UINFER_FETCHCONTENT_DIR/<preset>` when that environment variable is set (CI sets it so the
downloads can be cached); otherwise dependencies live in `build/<preset>/_deps`. ccache is used as
the compiler launcher when it is installed.

| Preset | Notes |
|---|---|
| `release` | macOS, optimized; the preset the `build-test` job runs |
| `debug` | macOS, no optimization |
| `asan` | macOS, `-fsanitize=address,undefined -fno-sanitize-recover=all`; test preset sets `ASAN_OPTIONS=detect_leaks=0` (no LeakSanitizer on macOS) and `UBSAN_OPTIONS=halt_on_error=1` |
| `tsan` | macOS, `-fsanitize=thread -fno-sanitize-recover=all`; test preset sets `TSAN_OPTIONS=halt_on_error=1` |
| `linux-asan`, `linux-tsan` | Linux only: the flags of `asan` and `tsan`; `linux-asan` also looks for leaks (`detect_leaks=1`), and `linux-tsan` links the shared sanitizer runtime (`-shared-libsan`) |
| `x86_64-rosetta` | macOS, `CMAKE_OSX_ARCHITECTURES=x86_64`; test preset sets `ROSETTA_ADVERTISE_AVX=1` so Rosetta reports AVX/AVX2 in CPUID |
| `openmp` | macOS release with `UINFER_OPENMP=ON`; requires Homebrew libomp (or `-DUINFER_LIBOMP_ROOT`) and fails with a clear message when it is absent |
| `linux-arm64` | Linux container/runner, arm64 |
| `linux-x64` | Linux runner, x86_64; the preset the `avx2-x86_64` job runs |

`linux-amd64-qemu` is reserved for the post-Rosetta fallback and deliberately not defined yet.

### Pinned dependencies

`cmake/Dependencies.cmake` fetches archives (never git clones) and verifies them with `URL_HASH
SHA256`; each declaration records the tag and commit SHA as CMake variables. Third-party tests and
install rules are disabled; third-party targets never receive the project warnings.

| Dependency | Tag | Commit | SHA256 |
|---|---|---|---|
| GoogleTest | `v1.18.0` | `063de7e9578f82b369302001269680b4b1553359` | `623fe05d...b95e2` |
| Google Benchmark | `v1.9.5` | `192ef10025eb2c4cdd392bc502f0c852196baa48` | `f82705a2...cc3ad9` |
| nlohmann/json | `v3.12.0` | `55f93686c01528224f448c19128836e7df245f72` | `42f6e95c...fff7aa` |
| utf8proc | `v2.12.0` | `79cdd5ab40c79afa559f689ffc13b76812dee1ac` | `e8fadfcd...08e35d` |

`cmake/Warnings.cmake` applies `-Wall -Wextra -Wpedantic` (plus `-Werror` with `UINFER_WERROR`) to
first-party targets only; its exception list is empty. `.clang-format` (Google base, 100 columns,
left pointers, `IncludeBlocks: Preserve`) and the pinned clang-format 23.1.3 wheel in the Python
dev group are the single formatting source of truth.

### Public headers and stubs

All 14 headers are in `include/uinfer/` (`error.h tensor.h safetensors.h config.h npy.h
threadpool.h kernels.h quant.h kv_cache.h model.h tokenizer.h rng.h sampler.h cpu_info.h`), each
with doc comments covering shapes, layouts, ownership, thread-safety, error behaviour and the
numerical contracts. A header contract test includes its header first and exercises at least one
declaration; a follow-up commit keeps that property explicit (`IncludeBlocks: Preserve`).

Implemented in Epic 0: `dtype_size`, `bf16_to_f32` (exact bit shift), `backend_name`,
`parse_backend`, `resolve_auto`, the serial `ThreadPool` (the caller runs the whole range; the
partitioning contract matches the final thread pool), naive f32 `ref` kernels for all ten
`KernelTable` entries, the q8 helpers `Q8Matrix::view()` and `dequantize_row_q8`, `Rng`
(xoshiro256** seeded through SplitMix64, checked against reference values), and the kernel
registry. `resolve_auto()` returns the fastest backend whose table is complete and runnable, so
`Backend::Auto` stays usable while the hardware tables are still placeholders.

Every other declared function throws `Error("not implemented: <qualified name>")`. The kernel
registry returns `nullptr` for a backend that is not compiled in, whose f32 entries are not all
filled, or that the CPU does not support (AVX2 requires CPUID AVX2+FMA). The `neon`, `accelerate`
and `avx2` tables exist with the correct names and null entries and never alias `ref`. The CLI
prints `uinfer 0.1.0` for `--version` and `uinfer: <cmd>: not implemented` (exit 2) for any
subcommand; `uinfer_micro_bench` contains one trivial reference-dot benchmark.

### Fixtures

`tests/fixtures/tiny-qwen2/` is a random-weight Qwen2 model (hidden 64, intermediate 128, 2 layers,
4 query heads, 2 KV heads, head_dim 16, vocab 512, tied embeddings, deliberately large q/k/v
biases, seed 1234) with `config.json`, BF16 `model.safetensors`, `golden_logits.npy`,
`golden_hidden.npy`, `golden_ids.json` and per-tensor f32 `.npy` dumps. Weights are bf16-rounded
before the f32 goldens are computed, so the goldens match what the loader sees after BF16 to F32
conversion; goldens come from PyTorch fp32 on CPU with eager attention and deterministic
algorithms. `python/uinfer_validate/make_tiny_model.py --check` rebuilds and compares in memory.

`tests/fixtures/wikitext2_test_excerpt.txt` is the shortest prefix (8,192+ tokens, 344 lines) of
the WikiText-2-raw test split, committed with a manifest (source revision, sha256s, character
range, token counts, tokenizer identity) and `LICENSE.wikitext2.txt` (CC BY-SA 3.0). Only the test
split is used for evaluation. `scripts/models.lock` pins the real checkpoints (Qwen2.5-0.5B and
-Instruct) by revision and per-file sha256 for `scripts/fetch_model.sh`; no test or CI job
downloads them.

### Thresholds

`python/uinfer_validate/thresholds.py` is the single source of truth for the numeric gates (33
named constants covering the Phase 1 gates plus every later-phase gate fixed in the requirements
so far: parity, greedy margin, perplexity, int8 quality, kernel tolerances, determinism, load/RSS
budgets, benchmark gates, and the int8-dot, bf16, GPTQ, batch, speculative, Metal and VibeVoice
gates recorded in advance). `scripts/gen_thresholds.py` mirrors them into `tests/thresholds.h`
with `repr()` precision; `--check` fails when the committed header is stale and is part of the
`lint` job, so the two files cannot drift.

### CI

`.github/workflows/ci.yml` runs on GitHub's hosted runners: for every pull request that is not a
draft, again on every push to it, on every push to `main`, and by hand. A new push cancels the
previous run of the same pull request; a run on `main` is never cancelled. The C++ jobs share
`.github/actions/native-setup`, which installs the build tools and restores two caches: the pinned
dependency sources, keyed by the hash of `cmake/Dependencies.cmake`, and one ccache per job. Each job
calls a script under `scripts/ci/` that can also be run by hand:

| Check | Machine | Runs |
|---|---|---|
| `build-test` | `macos-latest` | `scripts/ci/build-test.sh`: `cmake --preset release`, build, `ctest --preset release`, `check_no_foreign_kernels.sh build/release` |
| `sanitizers` | `ubuntu-24.04-arm` | `scripts/ci/sanitizers.sh`: the `linux-asan` preset end to end; `macos-sanitizers.yml` runs the `asan` preset on `macos-latest` every night (optional) |
| `tsan` | `ubuntu-24.04-arm` | `scripts/ci/tsan.sh`: the `linux-tsan` preset end to end; `macos-sanitizers.yml` runs the `tsan` preset on `macos-latest` every night (optional) |
| `avx2-x86_64` | `ubuntu-latest` | `scripts/ci/avx2-x86_64-linux.sh`: the `linux-x64` preset, natively. On a Mac, `scripts/ci/avx2-x86_64.sh` tests the same backend with the `x86_64-rosetta` preset; the test binaries run under Rosetta 2 (ctest itself is a native arm64 binary, so it is not prefixed with `arch -x86_64`) |
| `linux-arm64` | `ubuntu-24.04-arm` | `scripts/ci/linux-arm64.sh`: the `linux-arm64` preset, natively. On a Mac the same script builds and tests in an arm64 Ubuntu 24.04 container built from `scripts/ci/Dockerfile.linux-arm64`, with a mounted dependency cache and no root-owned files left behind |
| `python` | `ubuntu-latest` | `scripts/ci/python.sh`: `uv sync --project python --frozen` then `pytest python/tests -q` (no model downloads) |
| `lint` | `ubuntu-latest` | `scripts/ci/lint.sh`: clang-format 23.1.3 from the locked dev group on every tracked C/C++ file, `gen_thresholds.py --check`, `check_no_foreign_kernels.sh --source-only`, and `uinfer-report --check` once there is a README |
| `required` | `ubuntu-latest` | fails unless all seven jobs above succeeded, so a skipped or cancelled job cannot pass for a green one |
| `metal` (nightly, optional) | `macos-latest` | `scripts/ci/metal.sh`, run by `macos-sanitizers.yml`: the `release-metal` preset and its device tests; fails if every one was skipped |

`model-parity.yml` is deliberately not required. It runs every night and by hand on `macos-latest`:
it builds the release preset, fetches and verifies the pinned models (cached by the hash of
`scripts/models.lock`), produces the PyTorch reference logits, and runs
`uinfer-parity --check logits,greedy,ppl,int8` on the `neon`, `ref` and `accelerate` backends.

### Local verification

Commands and summarized results on the main state of that time (a later run lists more tests). The
`openmp` preset needs `brew install libomp`. `macos-sanitizers.yml` repeats `debug`, `openmp` and
`x86_64-rosetta` on `macos-latest` every night, since no pull request uses them:

```
cmake --preset release        && cmake --build --preset release        && ctest --preset release        # 19/19 passed
cmake --preset debug          && cmake --build --preset debug          && ctest --preset debug          # 19/19 passed
cmake --preset asan           && cmake --build --preset asan           && ctest --preset asan           # 19/19 passed
cmake --preset tsan           && cmake --build --preset tsan           && ctest --preset tsan           # 19/19 passed
cmake --preset x86_64-rosetta && cmake --build --preset x86_64-rosetta && ctest --preset x86_64-rosetta # 19/19 passed
cmake --preset openmp         && cmake --build --preset openmp         && ctest --preset openmp         # 19/19 passed
docker run --rm --platform linux/arm64 -v "$PWD":/src:ro ubuntu:24.04 ... linux-arm64                  # 19/19 passed
uv sync --project python --frozen && uv run --project python pytest python/tests -q                    # 23 passed
uv run --project python clang-format --dry-run --Werror $(git ls-files '*.c' '*.cc' '*.cpp' '*.h' '*.hpp' '*.cxx')
uv run --project python python scripts/gen_thresholds.py --check     # "thresholds.h up to date"
./scripts/check_no_foreign_kernels.sh build/release                  # OK (no foreign symbols)
./scripts/check_no_foreign_kernels.sh --source-only                  # OK
file build/x86_64-rosetta/bin/uinfer                                 # Mach-O 64-bit executable x86_64
```

## Key decisions and reasoning

- **Target architecture from `CMAKE_OSX_ARCHITECTURES`, not `CMAKE_SYSTEM_PROCESSOR`** (#9): on
  macOS the latter stays `arm64` for the x86_64 cross build, which would have selected the NEON
  backend inside the Rosetta build. Multi-architecture (universal) builds are rejected.
- **`CMAKE_CXX_SCAN_FOR_MODULES OFF`** (#9): Ubuntu 24.04's CMake 3.28 with clang and Ninja enables
  C++20 module dependency scanning, which needs `clang-scan-deps`; the project uses no modules.
- **Plain `ctest` in the Rosetta script** (#15): Homebrew's ctest is an arm64-only binary, so
  `arch -x86_64 ctest` cannot run; ctest only launches the test binaries, and the x86_64 test
  binaries run under Rosetta automatically. The reasoning is recorded in
  `scripts/ci/avx2-x86_64.sh`.
- **Per-directory `CONFIGURE_DEPENDS` globs** (#9): adding source files does not require editing
  any CMake file, and the root file never changes.
- **State declared with the frozen headers** (#11): every class declares the members its final
  implementation needs (pimpl for `SafetensorsFile`, `Tokenizer`, `ThreadPool`, `Qwen2Model`;
  concrete members for `KVCache`, `Rng`, `Sampler`, `StreamDecoder`), so the headers can stay
  frozen while the bodies land later.
- **`Rng` implemented in Epic 0** (#11): seeding and output are fully specified (SplitMix64 +
  xoshiro256**, `(next_u64() >> 11) * 0x1.0p-53`), the state must live in the frozen header, and
  reference outputs lock the implementation.
- **`resolve_auto()` picks the fastest completable backend** (#11): identical to the final rule
  (neon, then avx2, then ref) once the hardware tables are filled; while they are placeholders it
  returns `ref` rather than an unusable table, so `Backend::Auto` works from day one.
- **`IncludeBlocks: Preserve` in `.clang-format`** (#11): with the default regrouping, the
  formatter moved the GoogleTest include above the tested header in the contract tests, breaking
  the "includes its header first" property the tests exist to enforce.
- **Fixtures are deterministic and offline** (#10): the tiny model uses a platform-independent
  generator with a committed seed and bf16 rounding before the goldens; the excerpt is checkable
  against its manifest; no test reads the network or `models/`.
- **Thresholds generated, never hand-edited** (#8): Python constants are the source of truth and
  the C++ header is generated; the `lint` job fails on drift.
- **CI check names describe purpose, not runner** (#15), so the ruleset survives the switch to
  hosted runners; per-job scripts keep the workflow thin and runnable by hand.

## Interfaces for future epics

The headers in `include/uinfer/` are the contract between modules and are frozen after Epic 0;
interface changes go through a separate approved interface change. `src/kernels/registry.cpp` is
pre-wired and is not edited by backend work. `tests/fixtures/` is written per module under its
own subdirectory. The Phase 1 runs consume the following:

| Module group | Implements (stub files exist today) | Owns |
|---|---|---|
| Weights I/O | `SafetensorsFile`, `ModelConfig::from_json`, `bf16_to_f32`, `write_npy_f32`, `read_npy_f32` in `src/io/` | `src/io/*`, `tests/io/*` |
| Tokenizer | `Tokenizer`, `Tokenizer::StreamDecoder` in `src/tokenizer/` | `src/tokenizer/*`, `tests/tokenizer/*`, `python/uinfer_validate/tokenizer_golden.py`, `tests/fixtures/tokenizer/*`, `tests/fixtures/qwen2.5-tokenizer/*` |
| Reference kernels + model | `src/kernels/ref/*`, `Weights`, `KVCache`, RoPE tables, `Qwen2Model::forward` | `src/kernels/ref/*`, `src/model/*`, `tests/model/*`, `tests/kernels/ref_test.cpp` |
| NEON + Accelerate kernels | `neon_kernels()`, `accelerate_kernels()` in `src/kernels/neon/`, `src/kernels/accelerate/` | those directories, `tests/kernels/backend_param_test.cpp` |
| AVX2 kernels + Rosetta | `avx2_kernels()` in `src/kernels/avx2/`, x86 part of `CpuInfo` | `src/kernels/avx2/*`, the preset `x86_64-rosetta`, `tests/kernels/*` (x86 cases) |
| Runtime | `ThreadPool` (full pool), `Sampler`, `Rng` wiring in `src/runtime/` | `src/runtime/{threadpool,sampler,rng}.cpp`, `tests/runtime/*` |
| Validation + benchmark harness (Python) | `uinfer-parity`, `uinfer-bench`, `uinfer-report` in `python/uinfer_validate/` | `python/uinfer_validate/{golden_logits,parity,ppl_ref,bench_*,report,trace_top}.py`, `python/tests/*`, `scripts/build_llamacpp.sh`, `bench/llamacpp.lock` |
| Int8 quantization | `quantize_rows_q8`, the int8 load path (`Weights::quantize_q8`), `gemv_q8`/`gemm_q8` entries | `src/quant/*`, `tests/quant/*`, new `q8_*.cpp` files under `src/kernels/{ref,neon,avx2}/` |
| CLI + generation | `uinfer run/chat/bench/dump-logits/ppl/info`, generation loop, ChatML template | `tools/uinfer/*`, `src/runtime/{generate,chat_template}.cpp`, `tests/runtime/chat_template_test.cpp`, `demo/chat.tape` |
| Microbench + profiling | `uinfer_micro_bench` benchmarks, `scripts/profile.sh` | `bench/micro/*`, `scripts/profile.sh` |

Python dependencies for all Phase 1 work are already in `python/pyproject.toml` and `uv.lock`
(torch 2.14.1, transformers 5.20.1, tokenizers 0.23.3, safetensors 0.8.0, numpy 2.5.4, pyarrow
26.0.0, matplotlib 3.11.2, huggingface_hub 2.2.0, jinja2 3.1.6; dev: pytest 9.1.1, clang-format
23.1.3). On Linux, torch resolves from the PyTorch CPU index, so the lock contains no CUDA wheels.
Any later dependency addition is a dedicated change to the lockfile.

## Deviations from the plan

- `src/io/tensor.cpp` was added for `dtype_size`; the planned file list had no home for it (#11).
- `Rng` is implemented rather than stubbed (#11, reasoning above).
- `resolve_auto()` returns the fastest available backend rather than an unavailable hardware
  backend while the hardware tables are placeholders (#11).
- The Rosetta script uses plain `ctest` instead of `arch -x86_64 ctest`, which cannot execute an
  arm64-only Homebrew ctest (#15; documented in `scripts/ci/avx2-x86_64.sh`).
- `IncludeBlocks: Preserve` was added to `.clang-format` to keep the header-first contract tests
  intact under formatting (#11).
- `linux-amd64-qemu` is reserved and not defined; `linux-x64` is defined but not exercised locally
  (at the time there was no x86_64 Linux runner; the `avx2-x86_64` job uses it now) (#9, #15).
- `src/model/rope_table.cpp`, `src/runtime/generate.cpp` and `src/runtime/chat_template.cpp` are
  committed empty: no public declaration lives there yet, and their owners fill them (#11).
- `Contract.StubsThrowNotImplemented` is an Epic 0 state test and shrinks as implementations land
  (#11).

## Known limitations and deferred items

- The `neon`, `accelerate` and `avx2` tables contain null entries, so `kernels_for()` returns
  `nullptr` for them; only `ref` is usable until the SIMD backends land (#11).
- Nearly every public function is a stub that throws `not implemented`; `Loader`, tokenizer,
  forward pass, sampler, full thread pool, int8 quantization and the Python harnesses are all
  deferred to Phase 1 work (#11, #8).
- The Qwen `tokenizer.json` fixture and the tokenizer golden and fuzz corpora are not committed
  yet; they belong to the tokenizer module, and the tiny fixture only needs the C++ side
  (#10).
- `CpuInfo::get()` is a stub; until it lands, CPU feature queries are limited to what the registry
  needs for AVX2 selection (#11).
- The `openmp` preset only configures and builds; no translation unit uses OpenMP pragmas yet
  (#9).
- The foreign-kernel symbol checks currently pass over the empty SIMD objects; they become
  meaningful when the NEON/AVX2 code lands (#15).
- No real-model parity, perplexity, benchmark or profiling exists yet; the real checkpoints are
  pinned in `scripts/models.lock` but are never downloaded by tests or required CI (#10, #15).
- `model-parity.yml` has no schedule yet and its entry points still exit 2 (#15).
- The README, benchmark reports and licensing summary sections are deferred to later epics; only
  the WikiText-2 attribution file is committed so far (#10).
