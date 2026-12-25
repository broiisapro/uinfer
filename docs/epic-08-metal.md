# Epic 08 — Metal backend

## Goal

Run the whole model on the GPU of an Apple silicon Mac with hand-written shaders, and keep the two properties
the CPU backends have: results that can be checked against a reference, and results that don't change when the
work is cut differently.

| PR | Delivered |
|---|---|
| #121 | `metal.h`, the option `UINFER_METAL`, the preset `release-metal`, and a pinned metal-cpp |
| #119 | The kernels and `MetalForward` |
| #152 | A nightly build and test on GitHub's Macs |
| #161 | More GPU threads per product and norm, and independent calls side by side |
| #164 | `--backend metal` in `run`, `chat`, `ppl`, `bench` and `dump-logits` |

## How to use it

```
cmake --preset release-metal && cmake --build --preset release-metal
ctest --preset release-metal -R Metal
./build/release-metal/bin/uinfer run --model models/Qwen2.5-0.5B --backend metal --quant int8 \
  --prompt "The capital of France is" -n 16
```

The shaders are a string (`metal_shaders.h`) that the system compiles when a kernel is first used, so no Metal
toolchain is needed. metal-cpp, Apple's C++ interface, is fetched only when the option is on. A build without it
has no Metal: `metal_available()` is false, and `--backend metal` ends with `metal backend unavailable: …`
before it reads the model.

## How it works

### A forward pass, not a kernel table

The CPU backends fill a `KernelTable`, and the model calls one kernel after the other. On a GPU every call would
have to wait for the one before and copy data both ways. So `MetalForward` runs the whole forward pass itself:

- **Weights** are copied to GPU buffers once, in the format they were loaded in: f32, bf16 or int8 with one scale
  per row. Another format is an error that names it.
- **The KV cache** lives in GPU buffers. One `MetalForward` holds one sequence. `truncate` only lowers the number of
  valid positions.
- **One command buffer** covers up to 128 tokens through all layers. A longer prompt runs in pieces, which limits
  the memory for intermediate results.
- **The CPU** only looks up the token embeddings and copies the logits out. It can read the GPU's buffers directly,
  because both share their memory.

### The kernels

| Kernel | How the work is divided |
|---|---|
| `matmul` (f32, f16, bf16, int8) | one SIMD group per tile of 4 tokens by 4 weight rows; the threads share the columns |
| `rmsnorm` | one SIMD group per token |
| `rope` | one thread per pair of values; writes keys and values straight into the cache |
| `attention` | one SIMD group per query head and token; the threads share the cached positions |
| `silu_mul`, `add` | one thread per value |

A SIMD group is a set of threads that run in step and can exchange values directly.

`attention` computes the scores twice, once for their maximum and once for the softmax, so it stores nothing in
between. `rmsnorm` divides by the largest element first, so that squares neither overflow nor vanish.

### Results that don't depend on the cut

Fast math is off, and `matmul` and `rmsnorm` join the threads' sums pairwise in an order fixed by the thread's
index. Each output is thus added in the same order in a large tile, a small one or alone. That is why a prompt
gives the same bits in one piece or in several, and after going back with `truncate`.

### Side by side where it is safe (#161)

Calls in a command buffer may overlap, and a memory barrier before each one makes it wait for those before it.
Three groups need no barrier between their members: the query, key and value products; their rotations; and the
MLP's gate and up products. `Pass::independent()` marks them.

The same change gave each product tile and each norm a SIMD group of its own. Before, one thread computed four rows
of a product, and a single thread computed a whole norm, which left most of the GPU idle while decoding.

### Inside the model (#164)

`Qwen2Model` hands its calls to a `MetalSession`, which owns the `MetalForward`. The caller's `KVCache` only counts
positions, because the keys and values are on the GPU. The session remembers `KVCache::id()`, so another cache, or a
copy, can't continue a sequence that isn't its own; that is an error.

## Results

Qwen2.5-0.5B on an M5 GPU, 200 positions, against the same weights computed in double precision (#161). The top
token was the same at all 200 positions.

| Largest difference in any logit | f32 | int8 |
|---|---|---|
| Metal | 0.000077 | 0.000141 |
| NEON, whole prompt at once | 0.000569 | 0.000281 |
| NEON, one token at a time | 0.000105 | 0.000088 |

**Against PyTorch,** through the whole program with `--backend metal`, f32 (#164): the largest difference of a logit was
0.000298, with a limit of 0.01 (`METAL_MAX_ABS`). The top token was the same at every position, and greedy decoding gave
the same tokens for all three prompts. With int8 the perplexity was 1.0028 times that of f32, as on the CPU.

**No speed is claimed yet.** So far it was only measured on a busy machine. `uinfer-bench --suite metal`
compares it with llama.cpp and PyTorch on the same GPU (#172). That needs an idle machine.

## How it is checked

- `Metal.KernelsMatchRef` compares each kernel with the scalar reference. In a scratch copy each of the six kernels
  was broken on purpose, and its own test failed every time (#119).
- `MetalModel.ForwardMatchesRef` runs the tiny model against the reference, `StepsMatchOnePass` and
  `TruncateMatchesFreshRun` compare bits.
- `MetalDevice.CallsSeeTheResultsBeforeThem` runs a long product and then a sum that reads it. Without the barrier the
  same calls gave wrong results in 20 of 20 runs (#161).
- `MetalSession.RunsLikeAProcessorBackend` and `MetalSession.OnlyTheCacheThatStartedGoesOn` check the connection to
  the model.
- `macos-sanitizers.yml` builds and tests the backend every night. The job fails when no test found a usable GPU, so
  a green run means that they ran.

## Known limits

- `serve`, `dump-hidden`, batches and paged caches don't support it.
- `--backend auto` never chooses it.
- Pull requests don't build it; only the nightly job does.
- The int4, grouped int8 and int8-dot formats don't run on it, and one model holds one sequence.
- `head_dim` can be at most 256.
- The accuracy was measured on an M5 only.
- The weights exist twice until the caller frees its copy.
