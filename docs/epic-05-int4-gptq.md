# Epic 05 — int4 weights with GPTQ

## Goal

Store the weights in 4 bits instead of 8. Decoding reads every weight once per token, so half the bytes mean
less waiting for memory. The price is accuracy: a code has only 16 values. Plain rounding to int4 raises the
perplexity of Qwen2.5-0.5B by more than a third, so the codes are chosen by GPTQ, which looks at the inputs
each layer really sees.

The limit was fixed before the work began: perplexity on the WikiText-2 test excerpt at most 1.10 times that
of f32 (`GPTQ_INT4_PPL_RATIO`).

| PR | Delivered |
|---|---|
| #107, #111 | Declarations of the int4 matrix, its kernels and its place in the `.uinfer` file |
| #124 | int4 rounding and packing in C++, with fixtures written by Python |
| #131 | `uinfer-gptq`: calibration, GPTQ, and a `.uinfer` file as output |
| #135 | Refinement after GPTQ, and an int8 embedding |
| #117, #123, #146 | int4 kernels for `ref`, `avx2` and `neon` |
| #140 | The model runs `int4` and `int4-rtn` |
| #158 | Quality check and speed gate |
| #160 | `--out` replaces nothing but `.uinfer` files |

## How to use it

```
./scripts/fetch_model.sh --with wikitext-train
uv run --project python uinfer-gptq --model models/Qwen2.5-0.5B --out models/Qwen2.5-0.5B/model-int4.uinfer
./build/release/bin/uinfer run --model models/Qwen2.5-0.5B/model-int4.uinfer --prompt "The capital of Canada is" -n 32
```

One run took 736 s with 4 threads and 5.8 GB of memory on an M-series Mac. The file is 321.6 MB (#135).
`--quant int4-rtn` rounds the weights while loading instead. It needs no preparation and exists for comparison.

## How it works

### The format

A code is a whole number from -8 to 7. Each run of 32, 64 or 128 columns of a row shares one scale, stored
as f16; 128 is the default. Two codes share a byte: the even column is in the low half, and a stored half `n`
means `n - 8`. `QMatrix4` in `include/uinfer/tensor.h` is the exact definition.

Weights are divided by the f16 scale that is stored, not by the exact one, so the rounding of the scale
doesn't add a second error.

### Choosing the codes (#131)

Rounding every weight to its nearest code keeps the weights close. What matters is that the layer's output
stays close, and some inputs count more than others. GPTQ measures that with `H = 2 X Xᵀ / n`, built from the
layer's inputs `X` on real text.

`uinfer-gptq` goes through the decoder one layer at a time:

1. Run 128 windows of 512 tokens from the WikiText-2 training text through the layer and add up `H` for each
   of its seven matrices.
2. Search the scale of every group. A scale smaller than `max|w| / 7` cuts off the largest weights but rounds
   all the others more finely. 31 candidates are tried.
3. Round one column at a time, the most important first. The error of each column is spread over the columns
   that are not fixed yet, where it does the least harm.
4. Refine the result (next section).
5. Run the layer again with its new weights. The next layer is then calibrated on the inputs it will really get.

A small amount, 1% of the mean of the diagonal of `H`, is added to the diagonal so that the matrix can be
inverted. A column whose input was always zero gets the code 0.

### Refinement (#135)

GPTQ fixes the scales before it knows the codes, and rounds a column before it knows the errors of the later
ones. `refine` fits them to each other afterwards, for at most 4 rounds: first the best scales for the codes
as they are (least squares), then the best value for every code given all the others. Both steps lower the
error that GPTQ lowers, and a fitted scale that makes it worse is not used.

### The kernels (#117, #123, #146)

int4 weights are multiplied with f32 activations. `ref` unpacks one code at a time. `avx2` copies a 32-bit
word into eight lanes and shifts each lane by its own amount. `neon` keeps the codes as they are and splits
the activations into int8 digits instead, as described in
[the Epic 04 record](epic-04-performance.md#decoding-on-neon-without-widening-the-weights-146).

## Results

Perplexity of Qwen2.5-0.5B on the 8,192-token test excerpt, in the engine on NEON (#158):

| Weights | Perplexity | Ratio to f32 |
|---|---|---|
| f32 | 20.2888 | 1 |
| **int4 with GPTQ, int8 embedding** | **22.0455** | **1.0866** |
| int4 by plain rounding, int8 embedding | 27.9252 | 1.3764 |

The numbers come from `uinfer-parity --check int4`, which needs `model-int4.uinfer` in the model folder or
`--int4-model FILE`. It printed `INT4 PASS gptq_ratio=1.0866 gptq_ppl=22.0455 rtn_ppl=27.9252`.

How the ratio came down, measured in PyTorch with f32 activations (#135). The held-out text is 128 windows from
training articles that no calibration window touches.

| Version | Held-out training text | Test excerpt |
|---|---|---|
| All int4, first version | 1.2313 | 1.2441 |
| All int4, searched scales | 1.1042 | not measured |
| All int4, refined | 1.0985 | 1.1066 |
| int4 layers, int8 embedding | 1.0781 | 1.0866 |

**No speed is claimed yet.** `uinfer-bench --phase 3 --check-gates` requires int4 decoding with 4 threads to be
faster than int8 in the same run. So far it has only run on a busy machine, and it failed there with 0.611
times the speed of int8 (#158). A run on an idle machine decides.

## Decisions

- **The embedding stays in int8.** It is also the output head, so its errors go straight into the logits. With an
  int4 embedding the best version reached 1.1066 and missed the limit; int8 costs 67 MB more.
- **The limit did not move.** The first version reached 1.2441, and it took three changes to the method to get
  under 1.10.
- **Calibration text and test text are kept apart.** `uinfer-gptq` refuses the test split by file name, by checksum
  and by content. The methods were compared on held-out training text, and each version was measured on the test
  excerpt at most once.
- **Written from the paper, without a quantization library.** The fast code gives the same codes and scales as a
  slow version written from the definition.
- **The arithmetic runs in float64 on the CPU,** also when `--device mps` runs the forward passes on the GPU.
- **An `int4` file is made once and only loaded afterwards.** The engine contains no GPTQ code. Asking for `int4`
  with a model folder is an error that says so.

## How it is checked

- `python/tests/test_gptq.py`: the slow version, both kinds of rounding, dead columns, refused test text, the bytes
  of the file, and that GPTQ beats plain rounding on random layers with correlated inputs.
- `Int4.NibbleOrder` reads a file written by Python and fails when the two halves of a byte are swapped.
- `Int4Rtn` compares the C++ rounding with Python bit for bit.
- `QuantKernels.GemvQ4*` and `QuantKernels.GemmQ4*` compare every backend with `ref`.
- `uinfer-parity --check int4` requires both the limit and a better result than plain rounding.

## Known limits

- Only the test excerpt and the held-out training text were measured, both from WikiText-2, and only with the base
  model.
- The perplexity in the engine was measured on NEON only.
- `accelerate` and `sme` have no int4 kernels.
- The quantizer keeps the whole f32 model in memory.

## References

- E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh: *GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers*, [arXiv:2210.17323](https://arxiv.org/abs/2210.17323).
