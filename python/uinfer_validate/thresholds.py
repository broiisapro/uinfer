"""Single source of truth for every numeric gate in the project.

Nothing else in the repository may define these numbers: `scripts/gen_thresholds.py`
mirrors this file into `tests/thresholds.h` (namespace `uinfer::thresholds`), which is
the only place the C++ code and tests read them from. CI fails if the two files
differ. Loosening a threshold is a human-approved product-scope decision.

Each constant is a plain float literal so the generator can copy it exactly
(`repr()` round-trips). Values are grouped by phase and each carries a comment
citing the requirement it gates.
"""

# ---------------------------------------------------------------------------
# Phase 1: correctness
# ---------------------------------------------------------------------------

# FR-1.18 logit parity: max |uinfer - HF| difference over all positions and backend runs, f32.
PARITY_MAX_ABS_F32 = 1e-3

# Tiny-model parity, stricter than FR-1.18: max |uinfer - golden| logit difference.
TINY_LOGITS_MAX_ABS = 1e-4

# Tiny-model parity, stricter than FR-1.18: max |uinfer - golden| hidden difference per layer.
TINY_HIDDEN_MAX_ABS = 1e-4

# FR-1.18 logit parity: required top-1 agreement with the HF fp32 distribution, percent.
PARITY_TOP1_PCT = 100.0

# FR-1.17 greedy parity: divergence tolerated if the HF top-2 margin at that step is below this.
GREEDY_MARGIN_EXCEPTION = 1e-3

# FR-1.19 perplexity: allowed relative difference vs HF fp32 on the WikiText-2 excerpt.
PPL_REL = 1e-3

# FR-1.21 int8 quality: maximum allowed int8/f32 perplexity ratio on the WikiText-2 excerpt.
INT8_PPL_RATIO = 1.03

# FR-1.21 int8 quality: min teacher-forced top-1 agreement between int8 and f32, percent.
INT8_TOP1_VS_F32_PCT = 95.0

# FR-1.22 kernels: max relative error of a backend kernel vs the scalar ref on random shapes.
KERNEL_REL_TOL = 1e-5

# FR-1.20 int8 kernels: max error of each backend's q8 kernel vs the dequantize-then-f32 ref.
INT8_KERNEL_REL_TOL = 1e-5

# FR-1.20 int8 quantization: max relative error per output row (catches column-wise scales).
INT8_ROW_REL_ERR = 0.01

# FR-1.12 causal attention: max |all_logits prefill - per-prefix logits| for a 16-token sequence.
CAUSAL_PREFILL_REL_TOL = 1e-5

# FR-1.13 KV cache: max |incremental decode - one-shot logits| on the tiny fixture model.
KV_INCREMENTAL_TINY_REL_TOL = 1e-5

# FR-1.13 KV cache: max |incremental decode - one-shot logits| on the real Qwen2.5-0.5B model.
KV_INCREMENTAL_REAL_REL_TOL = 1e-4

# NFR determinism: neon logits within this across runs and 1 vs 4 threads (ref is bit-exact).
DETERMINISM_NEON_LOGITS_TOL = 1e-6

# FR-1.15 sampler: minimum chi-square p-value for the 100k-sample distribution test.
CHISQUARE_P_MIN = 0.001

# ---------------------------------------------------------------------------
# Phase 1: performance and memory
# ---------------------------------------------------------------------------

# FR-1.28 performance gate: int8/neon decode tokens per second at tg128, 4 threads, on the M5.
GATE_INT8_TG128_T4_TOKS = 50.0

# FR-1.28 performance gate: minimum int8 decode speedup over f32 decode at 4 threads.
GATE_INT8_OVER_F32 = 2.0

# FR-1.28 reported (not gated) target: int8 tg128 t4 as a percent of llama.cpp Q8_0 tg128 t4.
INFO_INT8_VS_LLAMACPP_Q8_PCT = 50.0

# NFR benchmark hygiene: runs disagreeing by more than this relative spread are rerun.
BENCH_RERUN_SPREAD = 0.10

# NFR performance targets: maximum f32 model load time with a warm page cache, seconds.
LOAD_F32_MAX_S = 3.0

# NFR performance targets: maximum peak RSS for f32 at max_seq 2048, GB.
PEAK_RSS_F32_MAX_GB = 2.6

# NFR performance targets: maximum peak RSS for int8 weight-only at max_seq 2048, GB.
PEAK_RSS_INT8_MAX_GB = 1.0

# ---------------------------------------------------------------------------
# Later phases
# ---------------------------------------------------------------------------

# FR-2.1 W8A8 dot-product int8: maximum allowed perplexity ratio versus f32.
INT8DOT_PPL_RATIO = 1.04

# FR-2.3 bf16 weights: maximum |logit difference| versus the HF fp32 reference.
BF16_MAX_ABS = 5e-2

# FR-2.3 bf16 weights: minimum top-1 agreement with the HF fp32 distribution, percent.
BF16_TOP1_PCT = 99.0

# FR-2.3 bf16 kernels: max error vs the widen-to-f32 ref, relative to the size of the sum. Wider
# than KERNEL_REL_TOL because a backend may round the activations to bf16 too.
BF16_KERNEL_REL_TOL = 1e-2

# FR-2.4 prefill tiling: minimum pp128 f32/neon speedup over the Phase 1 GEMM.
PP128_F32_SPEEDUP_MIN = 1.5

# FR-2.7 roofline: min fraction of measured memory bandwidth reached by int8 decode at 4 threads.
ROOFLINE_FRACTION_INT8_T4 = 0.60

# FR-2.7 Phase 2 gate: minimum int8 tg128 t4 as a percentage of llama.cpp Q8_0 CPU tg128 t4.
GATE2_INT8_VS_LLAMACPP_Q8_PCT = 70.0

# FR-2.9 converted .uinfer model: maximum mmap load time, milliseconds.
UINFER_LOAD_MAX_MS = 1000.0

# FR-3.4 GPTQ int4: maximum allowed perplexity ratio versus f32.
GPTQ_INT4_PPL_RATIO = 1.10

# FR-4.2 batched decode: min aggregate decode throughput ratio of batch 8 over batch 1 (int8, t4).
BATCH8_OVER_BATCH1_MIN = 3.0

# FR-5.4 speculative decoding: min best-k speedup over target-only decode on the chat prompts.
SPEC_SPEEDUP_MIN = 1.30

# FR-6.2 Metal backend: maximum |logit difference| versus the HF fp32 reference.
METAL_MAX_ABS = 1e-2

# FR-7.2 VibeVoice-Realtime LM backbone: max |hidden-state diff| vs the official implementation.
HIDDEN_MAX_ABS = 1e-3
