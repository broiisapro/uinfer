#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/sampler.h>

namespace uinfer {

/// Parameters of one generation run.
struct GenerateOptions {
  /// Maximum number of tokens to generate (>= 1).
  int max_new_tokens = 1;
  /// Sampling configuration; temperature <= 0 means greedy.
  SamplerConfig sampler;
  /// Stop token ids. A sampled stop token is included in the result but is not
  /// passed to the token callback.
  std::vector<int32_t> stop_ids;
  /// When not null, every sampled step's logits (vocab floats) are appended;
  /// the determinism tests use this to compare runs exactly.
  std::vector<std::vector<float>>* logits = nullptr;
};

/// Result of one generation run.
struct GenerateResult {
  /// Generated ids in order, including a stop token when one was sampled.
  std::vector<int32_t> ids;
  /// Number of prompt tokens prefilled.
  int prompt_tokens = 0;
  /// Wall time of the single prefill forward pass, seconds.
  double prefill_seconds = 0.0;
  /// Summed wall time of the decode forward passes, seconds. The pass that
  /// produced the first generated token is the prefill and is not counted.
  double decode_seconds = 0.0;
};

/// Prefills `prompt` at the current KV cache boundary in one forward pass
/// (n > 1 uses the GEMM kernels), then decodes one token per forward pass.
/// Stops after `max_new_tokens` tokens or when a stop id is sampled. Throws
/// Error when the prompt is empty, the cache cannot hold the whole run
/// (prompt plus every token that needs a forward pass), the model rejects a
/// token, or the cache is not positioned at `pos0 = cache.size()`.
GenerateResult Generate(Qwen2Model& model, KVCache& cache, std::span<const int32_t> prompt,
                        const GenerateOptions& options,
                        const std::function<void(int32_t)>& on_token = {});

/// The exact stderr summary line from FR-1.16, with one decimal for both
/// throughputs. Decode tok/s excludes the first generated token.
std::string FormatSummaryLine(const GenerateResult& result, std::string_view backend,
                              std::string_view quant, int threads);

}  // namespace uinfer
