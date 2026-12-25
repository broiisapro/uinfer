#include "draft.h"

#include <chrono>
#include <string>

#include <uinfer/rng.h>

#include "../../src/model/weight_format.h"
#include "../../src/spec/speculative_internal.h"

namespace uinfer::cli {

std::optional<DraftOptions> ParseDraftOptions(const CommandLine& command_line,
                                              const ModelOptions& target) {
  const std::optional<std::string> path = command_line.Find("draft");
  const std::optional<std::string> quant = command_line.Find("draft-quant");
  const std::optional<std::string> k = command_line.Find("spec-k");
  if (!path.has_value()) {
    if (quant.has_value() || k.has_value()) {
      throw UsageError(std::string("option '--") + (k.has_value() ? "spec-k" : "draft-quant") +
                       "' needs '--draft'");
    }
    return std::nullopt;
  }
  DraftOptions options;
  options.model = target;
  options.model.model = *path;
  options.model.quant = LoadOptions::Quant::F32;
  if (quant.has_value()) {
    options.model.quant = ParseQuantOption(*quant, "--draft-quant");
  } else if (detail::IsUinferFile(options.model.model)) {
    options.model.quant = detail::ReadUinferQuant(options.model.model);
  }
  if (options.model.quant != LoadOptions::Quant::F32 &&
      options.model.backend == Backend::Accelerate) {
    throw UsageError(std::string("a draft model with ") + quant_name(options.model.quant) +
                     " weights is not supported by the accelerate backend (it runs f32 only)");
  }
  if (k.has_value()) {
    options.k = ParseCount(*k, "--spec-k", 1);
  }
  return options;
}

GenerateResult GenerateWithDraft(Qwen2Model& target, Qwen2Model& draft, KVCache& target_cache,
                                 KVCache& draft_cache, std::span<const int32_t> prompt,
                                 const GenerateOptions& options, int k, SpecStats& stats,
                                 const std::function<void(int32_t)>& on_token) {
  using Clock = std::chrono::steady_clock;
  std::optional<Clock::time_point> first_token;
  Clock::duration in_callback{};
  SpecOptions spec;
  spec.k = k;
  spec.stop_ids = options.stop_ids;
  spec.on_token = [&](int32_t token) {
    if (!first_token.has_value()) {
      first_token = Clock::now();
    }
    if (on_token) {
      const Clock::time_point call = Clock::now();
      on_token(token);
      in_callback += Clock::now() - call;
    }
  };
  Rng rng(options.sampler.seed);

  GenerateResult result;
  result.prompt_tokens = static_cast<int>(prompt.size());
  const Clock::time_point start = Clock::now();
  result.ids = detail::SpeculativeGenerate(
      target, draft, target_cache, draft_cache, prompt, options.max_new_tokens, options.sampler,
      [&rng] { return rng.next_double(); }, spec, &stats);
  const Clock::time_point end = Clock::now();
  // No token is reported when the very first one is a stop token.
  const Clock::time_point prefill_end = first_token.value_or(end);
  result.prefill_seconds = std::chrono::duration<double>(prefill_end - start).count();
  result.decode_seconds = std::chrono::duration<double>(end - prefill_end - in_callback).count();
  return result;
}

double AcceptanceRate(const SpecStats& stats) {
  return stats.proposed > 0
             ? static_cast<double>(stats.accepted) / static_cast<double>(stats.proposed)
             : 0.0;
}

}  // namespace uinfer::cli
