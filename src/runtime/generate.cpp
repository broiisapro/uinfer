#include "generate_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/error.h>

namespace uinfer {
namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

bool IsStopToken(int32_t token, const std::vector<int32_t>& stop_ids) {
  return std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end();
}

}  // namespace

GenerateResult Generate(Qwen2Model& model, KVCache& cache, std::span<const int32_t> prompt,
                        const GenerateOptions& options,
                        const std::function<void(int32_t)>& on_token) {
  if (prompt.empty()) {
    throw Error("Generate: prompt must contain at least one token");
  }
  if (options.max_new_tokens < 1) {
    throw Error("Generate: max_new_tokens must be >= 1, got " +
                std::to_string(options.max_new_tokens));
  }

  const int64_t prompt_tokens = static_cast<int64_t>(prompt.size());
  const int64_t positions_needed = prompt_tokens + static_cast<int64_t>(options.max_new_tokens) - 1;
  const int64_t max_seq = cache.max_seq();
  if (prompt_tokens > max_seq) {
    throw Error("Generate: " + std::to_string(prompt_tokens) +
                " prompt tokens exceed the KV cache capacity " + std::to_string(max_seq));
  }
  if (positions_needed > max_seq) {
    throw Error("Generate: " + std::to_string(prompt_tokens) + " prompt tokens and " +
                std::to_string(options.max_new_tokens) + " generated tokens need " +
                std::to_string(positions_needed) + " positions, but max_seq is " +
                std::to_string(max_seq));
  }

  GenerateResult result;
  result.prompt_tokens = static_cast<int>(prompt.size());
  const int vocab = model.config().vocab;
  std::vector<float> logits(static_cast<size_t>(vocab));
  Sampler sampler(options.sampler);
  const int pos0 = cache.size();
  int next_position = pos0 + static_cast<int>(prompt.size());

  const Clock::time_point prefill_start = Clock::now();
  model.forward(prompt, pos0, cache, logits, false);
  result.prefill_seconds = SecondsSince(prefill_start, Clock::now());

  while (true) {
    if (options.logits != nullptr) {
      options.logits->push_back(logits);
    }
    const int32_t token = sampler.sample(logits);
    result.ids.push_back(token);
    if (IsStopToken(token, options.stop_ids)) {
      break;
    }
    if (on_token) {
      on_token(token);
    }
    if (static_cast<int>(result.ids.size()) >= options.max_new_tokens) {
      break;
    }
    const Clock::time_point decode_start = Clock::now();
    model.forward(std::span<const int32_t>(&token, 1), next_position, cache, logits, false);
    result.decode_seconds += SecondsSince(decode_start, Clock::now());
    ++next_position;
  }
  return result;
}

std::string FormatSummaryLine(const GenerateResult& result, std::string_view backend,
                              std::string_view quant, int threads) {
  const double prefill_tps =
      result.prefill_seconds > 0.0
          ? static_cast<double>(result.prompt_tokens) / result.prefill_seconds
          : 0.0;
  const int decode_tokens = result.ids.empty() ? 0 : static_cast<int>(result.ids.size()) - 1;
  const double decode_tps = result.decode_seconds > 0.0
                                ? static_cast<double>(decode_tokens) / result.decode_seconds
                                : 0.0;
  char buffer[256] = {};
  std::snprintf(buffer, sizeof(buffer),
                "[uinfer] prompt=%d tok (%.1f tok/s) gen=%d tok (%.1f tok/s) backend=%.*s "
                "quant=%.*s threads=%d",
                result.prompt_tokens, prefill_tps, static_cast<int>(result.ids.size()), decode_tps,
                static_cast<int>(backend.size()), backend.data(), static_cast<int>(quant.size()),
                quant.data(), threads);
  return buffer;
}

}  // namespace uinfer
