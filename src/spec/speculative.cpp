#include <uinfer/speculative.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

#include <uinfer/error.h>
#include <uinfer/rng.h>

#include "acceptance.h"
#include "speculative_internal.h"

namespace uinfer {
namespace detail {
namespace {

void ValidateModelsAndPrompt(const Qwen2Model& target, const Qwen2Model& draft,
                             std::span<const int32_t> prompt) {
  if (prompt.empty()) {
    throw Error("speculative_generate: prompt must contain at least one token");
  }
  if (target.config().vocab != draft.config().vocab) {
    throw Error("speculative_generate: vocabulary sizes differ: target " +
                std::to_string(target.config().vocab) + ", draft " +
                std::to_string(draft.config().vocab));
  }
}

void ValidateRequest(const Qwen2Model& target, const Qwen2Model& draft,
                     std::span<const int32_t> prompt, int n_new, const SpecOptions& options) {
  if (options.k < 1) {
    throw Error("speculative_generate: k must be >= 1, got " + std::to_string(options.k));
  }
  if (n_new < 1) {
    throw Error("speculative_generate: n_new must be >= 1, got " + std::to_string(n_new));
  }
  ValidateModelsAndPrompt(target, draft, prompt);
}

// Positions a whole run occupies: every token but the last generated one is
// processed.
int64_t PositionsNeeded(std::span<const int32_t> prompt, int n_new) {
  return static_cast<int64_t>(prompt.size()) + n_new - 1;
}

void RequirePositions(std::span<const int32_t> prompt, int n_new, int limit, const char* role) {
  const int64_t needed = PositionsNeeded(prompt, n_new);
  if (needed > limit) {
    throw Error("speculative_generate: " + std::to_string(prompt.size()) + " prompt tokens and " +
                std::to_string(n_new) + " generated tokens need " + std::to_string(needed) +
                " positions, but the " + role + " context limit is " + std::to_string(limit));
  }
}

}  // namespace

SpeculativeDecoder::SpeculativeDecoder(Qwen2Model& target, Qwen2Model& draft, KVCache& target_cache,
                                       KVCache& draft_cache, std::span<const int32_t> prompt,
                                       const SamplerConfig& sampler, std::vector<int32_t> stop_ids,
                                       UniformSource uniform)
    : target_(target),
      draft_(draft),
      target_cache_(target_cache),
      draft_cache_(draft_cache),
      sampler_(sampler),
      stop_ids_(std::move(stop_ids)),
      uniform_(std::move(uniform)),
      tokens_(prompt.begin(), prompt.end()),
      draft_logits_(static_cast<size_t>(draft.config().vocab)),
      target_logits_(static_cast<size_t>(target.config().vocab)) {
  ValidateModelsAndPrompt(target, draft, prompt);
  if (target_cache_.size() != 0 || draft_cache_.size() != 0) {
    throw Error("speculative_generate: both caches must be empty");
  }
  // Both read the prompt here, before the first token is known. Leaving the
  // draft's part to the first round would count it as time spent generating.
  draft_.forward(prompt, 0, draft_cache_, draft_logits_);
  target_.forward(prompt, 0, target_cache_, target_logits_);
  tokens_.push_back(SampleIndex(TargetProbabilities(0), uniform_()));
}

bool SpeculativeDecoder::IsStop(int32_t token) const {
  return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
}

std::vector<double> SpeculativeDecoder::TargetProbabilities(size_t row) const {
  const size_t vocab = static_cast<size_t>(target_.config().vocab);
  return ProcessedProbabilities(std::span<const float>(target_logits_).subspan(row * vocab, vocab),
                                sampler_);
}

// Each step feeds the draft every token its cache is missing: the backlog
// first, then one proposal at a time. The last proposal is sampled but not
// processed.
void SpeculativeDecoder::Propose(int k) {
  proposals_.clear();
  draft_probabilities_.clear();
  std::span<const int32_t> input =
      std::span<const int32_t>(tokens_).subspan(static_cast<size_t>(draft_cache_.size()));
  int32_t newest = 0;
  for (int i = 0; i < k; ++i) {
    draft_.forward(input, draft_cache_.size(), draft_cache_, draft_logits_);
    draft_probabilities_.push_back(ProcessedProbabilities(draft_logits_, sampler_));
    newest = SampleIndex(draft_probabilities_.back(), uniform_());
    proposals_.push_back(newest);
    if (IsStop(newest)) {
      break;
    }
    input = std::span<const int32_t>(&newest, 1);
  }
}

RoundResult SpeculativeDecoder::round(int k) {
  if (k < 0) {
    throw Error("speculative_generate: a round needs k >= 0, got " + std::to_string(k));
  }
  if (finished()) {
    throw Error("speculative_generate: the sequence already ended with a stop token");
  }
  // Whatever happens, both caches end up with exactly the tokens before the newest
  // one: rejected proposals are dropped, and so is everything a pass that failed
  // left behind. When every proposal was accepted the draft cache is already
  // shorter than that, because the draft never processed its last proposal.
  const auto roll_back = [this] {
    const int processed = static_cast<int>(tokens_.size()) - 1;
    target_cache_.truncate(std::min(target_cache_.size(), processed));
    draft_cache_.truncate(std::min(draft_cache_.size(), processed));
  };
  try {
    const RoundResult result = ProposeAndVerify(k);
    roll_back();
    return result;
  } catch (...) {
    roll_back();
    throw;
  }
}

RoundResult SpeculativeDecoder::ProposeAndVerify(int k) {
  Propose(k);

  // The target processes the pending token and all proposals in one pass. Row i
  // is its distribution for the token after i accepted proposals.
  std::vector<int32_t> input = {tokens_.back()};
  input.insert(input.end(), proposals_.begin(), proposals_.end());
  target_logits_.resize(input.size() * static_cast<size_t>(target_.config().vocab));
  target_.forward(input, target_cache_.size(), target_cache_, target_logits_, true);

  size_t accepted = 0;
  bool rejected = false;
  while (accepted < proposals_.size() && !rejected) {
    const double accept_uniform = uniform_();
    const double residual_uniform = uniform_();
    const Verdict verdict =
        VerifyProposal(TargetProbabilities(accepted), draft_probabilities_[accepted],
                       proposals_[accepted], accept_uniform, residual_uniform);
    tokens_.push_back(verdict.token);
    if (verdict.accepted) {
      ++accepted;
    } else {
      rejected = true;
    }
  }
  if (!rejected && !finished()) {
    tokens_.push_back(SampleIndex(TargetProbabilities(accepted), uniform_()));
  }
  return {.proposed = static_cast<int>(proposals_.size()), .accepted = static_cast<int>(accepted)};
}

std::vector<int32_t> SpeculativeGenerate(Qwen2Model& target, Qwen2Model& draft,
                                         KVCache& target_cache, KVCache& draft_cache,
                                         std::span<const int32_t> prompt, int n_new,
                                         const SamplerConfig& sampler, UniformSource uniform,
                                         const SpecOptions& options, SpecStats* stats) {
  ValidateRequest(target, draft, prompt, n_new, options);
  RequirePositions(prompt, n_new, std::min(target.config().max_pos, target_cache.max_seq()),
                   "target's");
  RequirePositions(prompt, n_new, std::min(draft.config().max_pos, draft_cache.max_seq()),
                   "draft's");

  SpeculativeDecoder decoder(target, draft, target_cache, draft_cache, prompt, sampler,
                             options.stop_ids, std::move(uniform));
  SpecStats counts{.target_steps = 1};
  const std::vector<int32_t>& tokens = decoder.tokens();
  size_t reported = prompt.size();
  // Passes on the tokens appended since the last call. Only the newest token
  // can be a stop token.
  const auto report_new_tokens = [&] {
    for (; reported < tokens.size(); ++reported) {
      const bool is_stop = decoder.finished() && reported + 1 == tokens.size();
      if (options.on_token && !is_stop) {
        options.on_token(tokens[reported]);
      }
    }
  };

  report_new_tokens();
  const size_t final_length = prompt.size() + static_cast<size_t>(n_new);
  while (tokens.size() < final_length && !decoder.finished()) {
    // A round appends at most k + 1 tokens, so k stays below the number still
    // wanted. That also keeps both models inside the positions checked above.
    const int remaining = static_cast<int>(final_length - tokens.size());
    const RoundResult result = decoder.round(std::min(options.k, remaining - 1));
    counts.proposed += result.proposed;
    counts.accepted += result.accepted;
    ++counts.target_steps;
    report_new_tokens();
  }
  if (stats != nullptr) {
    *stats = counts;
  }
  return {tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()), tokens.end()};
}

}  // namespace detail

std::vector<int32_t> speculative_generate(Qwen2Model& target, Qwen2Model& draft,
                                          std::span<const int32_t> prompt, int n_new,
                                          const SamplerConfig& sampler, const SpecOptions& options,
                                          SpecStats* stats) {
  // Checked before allocating: the caches are sized for exactly this run.
  detail::ValidateRequest(target, draft, prompt, n_new, options);
  detail::RequirePositions(prompt, n_new, target.config().max_pos, "target's");
  detail::RequirePositions(prompt, n_new, draft.config().max_pos, "draft's");
  const int capacity = static_cast<int>(detail::PositionsNeeded(prompt, n_new));
  KVCache target_cache(target.config(), capacity);
  KVCache draft_cache(draft.config(), capacity);
  Rng rng(sampler.seed);
  return detail::SpeculativeGenerate(
      target, draft, target_cache, draft_cache, prompt, n_new, sampler,
      [&rng] { return rng.next_double(); }, options, stats);
}

}  // namespace uinfer
