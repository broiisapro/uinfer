#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/sampler.h>
#include <uinfer/speculative.h>

namespace uinfer::detail {

/// Source of uniform doubles in [0, 1); every random decision reads from it.
using UniformSource = std::function<double()>;

/// What one round of speculative decoding did.
struct RoundResult {
  int proposed = 0;
  int accepted = 0;
};

/// Speculative decoding of one sequence, one round at a time.
///
/// Let L = tokens().size(). The newest token is always pending: it has been
/// chosen but not yet processed by the target. Between rounds
///
///   target_cache.size() == L - 1
///   draft_cache.size()  <= L - 1
///
/// and both caches hold exactly tokens()[0, size()). Before the first round both
/// hold the prompt. After a round with proposals the draft cache's size is
///
///   L - 1  when a proposal was rejected (both caches were rolled back) or an
///          accepted stop token ended the sequence, or
///   L - 2  when every proposal was accepted and the target added a token: the
///          draft sampled its last proposal but never processed it, so that
///          token is still missing.
///
/// In every case the next round first feeds the draft all the tokens its cache
/// is missing, tokens()[size(), L). A round without proposals leaves the draft
/// cache unchanged.
class SpeculativeDecoder {
 public:
  /// Processes `prompt` with both models and samples the first new token from
  /// the target, so tokens() starts out one longer than the prompt. Borrows the models
  /// and caches, which must outlive the decoder. `target` and `draft` may be
  /// the same model; the caches may not be the same cache. Throws Error when
  /// the prompt or a cache is unusable (empty prompt, different vocabularies, a
  /// cache that is not empty).
  SpeculativeDecoder(Qwen2Model& target, Qwen2Model& draft, KVCache& target_cache,
                     KVCache& draft_cache, std::span<const int32_t> prompt,
                     const SamplerConfig& sampler, std::vector<int32_t> stop_ids,
                     UniformSource uniform);

  /// One round: the draft proposes up to `k` >= 0 tokens, the target checks
  /// them in one forward pass, and between 1 and k + 1 tokens are appended.
  ///
  /// The draft stops early after proposing a stop token, because nothing can
  /// follow it. Every pass appends one token of the target's own on top of the
  /// accepted ones, except when an accepted stop token ends the sequence.
  /// Throws Error when finished() or when the round does not fit in a cache. After
  /// a failed pass the tokens and caches are as before the round.
  RoundResult round(int k);

  /// The prompt followed by every token appended so far.
  const std::vector<int32_t>& tokens() const { return tokens_; }

  /// True once the newest token is a stop token.
  bool finished() const { return IsStop(tokens_.back()); }

 private:
  bool IsStop(int32_t token) const;
  void Propose(int k);
  /// A round without the rollback at its end.
  RoundResult ProposeAndVerify(int k);
  /// The target's distribution in row `row` of the last forward pass.
  std::vector<double> TargetProbabilities(size_t row) const;

  Qwen2Model& target_;
  Qwen2Model& draft_;
  KVCache& target_cache_;
  KVCache& draft_cache_;
  SamplerConfig sampler_;
  std::vector<int32_t> stop_ids_;
  UniformSource uniform_;
  std::vector<int32_t> tokens_;
  /// Proposals of the current round and the distributions they came from.
  std::vector<int32_t> proposals_;
  std::vector<std::vector<double>> draft_probabilities_;
  std::vector<float> draft_logits_;
  std::vector<float> target_logits_;
};

/// speculative_generate with caller-provided empty caches and random source;
/// `sampler.seed` is not used. A run needs prompt.size() + n_new - 1 positions,
/// because the last token is never processed, and throws Error when they exceed
/// the capacity of either cache or the max_positions() of either model.
std::vector<int32_t> SpeculativeGenerate(Qwen2Model& target, Qwen2Model& draft,
                                         KVCache& target_cache, KVCache& draft_cache,
                                         std::span<const int32_t> prompt, int n_new,
                                         const SamplerConfig& sampler, UniformSource uniform,
                                         const SpecOptions& options, SpecStats* stats);

}  // namespace uinfer::detail
