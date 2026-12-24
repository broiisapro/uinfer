#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "uinfer/model.h"
#include "uinfer/sampler.h"

namespace uinfer {

/// Options of speculative_generate.
struct SpecOptions {
  /// Tokens the draft model proposes per round, >= 1. A round proposes fewer
  /// when fewer are left to generate.
  int k = 4;
  /// Generation ends when one of these is emitted.
  std::vector<int32_t> stop_ids;
  /// Called for every emitted token except a stop token, in order.
  std::function<void(int32_t token)> on_token;
};

/// Counters of one speculative_generate call.
struct SpecStats {
  /// Tokens the draft model proposed.
  int64_t proposed = 0;
  /// Proposed tokens the target model accepted. The acceptance rate is
  /// accepted / proposed.
  int64_t accepted = 0;
  /// Forward passes of the target model, including the one over the prompt.
  int64_t target_steps = 0;
};

/// Generates up to `n_new` tokens after `prompt` with the distribution of
/// `target`, using `draft` to guess ahead.
///
/// Each round the draft model samples up to k tokens x_1..x_k from its own
/// distributions q_i, and the target model computes its distributions p_i for
/// all of them, and p_(k+1) for the position after, in one forward pass. Then,
/// for i going up:
///   accept x_i with probability min(1, p_i(x_i) / q_i(x_i));
///   at the first rejection emit a token sampled from max(0, p_i - q_i),
///   renormalized, and end the round.
/// When all k are accepted, one more token is sampled from p_(k+1). p and q are
/// the distributions after `sampler`'s temperature and top-p, so every emitted
/// token is distributed exactly as if the target model had run alone. The
/// tokens themselves differ from a run without a draft model, because random
/// numbers are used differently. The same seed and options give the same
/// tokens.
///
/// With temperature <= 0 a proposal is accepted when it is the target's argmax
/// (lowest id on ties), and the output is identical to greedy decoding with the
/// target alone, provided the target's logits for a token do not depend on how
/// many tokens share a forward pass. They do not on `ref`; on other backends a
/// tie closer than the kernel tolerance may be decided differently.
///
/// Both models keep their own KVCache for the call, and rejected positions are
/// removed with KVCache::truncate.
///
/// Returns the generated ids, including the stop token if one was emitted. When
/// `stats` is not null it is overwritten with this call's counters.
///
/// Throws Error when the prompt is empty, `n_new` < 1, `options.k` < 1, the two
/// models' vocabulary sizes differ, or prompt and answer need more positions
/// than either model's `config().max_pos`.
std::vector<int32_t> speculative_generate(Qwen2Model& target, Qwen2Model& draft,
                                          std::span<const int32_t> prompt, int n_new,
                                          const SamplerConfig& sampler,
                                          const SpecOptions& options = {},
                                          SpecStats* stats = nullptr);

}  // namespace uinfer
