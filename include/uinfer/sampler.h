#pragma once

#include <cstdint>
#include <span>

#include "uinfer/rng.h"

namespace uinfer {

/// Sampling parameters for generation.
struct SamplerConfig {
  /// 0 (or negative) means greedy: argmax, ties broken by the lowest token
  /// id. Values > 0 divide the logits by the temperature before softmax.
  float temperature = 0.0f;
  /// Nucleus threshold in (0, 1]: sort by probability descending, keep the
  /// smallest prefix whose cumulative probability >= top_p (including the
  /// token that crosses the threshold), renormalize over the kept prefix.
  /// 1.0 disables top-p; values >= 1.0 are treated as 1.0.
  float top_p = 1.0f;
  /// Seed for the sampling Rng. The same seed and logits produce the same
  /// token on every platform (see rng.h).
  uint64_t seed = 0;
};

/// Deterministic sampler over pre-softmax logits.
///
/// sample() applies temperature and top-p as described in SamplerConfig and
/// draws the token from the resulting distribution with the stream's Rng.
/// Greedy mode (temperature <= 0) consumes no random numbers. The sampler
/// owns one Rng: the k-th call to sample() on one instance is deterministic
/// given the seed and the previous calls.
class Sampler {
 public:
  explicit Sampler(SamplerConfig config);

  /// Returns the next token id for pre-softmax `logits` (length = vocab,
  /// must be >= 1; Error otherwise). Ties in greedy mode go to the lowest
  /// id; in top-p mode the crossing token is always included. Thread-safety:
  /// one instance belongs to one sampling stream; not thread-safe.
  int32_t sample(std::span<const float> logits);

 private:
  SamplerConfig config_;
  Rng rng_;
};

}  // namespace uinfer
