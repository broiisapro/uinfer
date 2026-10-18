#include <uinfer/error.h>
#include <uinfer/sampler.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace uinfer {
namespace {

struct TokenProbability {
  double probability;
  int32_t id;
};

// Max-heap order by (probability, then lowest id): the same order a stable
// descending sort by probability with id tie-breaking would produce.
bool LowerPriority(const TokenProbability& a, const TokenProbability& b) {
  if (a.probability != b.probability) {
    return a.probability < b.probability;
  }
  return a.id > b.id;
}

}  // namespace

Sampler::Sampler(SamplerConfig config) : config_(config), rng_(config.seed) {}

int32_t Sampler::sample(std::span<const float> logits) {
  if (logits.empty()) {
    throw Error("Sampler::sample: logits must not be empty");
  }

  if (config_.temperature <= 0.0f) {
    // Greedy: argmax with ties going to the lowest id; no randomness consumed.
    int32_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
      if (logits[i] > logits[best]) {
        best = static_cast<int32_t>(i);
      }
    }
    return best;
  }

  // Temperature scaling followed by a stable softmax in double.
  const double inverse_temperature = 1.0 / static_cast<double>(config_.temperature);
  double maximum = static_cast<double>(logits[0]);
  for (float value : logits) {
    maximum = std::max(maximum, static_cast<double>(value));
  }

  std::vector<TokenProbability> tokens(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    const double shifted = (static_cast<double>(logits[i]) - maximum) * inverse_temperature;
    tokens[i] = {std::exp(shifted), static_cast<int32_t>(i)};
    sum += tokens[i].probability;
  }
  for (TokenProbability& token : tokens) {
    token.probability /= sum;
  }

  const double top_p = std::min(static_cast<double>(config_.top_p), 1.0);
  if (top_p >= 1.0) {
    // No nucleus truncation: draw over the full distribution in id order.
    const double draw = rng_.next_double();
    double cumulative = 0.0;
    for (const TokenProbability& token : tokens) {
      cumulative += token.probability;
      if (draw < cumulative) {
        return token.id;
      }
    }
    return tokens.back().id;
  }

  // Nucleus selection: partial-sort the tokens on a heap in descending
  // probability (ties by lowest id) and keep the smallest prefix whose
  // cumulative probability reaches top_p, including the crossing token.
  // After the k-th pop the range [size - k, size) holds the k most likely
  // tokens in ascending order, so walking it backwards visits them from most
  // to least likely.
  std::make_heap(tokens.begin(), tokens.end(), LowerPriority);
  size_t kept = 0;
  double kept_probability = 0.0;
  while (kept < tokens.size()) {
    std::pop_heap(tokens.begin(), tokens.end() - kept, LowerPriority);
    ++kept;
    kept_probability += tokens[tokens.size() - kept].probability;
    if (kept_probability >= top_p) {
      break;
    }
  }

  // Inverse CDF over the renormalized kept prefix.
  const double draw = rng_.next_double();
  double cumulative = 0.0;
  for (size_t index = tokens.size(); index-- > tokens.size() - kept;) {
    cumulative += tokens[index].probability / kept_probability;
    if (draw < cumulative) {
      return tokens[index].id;
    }
  }
  // Floating-point residual: the smallest kept token takes the remainder.
  return tokens[tokens.size() - kept].id;
}

}  // namespace uinfer
