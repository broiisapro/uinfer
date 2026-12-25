#include "acceptance.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

#include <uinfer/error.h>

namespace uinfer::detail {
namespace {

// Zeros every probability outside the top-p nucleus and renormalizes the rest.
// The nucleus is the shortest prefix, in order of descending probability with
// ties by lowest id, whose cumulative probability reaches top_p; it holds at
// least one token.
void KeepNucleus(std::vector<double>& probabilities, double top_p) {
  std::vector<int32_t> heap(probabilities.size());
  std::iota(heap.begin(), heap.end(), 0);
  const auto lower_priority = [&](int32_t a, int32_t b) {
    const double pa = probabilities[static_cast<size_t>(a)];
    const double pb = probabilities[static_cast<size_t>(b)];
    return pa != pb ? pa < pb : a > b;
  };
  std::make_heap(heap.begin(), heap.end(), lower_priority);
  auto heap_end = heap.end();
  double kept = 0.0;
  do {
    std::pop_heap(heap.begin(), heap_end, lower_priority);
    --heap_end;
    kept += probabilities[static_cast<size_t>(*heap_end)];
  } while (heap_end != heap.begin() && kept < top_p);
  // [begin, heap_end) are the ids that were not taken.
  for (auto id = heap.begin(); id != heap_end; ++id) {
    probabilities[static_cast<size_t>(*id)] = 0.0;
  }
  for (double& probability : probabilities) {
    probability /= kept;
  }
}

}  // namespace

std::vector<double> ProcessedProbabilities(std::span<const float> logits,
                                           const SamplerConfig& config) {
  if (logits.empty()) {
    throw Error("ProcessedProbabilities: logits must not be empty");
  }
  std::vector<double> probabilities(logits.size());
  if (config.temperature <= 0.0f) {
    // The sampler itself picks the greedy token, so ties resolve identically.
    probabilities[static_cast<size_t>(Sampler(config).sample(logits))] = 1.0;
    return probabilities;
  }

  const double inverse_temperature = 1.0 / static_cast<double>(config.temperature);
  const double maximum = static_cast<double>(*std::max_element(logits.begin(), logits.end()));
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); ++i) {
    probabilities[i] = std::exp((static_cast<double>(logits[i]) - maximum) * inverse_temperature);
    sum += probabilities[i];
  }
  for (double& probability : probabilities) {
    probability /= sum;
  }
  if (config.top_p < 1.0f) {
    KeepNucleus(probabilities, static_cast<double>(config.top_p));
  }
  return probabilities;
}

int32_t SampleIndex(std::span<const double> weights, double uniform) {
  const double threshold = uniform * std::accumulate(weights.begin(), weights.end(), 0.0);
  double cumulative = 0.0;
  int32_t last_positive = -1;
  for (size_t i = 0; i < weights.size(); ++i) {
    if (weights[i] > 0.0) {
      last_positive = static_cast<int32_t>(i);
      cumulative += weights[i];
      if (threshold < cumulative) {
        return last_positive;
      }
    }
  }
  if (last_positive < 0) {
    throw Error("SampleIndex: no weight is positive");
  }
  // Rounding left the threshold at the total: the last candidate takes it.
  return last_positive;
}

Verdict VerifyProposal(std::span<const double> p, std::span<const double> q, int32_t proposal,
                       double accept_uniform, double residual_uniform) {
  const size_t x = static_cast<size_t>(proposal);
  // Equivalent to accept_uniform < p[x] / q[x]; the strict comparison rejects a
  // token of target probability 0 even for a uniform of 0.
  if (accept_uniform * q[x] < p[x]) {
    return {.accepted = true, .token = proposal};
  }
  std::vector<double> residual(p.size());
  bool any_positive = false;
  for (size_t i = 0; i < p.size(); ++i) {
    residual[i] = std::max(p[i] - q[i], 0.0);
    any_positive = any_positive || residual[i] > 0.0;
  }
  // A rejection implies p[x] < q[x], so some other token has p > q unless p and
  // q agree up to rounding. In that case p is the residual's limit.
  return {
      .accepted = false,
      .token = SampleIndex(any_positive ? std::span<const double>(residual) : p, residual_uniform)};
}

}  // namespace uinfer::detail
