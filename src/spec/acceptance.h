#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <uinfer/sampler.h>

namespace uinfer::detail {

/// The distribution Sampler::sample draws from, as one probability per token
/// id (length = vocab, sums to 1): temperature softmax, then the renormalized
/// top-p nucleus with zeros outside it. Greedy settings (temperature <= 0)
/// give a one-hot vector at the token Sampler::sample returns. `config.seed`
/// is not used.
///
/// The temperature and top-p steps repeat the arithmetic inside
/// Sampler::sample, which does not expose its probabilities;
/// SpecAcceptance.ProbabilitiesMatchSampler keeps the two in agreement.
std::vector<double> ProcessedProbabilities(std::span<const float> logits,
                                           const SamplerConfig& config);

/// Inverse CDF in index order: the index drawn by `uniform` in [0, 1) from
/// non-negative `weights`, which need not sum to 1. An index of weight 0 is
/// never returned. Throws Error when no weight is positive.
int32_t SampleIndex(std::span<const double> weights, double uniform);

/// Result of checking one proposal: the proposal itself when accepted, the
/// replacement token otherwise.
struct Verdict {
  bool accepted = false;
  int32_t token = 0;
};

/// One step of speculative rejection sampling. `proposal` was drawn from the
/// draft distribution `q`; the returned token is distributed as the target
/// distribution `p`.
///
/// The proposal x is accepted with probability min(1, p[x] / q[x]), decided by
/// `accept_uniform`. Otherwise `residual_uniform` draws the replacement from
/// max(p - q, 0), normalized. Both uniforms are in [0, 1). With one-hot p and
/// q (greedy) the result is always the token of p.
Verdict VerifyProposal(std::span<const double> p, std::span<const double> q, int32_t proposal,
                       double accept_uniform, double residual_uniform);

}  // namespace uinfer::detail
