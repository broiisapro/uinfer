// Statistical tests: speculative sampling must follow the target distribution.
//
// Every check is a Pearson chi-square at significance 1e-4. The runs are
// seeded, so a passing build keeps passing; the level says how surprising the
// observed statistic would be for a correct sampler.

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/rng.h>

#include "../../src/spec/acceptance.h"
#include "../../src/spec/speculative_internal.h"
#include "spec_test_util.h"

namespace {

using uinfer::detail::ProcessedProbabilities;
using uinfer::detail::SampleIndex;
using uinfer::detail::VerifyProposal;

constexpr int kVocab = 8;
constexpr int kSamples = 200000;
constexpr int32_t kPrompt[] = {3, 5};
// Upper 1e-4 quantiles of the chi-square distribution for 7 and 63 degrees of
// freedom.
constexpr double kCritical7 = 29.878;
constexpr double kCritical63 = 113.505;

struct ToyPair {
  std::unique_ptr<uinfer::Qwen2Model> target = uinfer::test::RefModel(uinfer::test::ToyWeights(1));
  std::unique_ptr<uinfer::Qwen2Model> draft =
      uinfer::test::RefModel(uinfer::test::Perturbed(uinfer::test::ToyWeights(1), 0.6, 2));
};

/// Next-token distribution of `model` after the prompt followed by `suffix`.
std::vector<double> NextTokenProbabilities(uinfer::Qwen2Model& model,
                                           const uinfer::SamplerConfig& config,
                                           std::initializer_list<int32_t> suffix = {}) {
  std::vector<int32_t> tokens(std::begin(kPrompt), std::end(kPrompt));
  tokens.insert(tokens.end(), suffix);
  uinfer::KVCache cache(model.config(), static_cast<int>(tokens.size()));
  std::vector<float> logits(kVocab);
  model.forward(tokens, 0, cache, logits);
  return ProcessedProbabilities(logits, config);
}

/// Distributions of the generated tokens a, b, c, d. Token a comes straight from
/// the prompt pass; b, c and d come from rounds of proposals.
template <typename Cell>
struct Tables {
  std::vector<Cell> first = std::vector<Cell>(kVocab);
  std::vector<Cell> first_two = std::vector<Cell>(kVocab * kVocab);
  std::vector<Cell> third = std::vector<Cell>(kVocab);
  std::vector<Cell> fourth = std::vector<Cell>(kVocab);

  void Add(int32_t a, int32_t b, int32_t c, int32_t d, Cell amount) {
    first[a] += amount;
    first_two[a * kVocab + b] += amount;
    third[c] += amount;
    fourth[d] += amount;
  }
};

/// Exact tables of the target, from one forward pass per possible prefix.
Tables<double> TargetDistribution(uinfer::Qwen2Model& target, const uinfer::SamplerConfig& config) {
  Tables<double> exact;
  const std::vector<double> first = NextTokenProbabilities(target, config);
  for (int32_t a = 0; a < kVocab; ++a) {
    const std::vector<double> second = NextTokenProbabilities(target, config, {a});
    for (int32_t b = 0; b < kVocab; ++b) {
      const std::vector<double> third = NextTokenProbabilities(target, config, {a, b});
      for (int32_t c = 0; c < kVocab; ++c) {
        const std::vector<double> fourth = NextTokenProbabilities(target, config, {a, b, c});
        for (int32_t d = 0; d < kVocab; ++d) {
          exact.Add(a, b, c, d, first[a] * second[b] * third[c] * fourth[d]);
        }
      }
    }
  }
  return exact;
}

/// Generates four tokens `samples` times with k = 2: the first round proposes b
/// and c and, when both are accepted, draws d from the target's last row.
Tables<int64_t> SampleSpeculatively(ToyPair& models, const uinfer::SamplerConfig& config,
                                    int samples, uint64_t seed, uinfer::SpecStats& total) {
  uinfer::KVCache target_cache(models.target->config(), 8);
  uinfer::KVCache draft_cache(models.draft->config(), 8);
  uinfer::Rng rng(seed);
  uinfer::SpecOptions options;
  options.k = 2;
  Tables<int64_t> observed;
  for (int sample = 0; sample < samples; ++sample) {
    target_cache.clear();
    draft_cache.clear();
    uinfer::SpecStats stats;
    const std::vector<int32_t> ids = uinfer::detail::SpeculativeGenerate(
        *models.target, *models.draft, target_cache, draft_cache, kPrompt, 4, config,
        [&rng] { return rng.next_double(); }, options, &stats);
    observed.Add(ids.at(0), ids.at(1), ids.at(2), ids.at(3), 1);
    total.proposed += stats.proposed;
    total.accepted += stats.accepted;
  }
  return observed;
}

void ExpectSameDistribution(const Tables<int64_t>& observed, const Tables<double>& exact) {
  EXPECT_LT(uinfer::test::ChiSquare(observed.first, exact.first), kCritical7);
  EXPECT_LT(uinfer::test::ChiSquare(observed.first_two, exact.first_two), kCritical63);
  EXPECT_LT(uinfer::test::ChiSquare(observed.third, exact.third), kCritical7);
  EXPECT_LT(uinfer::test::ChiSquare(observed.fourth, exact.fourth), kCritical7);
}

/// Chi-square of `kSamples` first tokens drawn as: propose from q, then let
/// `rule(p, q, proposal, accept_uniform, residual_uniform)` choose the token.
template <typename Rule>
double FirstTokenChiSquare(const std::vector<double>& p, const std::vector<double>& q, Rule rule) {
  uinfer::Rng rng(77);
  std::vector<int64_t> counts(p.size());
  for (int sample = 0; sample < kSamples; ++sample) {
    const int32_t proposal = SampleIndex(q, rng.next_double());
    const double accept_uniform = rng.next_double();
    const double residual_uniform = rng.next_double();
    ++counts[rule(p, q, proposal, accept_uniform, residual_uniform)];
  }
  return uinfer::test::ChiSquare(counts, p);
}

using Probabilities = std::vector<double>;

}  // namespace

TEST(Spec, DistributionPreserved) {
  ToyPair models;
  const uinfer::SamplerConfig config{.temperature = 1.0f};
  const Tables<double> exact = TargetDistribution(*models.target, config);
  // Every cell expects enough samples for the chi-square approximation.
  ASSERT_GE(*std::min_element(exact.first_two.begin(), exact.first_two.end()) * kSamples, 5.0);

  uinfer::SpecStats total;
  const Tables<int64_t> observed = SampleSpeculatively(models, config, kSamples, 2024, total);
  // Both branches of the accept/reject step are well represented.
  EXPECT_GT(total.accepted, total.proposed / 10);
  EXPECT_LT(total.accepted, total.proposed * 9 / 10);

  ExpectSameDistribution(observed, exact);
}

// With a nucleus the draft can propose tokens the target never produces.
TEST(Spec, DistributionPreservedWithTopP) {
  ToyPair models;
  const uinfer::SamplerConfig config{.temperature = 0.9f, .top_p = 0.7f};
  const Tables<double> exact = TargetDistribution(*models.target, config);
  const std::vector<double> draft = NextTokenProbabilities(*models.draft, config);
  bool outside_target = false;
  for (int32_t token = 0; token < kVocab; ++token) {
    outside_target = outside_target || (exact.first[token] == 0.0 && draft[token] > 0.0);
  }
  ASSERT_TRUE(outside_target);

  uinfer::SpecStats total;
  const Tables<int64_t> observed = SampleSpeculatively(models, config, kSamples / 4, 2025, total);
  // Fewer cells are possible than without a nucleus, so the critical values
  // for the full tables are upper bounds.
  ExpectSameDistribution(observed, exact);
}

// The check above can tell a wrong rule from the right one: with the same
// distributions, sample count and critical value, the correct step passes and
// two plausible mistakes fail.
TEST(Spec, DistributionCheckRejectsWrongRules) {
  ToyPair models;
  const uinfer::SamplerConfig config{.temperature = 1.0f};
  const Probabilities p = NextTokenProbabilities(*models.target, config);
  const Probabilities q = NextTokenProbabilities(*models.draft, config);

  const double correct =
      FirstTokenChiSquare(p, q,
                          [](const Probabilities& target, const Probabilities& draft,
                             int32_t proposal, double accept, double residual) {
                            return VerifyProposal(target, draft, proposal, accept, residual).token;
                          });
  EXPECT_LT(correct, kCritical7);

  const double always_accept = FirstTokenChiSquare(
      p, q, [](const Probabilities&, const Probabilities&, int32_t proposal, double, double) {
        return proposal;
      });
  EXPECT_GT(always_accept, kCritical7);

  const double resample_from_target =
      FirstTokenChiSquare(p, q,
                          [](const Probabilities& target, const Probabilities& draft,
                             int32_t proposal, double accept, double residual) {
                            const bool accepted = accept * draft[proposal] < target[proposal];
                            return accepted ? proposal : SampleIndex(target, residual);
                          });
  EXPECT_GT(resample_from_target, kCritical7);
}
