// The accept/reject step and the processed distribution, without any model.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/rng.h>
#include <uinfer/sampler.h>

#include "../../src/spec/acceptance.h"

namespace {

using uinfer::detail::ProcessedProbabilities;
using uinfer::detail::SampleIndex;
using uinfer::detail::Verdict;
using uinfer::detail::VerifyProposal;

constexpr double kAlmostOne = 1.0 - 0x1.0p-53;

// Draws from `probabilities` in the order Sampler::sample walks its tokens: by
// id without a nucleus, by descending probability (ties by lowest id) with one.
int32_t DrawInSamplerOrder(const std::vector<double>& probabilities, bool nucleus, double uniform) {
  std::vector<int32_t> order(probabilities.size());
  std::iota(order.begin(), order.end(), 0);
  if (nucleus) {
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return probabilities[a] > probabilities[b]; });
  }
  double cumulative = 0.0;
  for (const int32_t id : order) {
    cumulative += probabilities[id];
    if (uniform < cumulative) {
      return id;
    }
  }
  return -1;
}

}  // namespace

// The same uniform must select the same token from ProcessedProbabilities as
// from Sampler::sample, for many logits, temperatures and thresholds.
TEST(SpecAcceptance, ProbabilitiesMatchSampler) {
  constexpr int kVocab = 40;
  uinfer::Rng logits_rng(11);
  uint64_t seed = 0;
  for (const float temperature : {0.3f, 0.8f, 1.0f, 1.7f}) {
    for (const float top_p : {0.0f, 0.05f, 0.5f, 0.9f, 0.99f, 1.0f, 1.5f}) {
      for (int repeat = 0; repeat < 200; ++repeat) {
        std::vector<float> logits(kVocab);
        for (float& value : logits) {
          // Quarter steps give repeated values, so ties at the nucleus edge occur.
          value = std::floor(static_cast<float>(logits_rng.next_double()) * 24.0f) * 0.25f;
        }
        const uinfer::SamplerConfig config{
            .temperature = temperature, .top_p = top_p, .seed = ++seed};
        const std::vector<double> probabilities = ProcessedProbabilities(logits, config);
        ASSERT_EQ(probabilities.size(), logits.size());
        EXPECT_NEAR(std::accumulate(probabilities.begin(), probabilities.end(), 0.0), 1.0, 1e-12);
        uinfer::Sampler sampler(config);
        uinfer::Rng rng(seed);
        for (int draw = 0; draw < 8; ++draw) {
          ASSERT_EQ(DrawInSamplerOrder(probabilities, top_p < 1.0f, rng.next_double()),
                    sampler.sample(logits))
              << "temperature " << temperature << " top_p " << top_p << " seed " << seed;
        }
      }
    }
  }
}

TEST(SpecAcceptance, GreedyProbabilitiesAreOneHotAtTheLowestTiedId) {
  const std::vector<float> logits = {1.0f, 3.0f, 3.0f, -2.0f};
  const std::vector<double> expected = {0.0, 1.0, 0.0, 0.0};
  EXPECT_EQ(ProcessedProbabilities(logits, {.temperature = 0.0f}), expected);
  EXPECT_EQ(ProcessedProbabilities(logits, {.temperature = -1.0f, .top_p = 0.5f}), expected);
}

TEST(SpecAcceptance, SampleIndexNormalizesAndSkipsZeroWeights) {
  const std::vector<double> weights = {0.0, 1.0, 0.0, 3.0, 0.0};
  EXPECT_EQ(SampleIndex(weights, 0.0), 1);
  EXPECT_EQ(SampleIndex(weights, 0.2499), 1);
  EXPECT_EQ(SampleIndex(weights, 0.25), 3);
  EXPECT_EQ(SampleIndex(weights, kAlmostOne), 3);
  try {
    SampleIndex(std::vector<double>{0.0, 0.0}, 0.5);
    FAIL() << "expected an Error";
  } catch (const uinfer::Error& error) {
    EXPECT_STREQ(error.what(), "SampleIndex: no weight is positive");
  }
}

TEST(SpecAcceptance, AcceptsWithTheProbabilityRatio) {
  const std::vector<double> p = {0.2, 0.5, 0.3};
  const std::vector<double> q = {0.8, 0.1, 0.1};

  // p[0] / q[0] = 0.25.
  Verdict verdict = VerifyProposal(p, q, 0, 0.2499, 0.0);
  EXPECT_TRUE(verdict.accepted);
  EXPECT_EQ(verdict.token, 0);
  EXPECT_FALSE(VerifyProposal(p, q, 0, 0.2501, 0.0).accepted);

  // p[1] > q[1]: always accepted.
  verdict = VerifyProposal(p, q, 1, kAlmostOne, 0.0);
  EXPECT_TRUE(verdict.accepted);
  EXPECT_EQ(verdict.token, 1);

  // Equal distributions never reject.
  for (int32_t token = 0; token < 3; ++token) {
    EXPECT_TRUE(VerifyProposal(p, p, token, kAlmostOne, 0.0).accepted);
  }
}

TEST(SpecAcceptance, RejectionDrawsFromTheNormalizedResidual) {
  const std::vector<double> p = {0.2, 0.5, 0.3};
  const std::vector<double> q = {0.8, 0.1, 0.1};
  // max(p - q, 0) = {0, 0.4, 0.2}, so token 1 has probability 2/3.
  EXPECT_EQ(VerifyProposal(p, q, 0, 0.9, 0.0).token, 1);
  EXPECT_EQ(VerifyProposal(p, q, 0, 0.9, 0.666).token, 1);
  EXPECT_EQ(VerifyProposal(p, q, 0, 0.9, 0.667).token, 2);
  EXPECT_EQ(VerifyProposal(p, q, 0, 0.9, kAlmostOne).token, 2);
}

TEST(SpecAcceptance, ZeroTargetProbabilityIsNeverAccepted) {
  const std::vector<double> p = {0.0, 1.0};
  const std::vector<double> q = {1.0, 0.0};
  const Verdict verdict = VerifyProposal(p, q, 0, 0.0, 0.0);
  EXPECT_FALSE(verdict.accepted);
  EXPECT_EQ(verdict.token, 1);
}

// p[0] is one rounding step below q[0] and nothing exceeds q, so a rejection
// leaves an empty residual; the replacement then comes from p itself.
TEST(SpecAcceptance, EmptyResidualFallsBackToTheTarget) {
  const std::vector<double> p = {std::nextafter(0.5, 0.0), 0.5};
  const std::vector<double> q = {0.5, 0.5};
  const Verdict verdict = VerifyProposal(p, q, 0, kAlmostOne, 0.75);
  EXPECT_FALSE(verdict.accepted);
  EXPECT_EQ(verdict.token, 1);
}
