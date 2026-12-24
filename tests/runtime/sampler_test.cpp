#include <uinfer/sampler.h>

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include "../thresholds.h"

namespace {

std::vector<float> LogitsFromProbabilities(std::initializer_list<double> probabilities) {
  std::vector<float> logits;
  logits.reserve(probabilities.size());
  for (double probability : probabilities) {
    logits.push_back(static_cast<float>(std::log(probability)));
  }
  return logits;
}

// Regularized lower incomplete gamma function P(a, x) as a series.
double GammaPSeries(double a, double x) {
  constexpr int kMaxIterations = 1000;
  constexpr double kEpsilon = 1e-15;
  const double log_gamma = std::lgamma(a);
  double sum = 1.0 / a;
  double term = sum;
  for (int n = 1; n <= kMaxIterations; ++n) {
    term *= x / (a + n);
    sum += term;
    if (std::abs(term) < std::abs(sum) * kEpsilon) {
      break;
    }
  }
  return sum * std::exp(-x + a * std::log(x) - log_gamma);
}

// Regularized upper incomplete gamma function Q(a, x) as a continued fraction.
double GammaQContinuedFraction(double a, double x) {
  constexpr int kMaxIterations = 1000;
  constexpr double kEpsilon = 1e-15;
  constexpr double kTiny = 1e-300;
  const double log_gamma = std::lgamma(a);
  double b = x + 1.0 - a;
  double c = 1.0 / kTiny;
  double d = 1.0 / b;
  double h = d;
  for (int i = 1; i <= kMaxIterations; ++i) {
    const double index = static_cast<double>(i);
    const double an = -index * (index - a);
    b += 2.0;
    d = an * d + b;
    if (std::abs(d) < kTiny) {
      d = kTiny;
    }
    c = b + an / c;
    if (std::abs(c) < kTiny) {
      c = kTiny;
    }
    d = 1.0 / d;
    const double delta = d * c;
    h *= delta;
    if (std::abs(delta - 1.0) < kEpsilon) {
      break;
    }
  }
  return std::exp(-x + a * std::log(x) - log_gamma) * h;
}

// Survival function P(X > x) of the chi-square distribution.
double ChiSquareSurvival(double chi_square, double degrees_of_freedom) {
  const double a = degrees_of_freedom / 2.0;
  const double x = chi_square / 2.0;
  if (x <= 0.0) {
    return 1.0;
  }
  if (x < a + 1.0) {
    return 1.0 - GammaPSeries(a, x);
  }
  return GammaQContinuedFraction(a, x);
}

}  // namespace

TEST(Sampler, GreedyTieLowestId) {
  const std::vector<float> logits = {0.5f, 2.0f, 2.0f, -1.0f};
  for (uint64_t seed : {0ull, 1ull, 42ull, 123456789ull}) {
    uinfer::Sampler sampler({.temperature = 0.0f, .top_p = 1.0f, .seed = seed});
    for (int call = 0; call < 4; ++call) {
      EXPECT_EQ(sampler.sample(logits), 1) << "seed " << seed << ", call " << call;
    }
  }

  // All-equal logits go to token 0; negative temperature is greedy as well.
  const std::vector<float> flat = {3.0f, 3.0f, 3.0f};
  uinfer::Sampler ties({.temperature = -2.0f, .top_p = 0.5f, .seed = 5});
  EXPECT_EQ(ties.sample(flat), 0);
}

TEST(Sampler, GreedyMatchesASimpleSearch) {
  uinfer::Sampler sampler({.temperature = 0.0f, .top_p = 1.0f, .seed = 0});
  uinfer::Rng rng(3);
  for (const size_t size : {1, 2, 255, 256, 257, 1000, 4096}) {
    for (int round = 0; round < 50; ++round) {
      std::vector<float> logits(size);
      for (float& value : logits) {
        // Few different values, so that most rounds have ties, and some that
        // compare as neither larger nor smaller.
        const double draw = rng.next_double();
        value = draw < 0.02 ? std::numeric_limits<float>::quiet_NaN()
                            : static_cast<float>(std::floor(draw * 300.0)) - 150.0f;
      }
      size_t expected = 0;
      for (size_t i = 1; i < size; ++i) {
        if (logits[i] > logits[expected]) {
          expected = i;
        }
      }
      ASSERT_EQ(sampler.sample(logits), static_cast<int32_t>(expected)) << "size " << size;
    }
  }
}

TEST(Sampler, TopPIncludesCrossingToken) {
  // Softmax(log 0.5, log 0.3, log 0.2) = 0.5, 0.3, 0.2. top_p = 0.75 crosses
  // inside the second token, which must be part of the kept prefix, while the
  // third token is excluded from every draw.
  const std::vector<float> logits = LogitsFromProbabilities({0.5, 0.3, 0.2});
  uinfer::Sampler sampler({.temperature = 1.0f, .top_p = 0.75f, .seed = 2026});
  int crossing = 0;
  for (int i = 0; i < 5000; ++i) {
    const int32_t token = sampler.sample(logits);
    ASSERT_NE(token, 2);
    if (token == 1) {
      ++crossing;
    }
  }
  EXPECT_GT(crossing, 0);

  // The crossing token shifts to the last token: all three stay in the prefix.
  const std::vector<float> wider = LogitsFromProbabilities({0.5, 0.29, 0.21});
  uinfer::Sampler keep_all({.temperature = 1.0f, .top_p = 0.8f, .seed = 7});
  int last = 0;
  for (int i = 0; i < 5000; ++i) {
    if (keep_all.sample(wider) == 2) {
      ++last;
    }
  }
  EXPECT_GT(last, 0);
}

TEST(Sampler, TopPZeroEqualsGreedy) {
  const std::vector<float> logits = {0.2f, -0.5f, 1.7f, 1.7f, 0.9f, -2.0f};
  uinfer::Sampler greedy({.temperature = 0.0f, .top_p = 1.0f, .seed = 1});
  const int32_t argmax = greedy.sample(logits);
  EXPECT_EQ(argmax, 2);

  // top_p -> 0+ keeps exactly the most likely token, so the draw is the argmax
  // independent of the stream.
  uinfer::Sampler nucleus({.temperature = 1.0f, .top_p = 1e-30f, .seed = 99});
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(nucleus.sample(logits), argmax);
  }
}

TEST(Sampler, SeededReproducible) {
  std::vector<float> logits(16);
  for (size_t i = 0; i < logits.size(); ++i) {
    logits[i] = static_cast<float>(std::sin(0.7 * static_cast<double>(i)));
  }

  const uinfer::SamplerConfig config{.temperature = 0.8f, .top_p = 0.9f, .seed = 1234};
  uinfer::Sampler first(config);
  uinfer::Sampler second(config);
  uinfer::Sampler other({.temperature = 0.8f, .top_p = 0.9f, .seed = 1235});

  bool differs_for_other_seed = false;
  for (int call = 0; call < 200; ++call) {
    const int32_t token = first.sample(logits);
    EXPECT_EQ(second.sample(logits), token) << "call " << call;
    if (other.sample(logits) != token) {
      differs_for_other_seed = true;
    }
  }
  EXPECT_TRUE(differs_for_other_seed);
}

TEST(Sampler, ChiSquareMatchesDistribution) {
  constexpr int kTokens = 16;
  constexpr int kSamples = 100000;

  // Probabilities proportional to 1..16.
  double total_weight = 0.0;
  std::vector<double> weights(kTokens);
  for (int i = 0; i < kTokens; ++i) {
    weights[i] = static_cast<double>(i + 1);
    total_weight += weights[i];
  }
  std::vector<float> logits(kTokens);
  for (int i = 0; i < kTokens; ++i) {
    logits[i] = static_cast<float>(std::log(weights[i] / total_weight));
  }

  uinfer::Sampler sampler({.temperature = 1.0f, .top_p = 1.0f, .seed = 20261017});
  std::vector<int> counts(kTokens, 0);
  for (int i = 0; i < kSamples; ++i) {
    ++counts[sampler.sample(logits)];
  }

  double chi_square = 0.0;
  for (int i = 0; i < kTokens; ++i) {
    const double expected = kSamples * weights[i] / total_weight;
    const double difference = static_cast<double>(counts[i]) - expected;
    chi_square += difference * difference / expected;
  }
  const double p_value = ChiSquareSurvival(chi_square, kTokens - 1);
  EXPECT_GT(p_value, uinfer::thresholds::CHISQUARE_P_MIN)
      << "chi-square " << chi_square << " counts " << ::testing::PrintToString(counts);
}

TEST(Sampler, RejectsEmptyLogits) {
  uinfer::Sampler sampler({.temperature = 1.0f, .top_p = 0.9f, .seed = 3});
  EXPECT_THROW(sampler.sample(std::span<const float>()), uinfer::Error);
}

TEST(Sampler, ChiSquareHelperIsAccurate) {
  // Closed form for two degrees of freedom: P(X > x) = exp(-x / 2).
  EXPECT_NEAR(ChiSquareSurvival(3.0, 2.0), std::exp(-1.5), 1e-12);
  EXPECT_NEAR(ChiSquareSurvival(6.0, 2.0), std::exp(-3.0), 1e-12);
}
