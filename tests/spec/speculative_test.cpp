// Speculative generation on the tiny Qwen2 fixture: greedy equality, cache
// rollback, limits, seeding and input validation.

#include <uinfer/speculative.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/metal.h>
#include <uinfer/model.h>
#include <uinfer/rng.h>

#include "../../src/spec/speculative_internal.h"
#include "../model/fixture.h"
#include "spec_test_util.h"

namespace {

using uinfer::KVCache;
using uinfer::Qwen2Model;
using uinfer::SamplerConfig;
using uinfer::SpecOptions;
using uinfer::SpecStats;
using uinfer::detail::SpeculativeDecoder;
using uinfer::detail::SpeculativeGenerate;
using uinfer::test::RefModel;
using uinfer::test::TargetGreedy;

constexpr SamplerConfig kGreedy{.temperature = 0.0f};

SpecOptions Proposals(int k) {
  SpecOptions options;
  options.k = k;
  return options;
}

const uinfer::test::TinyFixture& Fixture() {
  static const uinfer::test::TinyFixture fixture = uinfer::test::LoadTinyFixture();
  return fixture;
}

std::unique_ptr<Qwen2Model> Target() { return RefModel(Fixture().weights); }

std::unique_ptr<Qwen2Model> PerturbedDraft() {
  return RefModel(uinfer::test::Perturbed(Fixture().weights, 0.3, 5));
}

const std::vector<int32_t>& Prompt(size_t index) { return Fixture().prompts.at(index); }

/// Checks that `cache` holds exactly the keys and values of a fresh pass over
/// its first size() tokens.
void ExpectCacheHolds(Qwen2Model& model, KVCache& cache, std::span<const int32_t> tokens) {
  const uinfer::ModelConfig& config = model.config();
  KVCache fresh(config, cache.size());
  std::vector<float> logits(static_cast<size_t>(config.vocab));
  model.forward(tokens.first(static_cast<size_t>(cache.size())), 0, fresh, logits);
  for (int layer = 0; layer < config.n_layers; ++layer) {
    for (int head = 0; head < config.n_kv_heads; ++head) {
      for (int pos = 0; pos < cache.size(); ++pos) {
        ASSERT_TRUE(std::equal(cache.k(layer, head, pos),
                               cache.k(layer, head, pos) + config.head_dim,
                               fresh.k(layer, head, pos)))
            << "key differs at position " << pos;
        ASSERT_TRUE(std::equal(cache.v(layer, head, pos),
                               cache.v(layer, head, pos) + config.head_dim,
                               fresh.v(layer, head, pos)))
            << "value differs at position " << pos;
      }
    }
  }
}

template <typename Call>
void ExpectError(Call call, const std::string& expected) {
  try {
    call();
    FAIL() << "expected an Error containing: " << expected;
  } catch (const uinfer::Error& error) {
    EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
  }
}

}  // namespace

TEST(Spec, GreedyEqualsTargetGreedy) {
  constexpr int kNew = 128;
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  ASSERT_EQ(Fixture().prompts.size(), 3u);
  for (size_t prompt = 0; prompt < 3; ++prompt) {
    const std::vector<int32_t> expected = TargetGreedy(*target, Prompt(prompt), kNew);
    for (const int k : {1, 2, 4, 8}) {
      SCOPED_TRACE("prompt " + std::to_string(prompt) + ", k " + std::to_string(k));

      // The target drafting for itself: every proposal is accepted, so after
      // the prompt pass each pass yields k + 1 tokens until the last one.
      SpecStats stats;
      EXPECT_EQ(uinfer::speculative_generate(*target, *target, Prompt(prompt), kNew, kGreedy,
                                             Proposals(k), &stats),
                expected);
      EXPECT_EQ(stats.accepted, stats.proposed);
      EXPECT_EQ(stats.target_steps, 1 + (kNew - 1 + k) / (k + 1));
      EXPECT_EQ(stats.accepted + stats.target_steps, kNew);

      // A different draft: some proposals are right and some are wrong.
      EXPECT_EQ(uinfer::speculative_generate(*target, *draft, Prompt(prompt), kNew, kGreedy,
                                             Proposals(k), &stats),
                expected);
      EXPECT_GT(stats.accepted, 0);
      EXPECT_LT(stats.accepted, stats.proposed);
      EXPECT_EQ(stats.accepted + stats.target_steps, kNew);
    }
  }
}

// Runs rounds at a high temperature, where the generated tokens vary, until
// every possible number of accepted proposals has occurred. After each round
// both cache sizes follow the documented invariant and the cache contents are
// those of the tokens that were kept.
TEST(Spec, RollbackKeepsCachesConsistent) {
  constexpr int kProposals = 4;
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  std::vector<int> rounds_with(kProposals + 1);
  for (uint64_t seed = 0; seed < 8; ++seed) {
    KVCache target_cache(target->config(), 512);
    KVCache draft_cache(draft->config(), 512);
    uinfer::Rng rng(seed);
    SpeculativeDecoder decoder(*target, *draft, target_cache, draft_cache, Prompt(0),
                               {.temperature = 1.0f}, {}, [&rng] { return rng.next_double(); });
    ASSERT_EQ(decoder.tokens().size(), Prompt(0).size() + 1);
    ASSERT_EQ(target_cache.size(), static_cast<int>(Prompt(0).size()));
    ASSERT_EQ(draft_cache.size(), static_cast<int>(Prompt(0).size()));
    ASSERT_NO_FATAL_FAILURE(ExpectCacheHolds(*draft, draft_cache, decoder.tokens()));
    for (int round = 0; round < 12; ++round) {
      const int before = static_cast<int>(decoder.tokens().size());
      const uinfer::detail::RoundResult result = decoder.round(kProposals);
      const int accepted = result.accepted;
      ASSERT_EQ(result.proposed, kProposals);
      SCOPED_TRACE("seed " + std::to_string(seed) + ", round " + std::to_string(round) +
                   ", accepted " + std::to_string(accepted));
      ASSERT_GE(accepted, 0);
      ASSERT_LE(accepted, kProposals);
      ++rounds_with[static_cast<size_t>(accepted)];
      const int length = static_cast<int>(decoder.tokens().size());
      ASSERT_EQ(length, before + accepted + 1);
      ASSERT_EQ(target_cache.size(), length - 1);
      ASSERT_EQ(draft_cache.size(), accepted == kProposals ? length - 2 : length - 1);
      ASSERT_NO_FATAL_FAILURE(ExpectCacheHolds(*target, target_cache, decoder.tokens()));
      ASSERT_NO_FATAL_FAILURE(ExpectCacheHolds(*draft, draft_cache, decoder.tokens()));
    }
  }
  // Rejection at the first (0), a middle (1, 2) and the last (3) proposal, and
  // no rejection (4).
  for (int accepted = 0; accepted <= kProposals; ++accepted) {
    EXPECT_GT(rounds_with[static_cast<size_t>(accepted)], 0) << accepted << " accepted";
  }
}

// The target runs out of room after the draft has made its guesses. Smaller
// rounds must then go on as if nothing had happened.
TEST(Spec, RoundThatFailsChangesNothing) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  const std::vector<int32_t>& prompt = Prompt(0);
  const int length = static_cast<int>(prompt.size());
  KVCache target_cache(target->config(), length + 3);
  KVCache draft_cache(draft->config(), length + 32);
  SpeculativeDecoder decoder(*target, *draft, target_cache, draft_cache, prompt, kGreedy, {},
                             [] { return 0.5; });
  const std::vector<int32_t> before = decoder.tokens();
  for (int i = 0; i < 2; ++i) {
    EXPECT_THROW(decoder.round(8), uinfer::Error);
    EXPECT_EQ(decoder.tokens(), before);
    ASSERT_EQ(target_cache.size(), length);
    ASSERT_EQ(draft_cache.size(), length);
  }
  ASSERT_NO_FATAL_FAILURE(ExpectCacheHolds(*draft, draft_cache, decoder.tokens()));
  while (target_cache.size() < length + 3) {
    decoder.round(std::min(1, length + 2 - target_cache.size()));
  }
  const std::vector<int32_t> expected = TargetGreedy(*target, prompt, 4);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), decoder.tokens().begin() + length));
}

TEST(Spec, RoundWithoutProposalsUsesOnlyTheTarget) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  KVCache target_cache(target->config(), 64);
  KVCache draft_cache(draft->config(), 64);
  SpeculativeDecoder decoder(*target, *draft, target_cache, draft_cache, Prompt(0), kGreedy, {},
                             [] { return 0.5; });
  EXPECT_EQ(decoder.round(0).proposed, 0);
  const std::vector<int32_t> expected = TargetGreedy(*target, Prompt(0), 2);
  EXPECT_TRUE(std::equal(expected.begin(), expected.end(), decoder.tokens().end() - 2));
  EXPECT_EQ(target_cache.size(), static_cast<int>(Prompt(0).size()) + 1);
  EXPECT_EQ(draft_cache.size(), static_cast<int>(Prompt(0).size()));
}

TEST(Spec, FewNewTokens) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  // One token comes from the prompt pass alone. The old counters are replaced.
  SpecStats stats{.proposed = 9, .accepted = 9, .target_steps = 9};
  EXPECT_EQ(
      uinfer::speculative_generate(*target, *draft, Prompt(0), 1, kGreedy, SpecOptions{}, &stats),
      TargetGreedy(*target, Prompt(0), 1));
  EXPECT_EQ(stats.proposed, 0);
  EXPECT_EQ(stats.accepted, 0);
  EXPECT_EQ(stats.target_steps, 1);

  // The second token needs one more pass, which has no room for a proposal.
  EXPECT_EQ(
      uinfer::speculative_generate(*target, *draft, Prompt(0), 2, kGreedy, SpecOptions{}, &stats),
      TargetGreedy(*target, Prompt(0), 2));
  EXPECT_EQ(stats.proposed, 0);
  EXPECT_EQ(stats.target_steps, 2);

  // The shortest prompt, with default options and without counters.
  const std::span<const int32_t> one_token = std::span(Prompt(0)).first(1);
  EXPECT_EQ(uinfer::speculative_generate(*target, *draft, one_token, 20, kGreedy),
            TargetGreedy(*target, one_token, 20));
}

TEST(Spec, ProposalsAreClampedToTheRequestedLength) {
  const std::unique_ptr<Qwen2Model> target = Target();
  SpecStats stats;
  // After the prompt pass, 5 tokens fit 4 proposals and the target's own token,
  // whatever k asks for.
  EXPECT_EQ(uinfer::speculative_generate(*target, *target, Prompt(0), 6, kGreedy,
                                         Proposals(1000000000), &stats),
            TargetGreedy(*target, Prompt(0), 6));
  EXPECT_EQ(stats.proposed, 4);
  EXPECT_EQ(stats.target_steps, 2);
}

// The last generated token never needs a position, so prompt + n_new - 1
// positions may be used, up to the last one the models support.
TEST(Spec, FillsTheContextExactly) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  const std::vector<int32_t>& prompt = Prompt(2);
  const int n_new = target->config().max_pos - static_cast<int>(prompt.size()) + 1;
  const std::vector<int32_t> expected = TargetGreedy(*target, prompt, n_new);
  EXPECT_EQ(uinfer::speculative_generate(*target, *draft, prompt, n_new, kGreedy, Proposals(8)),
            expected);
  EXPECT_EQ(uinfer::speculative_generate(*target, *target, prompt, n_new, kGreedy, Proposals(8)),
            expected);
  ExpectError(
      [&] {
        uinfer::speculative_generate(*target, *draft, prompt, n_new + 1, kGreedy, Proposals(8));
      },
      "need 513 positions, but the target's context limit is 512");

  uinfer::Weights short_weights = Fixture().weights;
  short_weights.config.max_pos = 300;
  const std::unique_ptr<Qwen2Model> short_draft = RefModel(std::move(short_weights));
  EXPECT_EQ(uinfer::speculative_generate(*target, *short_draft, prompt, 101, kGreedy).size(), 101u);
  ExpectError([&] { uinfer::speculative_generate(*target, *short_draft, prompt, 102, kGreedy); },
              "need 301 positions, but the draft's context limit is 300");
}

// On the Metal backend the memory for keys and values is set when the model is
// loaded. A run that does not fit must fail before its first token.
TEST(Spec, MetalModelsLimitTheRunToWhatTheyWereLoadedFor) {
  if (!uinfer::metal_available()) {
    GTEST_SKIP() << "no Metal device or not in this build";
  }
  constexpr int kNew = 20;
  const std::vector<int32_t>& prompt = Prompt(0);
  const int needed = static_cast<int>(prompt.size()) + kNew - 1;
  const auto load = [](uinfer::Weights weights, int max_seq) {
    uinfer::LoadOptions options;
    options.backend = uinfer::Backend::Metal;
    options.max_seq = max_seq;
    return Qwen2Model::from_weights(std::move(weights), options);
  };
  const auto target = load(Fixture().weights, needed);
  const auto draft = load(uinfer::test::Perturbed(Fixture().weights, 0.3, 5), needed);
  EXPECT_EQ(uinfer::speculative_generate(*target, *draft, prompt, kNew, kGreedy, Proposals(3)),
            TargetGreedy(*Target(), prompt, kNew));

  SpecOptions options = Proposals(3);
  int reported = 0;
  options.on_token = [&](int32_t) { ++reported; };
  const auto short_target = load(Fixture().weights, needed - 1);
  const auto short_draft = load(Fixture().weights, needed - 1);
  const std::string limit = "context limit is " + std::to_string(needed - 1);
  ExpectError(
      [&] { uinfer::speculative_generate(*short_target, *draft, prompt, kNew, kGreedy, options); },
      "the target's " + limit);
  ExpectError(
      [&] { uinfer::speculative_generate(*target, *short_draft, prompt, kNew, kGreedy, options); },
      "the draft's " + limit);
  EXPECT_EQ(reported, 0);
}

TEST(Spec, CacheCapacityLimitsTheRun) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  const std::vector<int32_t>& prompt = Prompt(0);
  constexpr int kNew = 40;
  const int needed = static_cast<int>(prompt.size()) + kNew - 1;
  const auto run = [&](int target_capacity, int draft_capacity) {
    KVCache target_cache(target->config(), target_capacity);
    KVCache draft_cache(draft->config(), draft_capacity);
    return SpeculativeGenerate(
        *target, *draft, target_cache, draft_cache, prompt, kNew, kGreedy, [] { return 0.5; },
        SpecOptions{}, nullptr);
  };
  EXPECT_EQ(run(needed, needed), TargetGreedy(*target, prompt, kNew));
  ExpectError([&] { run(needed - 1, needed); }, "the target's context limit is 54");
  ExpectError([&] { run(needed, needed - 1); }, "the draft's context limit is 54");
}

// For every token the greedy output contains, using it as the stop token cuts
// the output right after its first occurrence. The occurrences fall on accepted
// proposals, on replacements and on the target's own tokens.
TEST(Spec, StopTokenEndsTheOutput) {
  constexpr int kNew = 64;
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  const std::vector<int32_t> full = TargetGreedy(*target, Prompt(0), kNew);
  const std::set<int32_t> distinct(full.begin(), full.end());
  ASSERT_GT(distinct.size(), 1u);
  for (Qwen2Model* drafter : {target.get(), draft.get()}) {
    for (const int32_t stop : distinct) {
      for (const int k : {1, 3, 8}) {
        SCOPED_TRACE("stop " + std::to_string(stop) + ", k " + std::to_string(k));
        const std::vector<int32_t> expected(full.begin(),
                                            std::find(full.begin(), full.end(), stop) + 1);
        SpecOptions options = Proposals(k);
        // The first entry never occurs.
        options.stop_ids = {-1, stop};
        std::vector<int32_t> seen;
        options.on_token = [&seen](int32_t token) { seen.push_back(token); };
        SpecStats stats;
        EXPECT_EQ(uinfer::speculative_generate(*target, *drafter, Prompt(0), kNew, kGreedy, options,
                                               &stats),
                  expected);
        // The callback gets everything but the stop token.
        EXPECT_EQ(seen, std::vector<int32_t>(expected.begin(), expected.end() - 1));
        // Accepted proposals are all part of the output; each pass adds a token
        // of its own unless the stop token was an accepted proposal.
        const int64_t emitted = static_cast<int64_t>(expected.size());
        EXPECT_GE(stats.accepted + stats.target_steps, emitted);
        EXPECT_LE(stats.accepted + stats.target_steps, emitted + 1);
      }
    }
  }
}

// An accepted stop proposal ends the sequence without a token after it, and the
// caches keep the usual invariant.
TEST(Spec, AcceptedStopProposalEndsTheRound) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::vector<int32_t> full = TargetGreedy(*target, Prompt(0), 64);
  const auto change =
      std::find_if(full.begin(), full.end(), [&](int32_t token) { return token != full.front(); });
  ASSERT_NE(change, full.end());
  const int stop_index = static_cast<int>(change - full.begin());
  ASSERT_GE(stop_index, 2);
  KVCache target_cache(target->config(), 128);
  KVCache draft_cache(target->config(), 128);
  SpeculativeDecoder decoder(*target, *target, target_cache, draft_cache, Prompt(0), kGreedy,
                             {*change}, [] { return 0.5; });
  EXPECT_FALSE(decoder.finished());
  const uinfer::detail::RoundResult result = decoder.round(stop_index + 5);
  EXPECT_EQ(result.proposed, stop_index);
  EXPECT_EQ(result.accepted, stop_index);
  EXPECT_TRUE(decoder.finished());
  const int length = static_cast<int>(decoder.tokens().size());
  EXPECT_EQ(length, static_cast<int>(Prompt(0).size()) + stop_index + 1);
  EXPECT_EQ(target_cache.size(), length - 1);
  EXPECT_EQ(draft_cache.size(), length - 1);
  ExpectError([&] { decoder.round(1); }, "already ended with a stop token");
}

TEST(Spec, OnTokenReceivesEveryTokenInOrder) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  std::vector<int32_t> seen;
  SpecOptions options;
  options.on_token = [&seen](int32_t token) { seen.push_back(token); };
  const std::vector<int32_t> ids = uinfer::speculative_generate(
      *target, *draft, Prompt(0), 50, {.temperature = 1.0f, .seed = 3}, options);
  EXPECT_EQ(ids.size(), 50u);
  EXPECT_EQ(seen, ids);
}

TEST(Spec, SeedDeterminesTheOutput) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> draft = PerturbedDraft();
  const auto run = [&](uint64_t seed) {
    return uinfer::speculative_generate(*target, *draft, Prompt(0), 64,
                                        {.temperature = 0.8f, .top_p = 0.95f, .seed = seed});
  };
  const std::vector<int32_t> first = run(7);
  EXPECT_EQ(first.size(), 64u);
  EXPECT_EQ(run(7), first);
  EXPECT_NE(run(8), first);
}

TEST(Spec, RejectsInvalidInput) {
  const std::unique_ptr<Qwen2Model> target = Target();
  const std::unique_ptr<Qwen2Model> toy = RefModel(uinfer::test::ToyWeights(1));
  const std::vector<int32_t>& prompt = Prompt(0);
  const auto run = [&](Qwen2Model& draft, std::span<const int32_t> ids, int n_new, int k) {
    return uinfer::speculative_generate(*target, draft, ids, n_new, kGreedy, Proposals(k));
  };
  ExpectError([&] { run(*target, prompt, 4, 0); }, "k must be >= 1, got 0");
  ExpectError([&] { run(*target, prompt, 0, 4); }, "n_new must be >= 1, got 0");
  ExpectError([&] { run(*target, {}, 4, 4); }, "prompt must contain at least one token");
  ExpectError([&] { run(*toy, prompt, 4, 4); }, "vocabulary sizes differ: target 512, draft 8");
  KVCache used(target->config(), 64);
  KVCache empty(target->config(), 64);
  used.set_size(1);
  ExpectError(
      [&] {
        SpeculativeGenerate(
            *target, *target, empty, used, prompt, 4, kGreedy, [] { return 0.5; }, SpecOptions{},
            nullptr);
      },
      "caches must be empty");
}
