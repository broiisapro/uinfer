// The model on the graphics backend. The backend's own forward pass is tested in
// tests/metal; here it is the hand-over from Qwen2Model.

#include <uinfer/metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/paged_kv.h>

#include "fixture.h"

namespace {

using Quant = uinfer::LoadOptions::Quant;

uinfer::LoadOptions Options(uinfer::Backend backend, Quant quant = Quant::F32) {
  uinfer::LoadOptions options;
  options.backend = backend;
  options.quant = quant;
  options.threads = 1;
  options.max_seq = 64;
  return options;
}

}  // namespace

TEST(MetalSession, UnavailableBackendIsNamedBeforeAnythingIsRead) {
  if (uinfer::metal_available()) {
    GTEST_SKIP() << "this system has a Metal device";
  }
  const auto message = [](auto&& call) -> std::string {
    try {
      call();
    } catch (const uinfer::Error& error) {
      return error.what();
    }
    return {};
  };
  const uinfer::LoadOptions options = Options(uinfer::Backend::Metal);
  const std::string prefix = "metal backend unavailable: ";
  EXPECT_EQ(message([&] {
              uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""), options);
            }).rfind(prefix, 0),
            0u);
  EXPECT_EQ(message([&] {
              uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath("missing"), options);
            }).rfind(prefix, 0),
            0u);
  EXPECT_EQ(message([&] {
              uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights, options);
            }).rfind(prefix, 0),
            0u);
}

// The keys and values on the device belong to one cache. A copy of that cache,
// or a new one in the same place in memory, must not go on with them.
TEST(MetalSession, OnlyTheCacheThatStartedGoesOn) {
  if (!uinfer::metal_available()) {
    GTEST_SKIP() << "no Metal device or not in this build";
  }
  const auto model = uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights,
                                                      Options(uinfer::Backend::Metal));
  std::vector<float> logits(static_cast<size_t>(model->config().vocab));
  const std::vector<int32_t> first = {5, 80, 13, 42};
  const std::vector<int32_t> other = {9, 9, 200, 311, 17, 3};
  const std::vector<int32_t> next = {7};
  std::optional<uinfer::KVCache> cache;
  cache.emplace(model->config(), 32);
  model->forward(first, 0, *cache, logits);

  const uinfer::KVCache snapshot = *cache;
  cache->clear();
  model->forward(other, 0, *cache, logits);
  *cache = snapshot;
  EXPECT_THROW(model->forward(next, 4, *cache, logits), uinfer::Error);
  EXPECT_EQ(cache->size(), 4);

  model->forward(first, 0, *cache, logits);
  cache.emplace(model->config(), 32);
  EXPECT_THROW(model->forward(next, 4, *cache, logits), uinfer::Error);

  model->forward(first, 0, *cache, logits);
  EXPECT_NO_THROW(model->forward(next, 4, *cache, logits));
}

TEST(MetalSession, PositionsEndWhereTheDeviceMemoryEnds) {
  uinfer::LoadOptions options = Options(uinfer::Backend::Ref);
  options.max_seq = 6;
  const auto ref =
      uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights, options);
  EXPECT_EQ(ref->max_positions(), ref->config().max_pos);
  if (!uinfer::metal_available()) {
    GTEST_SKIP() << "no Metal device or not in this build";
  }
  options.backend = uinfer::Backend::Metal;
  const auto metal =
      uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights, options);
  EXPECT_EQ(metal->max_positions(), 6);
  uinfer::KVCache cache(metal->config(), 32);
  std::vector<float> logits(static_cast<size_t>(metal->config().vocab));
  const std::vector<int32_t> tokens = {5, 80, 13, 42, 7, 0, 96};
  try {
    metal->forward(tokens, 0, cache, logits);
    FAIL() << "seven positions fit into six";
  } catch (const uinfer::Error& error) {
    EXPECT_NE(std::string(error.what()).find("loaded for on the metal backend"), std::string::npos)
        << error.what();
  }
  EXPECT_EQ(cache.size(), 0);
  EXPECT_NO_THROW(metal->forward(std::span(tokens).first(6), 0, cache, logits));
}

TEST(MetalSession, RunsLikeAProcessorBackend) {
  if (!uinfer::metal_available()) {
    GTEST_SKIP() << "no Metal device or not in this build";
  }
  for (const Quant quant : {Quant::F32, Quant::Int8, Quant::Bf16}) {
    const auto ref = uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights,
                                                      Options(uinfer::Backend::Ref, quant));
    const auto metal = uinfer::Qwen2Model::load(uinfer::test::TinyFixturePath(""),
                                                Options(uinfer::Backend::Metal, quant));
    EXPECT_STREQ(metal->kernels().name, "metal");
    const size_t vocab = static_cast<size_t>(ref->config().vocab);
    uinfer::KVCache ref_cache(ref->config(), 80);
    uinfer::KVCache metal_cache(metal->config(), 80);
    const std::vector<int32_t> tokens = {5, 80, 13, 13, 42, 7, 0, 96, 31, 200, 311, 8};
    const std::span<const int32_t> all(tokens);

    const auto step = [&](std::span<const int32_t> part, int pos0, bool every) {
      std::vector<float> expected(vocab * (every ? part.size() : 1));
      std::vector<float> actual(expected.size());
      ref->forward(part, pos0, ref_cache, expected, every);
      metal->forward(part, pos0, metal_cache, actual, every);
      EXPECT_EQ(metal_cache.size(), ref_cache.size());
      double worst = 0.0;
      for (size_t i = 0; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - expected[i]));
      }
      EXPECT_LE(worst, 1e-3) << uinfer::quant_name(quant) << " at " << pos0;
    };
    step(all.first(6), 0, true);
    step(all.subspan(6, 1), 6, false);
    step(all.subspan(7, 1), 7, false);
    // Back to an earlier position and on with other tokens.
    ref_cache.truncate(4);
    metal_cache.truncate(4);
    step(all.subspan(9, 3), 4, true);

    // A second sequence can start, but not go on where another one stands.
    std::vector<float> logits(vocab);
    uinfer::KVCache other(metal->config(), 80);
    EXPECT_THROW(metal->forward(all.first(1), 4, other, logits), uinfer::Error);
    EXPECT_THROW(metal->forward(all.first(1), 8, metal_cache, logits), uinfer::Error);
    const std::vector<int32_t> too_long(65, 1);
    EXPECT_THROW(metal->forward(too_long, 0, metal_cache, logits), uinfer::Error);
    // The refused calls left the sequence alone.
    step(all.first(1), 7, false);
    metal->forward(all.first(2), 0, other, logits);
    EXPECT_THROW(metal->forward(all.first(1), 8, metal_cache, logits), uinfer::Error);
    metal_cache.clear();
    ref_cache.clear();
    step(all.first(6), 0, true);
    step(all.first(2), 0, true);  // Starting again works without clear() too.

    uinfer::PagedKVPool pool(metal->config(), 2);
    uinfer::BlockTable table;
    EXPECT_THROW(metal->forward_paged(all.first(1), 0, pool, table, logits), uinfer::Error);
    const uinfer::BatchItem item{1, 0, &table};
    EXPECT_THROW(metal->forward_batch({&item, 1}, pool, logits), uinfer::Error);
  }
}
