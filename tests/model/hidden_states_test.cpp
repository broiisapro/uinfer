#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/paged_kv.h>

#include "../../src/model/qwen2_internal.h"
#include "fixture.h"
#include "split_checkpoint.h"

namespace {

using uinfer::KVCache;
using uinfer::Qwen2Model;
using Quant = uinfer::LoadOptions::Quant;

const std::vector<int32_t> kTokens = {5, 80, 13, 13, 42, 7, 0, 96, 31, 200, 311, 8};

uinfer::LoadOptions Options(Quant quant = Quant::F32, std::string prefix = {}) {
  uinfer::LoadOptions options;
  options.backend = uinfer::Backend::Ref;
  options.quant = quant;
  options.threads = 1;
  options.tensor_prefix = std::move(prefix);
  return options;
}

class HiddenStates : public ::testing::Test {
 protected:
  void SetUp() override {
    folder_ = std::filesystem::temp_directory_path() /
              ("uinfer_split_" + std::to_string(::getpid()) + "_" +
               ::testing::UnitTest::GetInstance()->current_test_info()->name());
  }
  void TearDown() override { std::filesystem::remove_all(folder_); }

  std::filesystem::path folder_;
};

bool SameBits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// The final hidden states of kTokens from the whole tiny model.
std::vector<float> WholeModel(Quant quant) {
  const auto model = Qwen2Model::load(uinfer::test::TinyFixturePath(""), Options(quant));
  KVCache cache(model->config(), 32);
  std::vector<float> hidden(kTokens.size() * static_cast<size_t>(model->config().hidden));
  model->forward_hidden(kTokens, 0, cache, hidden);
  EXPECT_EQ(cache.size(), static_cast<int>(kTokens.size()));
  return hidden;
}

template <class F>
std::string ErrorOf(F&& call) {
  try {
    call();
  } catch (const uinfer::Error& error) {
    return error.what();
  }
  return {};
}

}  // namespace

TEST_F(HiddenStates, AreWhatTheOutputLayerSees) {
  const auto state =
      uinfer::detail::BuildForwardState(uinfer::test::LoadTinyFixture().weights, Options());
  const uinfer::ModelConfig& config = uinfer::detail::ForwardStateConfig(*state);
  KVCache cache(config, 32);
  std::vector<float> logits(static_cast<size_t>(config.vocab));
  std::vector<float> every_layer;
  uinfer::detail::RunForward(*state, kTokens, 0, cache, logits, false, &every_layer);
  const std::vector<float> hidden = WholeModel(Quant::F32);
  EXPECT_TRUE(SameBits(hidden, std::span<const float>(every_layer).last(hidden.size())));
}

TEST_F(HiddenStates, EmbeddingsTakeThePlaceOfTheLookup) {
  const uinfer::Weights weights = uinfer::test::LoadTinyFixture().weights;
  const size_t width = static_cast<size_t>(weights.config.hidden);
  std::vector<float> rows;
  for (const int32_t token : kTokens) {
    const float* row = weights.embed.data() + static_cast<size_t>(token) * width;
    rows.insert(rows.end(), row, row + width);
  }
  const auto model = Qwen2Model::from_weights(weights, Options());
  const std::vector<float> expected = WholeModel(Quant::F32);

  KVCache cache(model->config(), 32);
  std::vector<float> hidden(rows.size());
  model->forward_embeddings(rows, 0, cache, hidden);
  EXPECT_TRUE(SameBits(hidden, expected));

  // In pieces, and with the result written over the input.
  cache.clear();
  std::vector<float> in_place = rows;
  const std::span<float> all(in_place);
  model->forward_embeddings(all.first(5 * width), 0, cache, all.first(5 * width));
  model->forward_embeddings(all.subspan(5 * width, width), 5, cache, all.subspan(5 * width, width));
  model->forward_embeddings(all.subspan(6 * width), 6, cache, all.subspan(6 * width));
  EXPECT_TRUE(SameBits(in_place, expected));
}

TEST_F(HiddenStates, TwoPrefixedDecodersMatchTheWholeModel) {
  uinfer::test::WriteSplitCheckpoint(uinfer::test::TinyFixturePath(""), folder_);
  for (const Quant quant : {Quant::F32, Quant::Int8, Quant::Bf16}) {
    const auto first = Qwen2Model::load(folder_, Options(quant, uinfer::test::kFirstPrefix));
    const auto second = Qwen2Model::load(folder_, Options(quant, uinfer::test::kSecondPrefix));
    EXPECT_EQ(first->config().n_layers, 1);
    EXPECT_EQ(second->config().n_layers, 1);
    KVCache first_cache(first->config(), 32);
    KVCache second_cache(second->config(), 32);
    std::vector<float> hidden(kTokens.size() * static_cast<size_t>(first->config().hidden));
    first->forward_hidden(kTokens, 0, first_cache, hidden);
    second->forward_embeddings(hidden, 0, second_cache, hidden);
    EXPECT_TRUE(SameBits(hidden, WholeModel(quant))) << uinfer::quant_name(quant);
  }
}

TEST_F(HiddenStates, DecodersWithoutAnOutputLayerGiveNoLogits) {
  uinfer::test::WriteSplitCheckpoint(uinfer::test::TinyFixturePath(""), folder_);
  const auto model = Qwen2Model::load(folder_, Options(Quant::F32, uinfer::test::kSecondPrefix));
  KVCache cache(model->config(), 8);
  std::vector<float> logits(static_cast<size_t>(model->config().vocab));
  const std::span<const int32_t> token(kTokens.data(), 1);
  const auto says = [&](auto&& call) {
    EXPECT_NE(ErrorOf(call).find("no output layer"), std::string::npos) << ErrorOf(call);
  };
  says([&] { model->forward(token, 0, cache, logits); });
  uinfer::PagedKVPool pool(model->config(), 1);
  uinfer::BlockTable table;
  says([&] { model->forward_paged(token, 0, pool, table, logits); });
  const uinfer::BatchItem item{1, 0, &table};
  says([&] { model->forward_batch({&item, 1}, pool, logits); });
  EXPECT_EQ(cache.size(), 0);
  EXPECT_EQ(pool.free_blocks(), 1);
}

TEST_F(HiddenStates, WrongPrefixesAndTensorsAreNamed) {
  const std::filesystem::path tiny = uinfer::test::TinyFixturePath("");
  uinfer::test::WriteSplitCheckpoint(tiny, folder_);
  std::string message =
      ErrorOf([&] { Qwen2Model::load(folder_, Options(Quant::F32, "model.no.")); });
  EXPECT_NE(message.find("'model.no.'"), std::string::npos) << message;
  // Without a prefix the whole file is meant.
  EXPECT_THROW(Qwen2Model::load(folder_, Options()), uinfer::Error);

  const std::string extra = std::string(uinfer::test::kFirstPrefix) + "adapter.weight";
  uinfer::test::WriteSplitCheckpoint(tiny, folder_, extra);
  message =
      ErrorOf([&] { Qwen2Model::load(folder_, Options(Quant::F32, uinfer::test::kFirstPrefix)); });
  EXPECT_NE(message.find("unexpected tensors: " + extra), std::string::npos) << message;
  EXPECT_NO_THROW(Qwen2Model::load(folder_, Options(Quant::F32, uinfer::test::kSecondPrefix)));
}

// Going back without truncate() is allowed; the positions after it are dropped.
TEST_F(HiddenStates, SizeIsWhereTheLastCallEnded) {
  const auto model = Qwen2Model::load(uinfer::test::TinyFixturePath(""), Options());
  const size_t width = static_cast<size_t>(model->config().hidden);
  KVCache cache(model->config(), 8);
  const std::span<const int32_t> tokens(kTokens);
  std::vector<float> hidden(6 * width);
  std::vector<float> again(2 * width);
  std::vector<float> logits(static_cast<size_t>(model->config().vocab));
  model->forward_hidden(tokens.first(5), 0, cache, hidden);
  EXPECT_EQ(cache.size(), 5);
  model->forward_hidden(tokens.first(5), 0, cache, hidden);
  EXPECT_EQ(cache.size(), 5);
  model->forward_hidden(tokens.subspan(1, 2), 1, cache, again);
  EXPECT_EQ(cache.size(), 3);
  EXPECT_TRUE(std::equal(again.begin(), again.end(), hidden.begin() + width));
  model->forward(tokens.first(5), 0, cache, logits);
  EXPECT_EQ(cache.size(), 5);
  model->forward(tokens.first(5), 0, cache, logits);
  EXPECT_EQ(cache.size(), 5);
}

TEST_F(HiddenStates, BadCallsLeaveTheCacheAlone) {
  const auto model = Qwen2Model::load(uinfer::test::TinyFixturePath(""), Options());
  const size_t width = static_cast<size_t>(model->config().hidden);
  KVCache cache(model->config(), 4);
  std::vector<float> hidden(8 * width);
  const std::span<const int32_t> tokens(kTokens);
  const std::vector<float> rows(5 * width, 0.5f);
  const std::span<const float> input(rows);
  const std::vector<int32_t> bad = {model->config().vocab};
  EXPECT_THROW(model->forward_hidden({}, 0, cache, hidden), uinfer::Error);
  EXPECT_THROW(model->forward_hidden(bad, 0, cache, hidden), uinfer::Error);
  EXPECT_THROW(model->forward_hidden(tokens.first(5), 0, cache, hidden), uinfer::Error);
  EXPECT_THROW(model->forward_hidden(tokens.first(2), 0, cache,
                                     std::span<float>(hidden).first(2 * width - 1)),
               uinfer::Error);
  EXPECT_THROW(model->forward_embeddings({}, 0, cache, hidden), uinfer::Error);
  EXPECT_THROW(model->forward_embeddings(input.first(width + 1), 0, cache, hidden), uinfer::Error);
  EXPECT_THROW(model->forward_embeddings(input, 0, cache, hidden), uinfer::Error);
  EXPECT_EQ(cache.size(), 0);
}
