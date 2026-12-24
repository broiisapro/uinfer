#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/model.h>
#include <uinfer/paged_kv.h>

#include "../../src/model/weight_format.h"
#include "fixture.h"

namespace {

using Quant = uinfer::LoadOptions::Quant;
using uinfer::BatchItem;
using uinfer::BlockTable;
using uinfer::PagedKVPool;

constexpr int kSequences = 8;
// Every rotation of the batch once.
constexpr int kSteps = 8;

std::unique_ptr<uinfer::Qwen2Model> WideModel(uinfer::Backend backend, Quant quant, int threads) {
  uinfer::LoadOptions options;
  options.backend = backend;
  options.quant = quant;
  options.threads = threads;
  return uinfer::Qwen2Model::from_weights(uinfer::test::WideWeights(), options);
}

int32_t Token(int sequence, int position, int vocab) {
  return (sequence * 31 + position * 17 + position * position * 3 + 2) % vocab;
}

std::vector<int32_t> Prompt(int sequence, int length, int vocab) {
  std::vector<int32_t> tokens;
  for (int i = 0; i < length; ++i) {
    tokens.push_back(Token(sequence, i, vocab));
  }
  return tokens;
}

// Runs sequences of different lengths twice, in batches and one by one, and
// returns the largest difference of any logit. Sequences sit out some steps, so
// the batch changes size and order.
double LargestDifference(uinfer::Qwen2Model& model, int block_tokens) {
  const int vocab = model.config().vocab;
  const size_t row = static_cast<size_t>(vocab);
  PagedKVPool pool(model.config(), 2 * kSequences * (48 / block_tokens + 1), block_tokens);
  std::vector<BlockTable> batched(kSequences);
  std::vector<BlockTable> alone(kSequences);
  std::vector<float> logits(row);
  // Prompts that end just before, at and just after a block boundary.
  const int prompt_lengths[kSequences] = {
      1, block_tokens - 1,     block_tokens,     block_tokens + 1,
      3, 2 * block_tokens - 1, block_tokens / 2, block_tokens * 3 / 2};
  for (int s = 0; s < kSequences; ++s) {
    const std::vector<int32_t> prompt = Prompt(s, prompt_lengths[s], vocab);
    model.forward_paged(prompt, 0, pool, batched[static_cast<size_t>(s)], logits);
    model.forward_paged(prompt, 0, pool, alone[static_cast<size_t>(s)], logits);
  }
  double largest = 0.0;
  for (int step = 0; step < kSteps; ++step) {
    std::vector<int> members;
    for (int i = 0; i < kSequences; ++i) {
      const int s = (i * 3 + step) % kSequences;
      if (step == 0 || (s + step) % 4 != 0) {
        members.push_back(s);
      }
    }
    if (step == kSteps - 1) {
      members.resize(1);
    }
    std::vector<BatchItem> items;
    for (const int s : members) {
      BlockTable& table = batched[static_cast<size_t>(s)];
      items.push_back({Token(s, table.size, vocab), table.size, &table});
    }
    std::vector<float> all(items.size() * row);
    model.forward_batch(items, pool, all);
    for (size_t b = 0; b < members.size(); ++b) {
      BlockTable& table = alone[static_cast<size_t>(members[b])];
      const std::vector<int32_t> token = {items[b].token};
      model.forward_paged(token, table.size, pool, table, logits);
      EXPECT_EQ(batched[static_cast<size_t>(members[b])].size, table.size);
      for (size_t i = 0; i < row; ++i) {
        const double difference = std::fabs(static_cast<double>(all[b * row + i]) - logits[i]);
        largest = std::max(largest, difference);
      }
    }
  }
  return largest;
}

}  // namespace

TEST(Batch, EachSequenceMatchesSingle) {
  for (const Quant quant : uinfer::detail::AllQuants()) {
    if (quant == Quant::Int4 ||
        !uinfer::detail::SupportsQuant(*uinfer::kernels_for(uinfer::Backend::Ref), quant)) {
      continue;
    }
    for (const int threads : {1, 4}) {
      EXPECT_EQ(LargestDifference(*WideModel(uinfer::Backend::Ref, quant, threads), 4), 0.0)
          << uinfer::quant_name(quant) << " threads=" << threads;
    }
  }
  EXPECT_EQ(LargestDifference(*WideModel(uinfer::Backend::Ref, Quant::F32, 4), 5), 0.0);
}

TEST(Batch, EachSequenceMatchesSingleOnTheFastBackend) {
  // One row and several rows may take different kernels here.
  for (const Quant quant : {Quant::F32, Quant::Int8}) {
    const double largest = LargestDifference(*WideModel(uinfer::Backend::Auto, quant, 4), 16);
    std::printf("[uinfer] Batch %s max|delta|=%.3e\n", uinfer::quant_name(quant), largest);
    EXPECT_LE(largest, 1e-3) << uinfer::quant_name(quant);
  }
}

TEST(Batch, RefusedCallsChangeNothing) {
  const std::unique_ptr<uinfer::Qwen2Model> model = WideModel(uinfer::Backend::Ref, Quant::F32, 1);
  const int vocab = model->config().vocab;
  PagedKVPool pool(model->config(), 4, 4);
  BlockTable a;
  BlockTable b;
  std::vector<float> logits(static_cast<size_t>(vocab) * 3);
  // Both tables end at a block boundary; two blocks stay free.
  model->forward_paged(Prompt(0, 4, vocab), 0, pool, a, logits);
  model->forward_paged(Prompt(1, 4, vocab), 0, pool, b, logits);
  const std::vector<int> a_blocks = a.blocks;
  const std::vector<int> b_blocks = b.blocks;

  const auto refused = [&](std::vector<BatchItem> items, std::span<float> out) {
    EXPECT_THROW(model->forward_batch(items, pool, out), uinfer::Error);
    EXPECT_EQ(a.blocks, a_blocks);
    EXPECT_EQ(b.blocks, b_blocks);
    EXPECT_EQ(a.size, 4);
    EXPECT_EQ(b.size, 4);
    EXPECT_EQ(pool.free_blocks(), 2);
  };
  const std::span<float> out(logits);
  refused({}, out);
  refused({{1, 4, &a}, {1, 4, &a}}, out);
  refused({{1, 4, &a}, {1, 4, nullptr}}, out);
  refused({{1, 4, &a}, {1, 3, &b}}, out);
  refused({{1, 4, &a}, {1, 5, &b}}, out);
  refused({{1, 4, &a}, {vocab, 4, &b}}, out);
  refused({{1, 4, &a}, {-1, 4, &b}}, out);
  refused({{1, 4, &a}, {1, 4, &b}}, out.first(static_cast<size_t>(vocab) * 2 - 1));

  // The third sequence finds no block: the first two give theirs back.
  BlockTable c;
  refused({{1, 4, &a}, {1, 4, &b}, {1, 0, &c}}, out);
  EXPECT_TRUE(c.blocks.empty());

  const std::vector<BatchItem> items = {{1, 4, &a}, {2, 4, &b}};
  model->forward_batch(items, pool, logits);
  EXPECT_EQ(a.size, 5);
  EXPECT_EQ(b.size, 5);
  EXPECT_EQ(pool.free_blocks(), 0);
}
