#include <uinfer/paged_kv.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#include "fixture.h"

namespace {

using uinfer::BlockTable;
using uinfer::PagedKVPool;

std::unique_ptr<uinfer::Qwen2Model> TinyModel(
    uinfer::Backend backend, int threads,
    uinfer::LoadOptions::Quant quant = uinfer::LoadOptions::Quant::F32) {
  uinfer::LoadOptions options;
  options.backend = backend;
  options.quant = quant;
  options.threads = threads;
  options.max_seq = 512;
  return uinfer::Qwen2Model::from_weights(uinfer::test::LoadTinyFixture().weights, options);
}

// A different, reproducible token stream per sequence.
std::vector<int32_t> Tokens(int sequence, int count, int vocab) {
  std::vector<int32_t> tokens(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    tokens[static_cast<size_t>(i)] = (sequence * 131 + i * 37 + i * i * 5 + 1) % vocab;
  }
  return tokens;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// One sequence that runs on both caches side by side.
struct Pair {
  std::vector<int32_t> tokens;
  uinfer::KVCache cache;
  BlockTable table;
  int done = 0;
};

// Feeds the next `count` tokens of `pair` to both caches and compares logits.
void Step(uinfer::Qwen2Model& model, PagedKVPool& pool, Pair& pair, int count) {
  const size_t vocab = static_cast<size_t>(model.config().vocab);
  const std::span<const int32_t> tokens(pair.tokens.data() + pair.done, static_cast<size_t>(count));
  std::vector<float> expected(vocab * static_cast<size_t>(count));
  std::vector<float> actual(expected.size());
  model.forward(tokens, pair.done, pair.cache, expected, true);
  model.forward_paged(tokens, pair.done, pool, pair.table, actual, true);
  pair.done += count;
  EXPECT_TRUE(SameBits(actual, expected)) << "after " << pair.done << " positions";
  EXPECT_EQ(pair.table.size, pair.done);
  EXPECT_EQ(static_cast<int>(pair.table.blocks.size()),
            (pair.done + pool.block_tokens() - 1) / pool.block_tokens());
}

void Release(PagedKVPool& pool, BlockTable& table) {
  for (const int block : table.blocks) {
    pool.free_block(block);
  }
  table = {};
}

void CheckInterleaved(uinfer::Backend backend, uinfer::LoadOptions::Quant quant, int threads,
                      int block_tokens) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel(backend, threads, quant);
  constexpr int kSequences = 8;
  constexpr int kLength = 60;
  PagedKVPool pool(model->config(), kSequences * (kLength / block_tokens + 1), block_tokens);
  // Take and return the blocks in a scrambled order, so that no sequence gets
  // neighbouring ones.
  std::vector<int> blocks;
  for (int block = pool.alloc_block(); block >= 0; block = pool.alloc_block()) {
    blocks.push_back(block);
  }
  for (size_t stride_start = 0; stride_start < 3; ++stride_start) {
    for (size_t i = stride_start; i < blocks.size(); i += 3) {
      pool.free_block(blocks[i]);
    }
  }

  std::vector<Pair> pairs;
  for (int s = 0; s < kSequences; ++s) {
    pairs.push_back({Tokens(s, kLength, model->config().vocab),
                     uinfer::KVCache(model->config(), kLength), BlockTable{}, 0});
  }
  // Prompts of different lengths, around the block boundaries.
  const int prompt[kSequences] = {1, 15, 16, 17, 31, 32, 33, 5};
  for (int s = 0; s < kSequences; ++s) {
    Step(*model, pool, pairs[static_cast<size_t>(s)], prompt[s]);
  }
  // Then one token each in turn, with the odd longer piece.
  for (int round = 0; round < 24; ++round) {
    for (int s = 0; s < kSequences; ++s) {
      Step(*model, pool, pairs[static_cast<size_t>(s)], (round + s) % 11 == 0 ? 3 : 1);
      if (pairs[static_cast<size_t>(s)].done + 3 > kLength) {
        // This sequence is finished: a new one takes over its blocks.
        Pair& pair = pairs[static_cast<size_t>(s)];
        Release(pool, pair.table);
        pair.cache.clear();
        pair.done = 0;
        pair.tokens = Tokens(s + 100, kLength, model->config().vocab);
      }
    }
  }
  std::set<int> used;
  size_t held = 0;
  for (Pair& pair : pairs) {
    used.insert(pair.table.blocks.begin(), pair.table.blocks.end());
    held += pair.table.blocks.size();
    Release(pool, pair.table);
  }
  EXPECT_EQ(used.size(), held) << "two sequences shared a block";
  EXPECT_EQ(pool.free_blocks(), pool.total_blocks());
}

}  // namespace

TEST(PagedKV, MatchesContiguous) {
  CheckInterleaved(uinfer::Backend::Ref, uinfer::LoadOptions::Quant::F32, 1, 16);
  CheckInterleaved(uinfer::Backend::Ref, uinfer::LoadOptions::Quant::Int8, 1, 16);
  CheckInterleaved(uinfer::Backend::Ref, uinfer::LoadOptions::Quant::F32, 4, 16);
  CheckInterleaved(uinfer::Backend::Ref, uinfer::LoadOptions::Quant::F32, 1, 1);
  CheckInterleaved(uinfer::Backend::Ref, uinfer::LoadOptions::Quant::F32, 1, 7);
}

TEST(PagedKV, MatchesContiguousOnTheFastBackend) {
  // Both caches feed the same kernels the same rows in the same order.
  CheckInterleaved(uinfer::Backend::Auto, uinfer::LoadOptions::Quant::F32, 4, 16);
}

TEST(PagedKV, ExhaustedPoolLeavesTheTableUnchanged) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel(uinfer::Backend::Ref, 1);
  const int vocab = model->config().vocab;
  PagedKVPool pool(model->config(), 3, 16);
  uinfer::KVCache cache(model->config(), 48);
  BlockTable table;
  std::vector<float> logits(static_cast<size_t>(vocab));
  std::vector<float> expected(logits.size());
  const std::vector<int32_t> tokens = Tokens(0, 80, vocab);
  const std::span<const int32_t> all(tokens);

  model->forward_paged(all.first(20), 0, pool, table, logits);
  model->forward(all.first(20), 0, cache, expected);
  const std::vector<int> blocks = table.blocks;
  ASSERT_EQ(blocks.size(), 2u);
  EXPECT_EQ(pool.free_blocks(), 1);

  // Needs two more blocks, but only one is free.
  EXPECT_THROW(model->forward_paged(all.subspan(20, 40), 20, pool, table, logits), uinfer::Error);
  EXPECT_EQ(table.blocks, blocks);
  EXPECT_EQ(table.size, 20);
  EXPECT_EQ(pool.free_blocks(), 1);

  // The sequence carries on as if nothing had happened.
  model->forward_paged(all.subspan(20, 1), 20, pool, table, logits);
  model->forward(all.subspan(20, 1), 20, cache, expected);
  EXPECT_TRUE(SameBits(logits, expected));
}

TEST(PagedKV, RejectedCallsChangeNothing) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel(uinfer::Backend::Ref, 1);
  const int vocab = model->config().vocab;
  PagedKVPool pool(model->config(), 4, 16);
  BlockTable table;
  std::vector<float> logits(static_cast<size_t>(vocab));
  const std::vector<int32_t> tokens = Tokens(0, 8, vocab);
  model->forward_paged(tokens, 0, pool, table, logits);

  const std::vector<int32_t> bad_token = {vocab};
  std::vector<float> short_logits(static_cast<size_t>(vocab) - 1);
  EXPECT_THROW(model->forward_paged(tokens, 7, pool, table, logits), uinfer::Error);
  EXPECT_THROW(model->forward_paged(tokens, 9, pool, table, logits), uinfer::Error);
  EXPECT_THROW(model->forward_paged({}, 8, pool, table, logits), uinfer::Error);
  EXPECT_THROW(model->forward_paged(bad_token, 8, pool, table, logits), uinfer::Error);
  EXPECT_THROW(model->forward_paged(tokens, 8, pool, table, short_logits), uinfer::Error);
  uinfer::ModelConfig other = model->config();
  other.n_layers += 1;
  PagedKVPool wrong(other, 4, 16);
  BlockTable empty;
  EXPECT_THROW(model->forward_paged(tokens, 0, wrong, empty, logits), uinfer::Error);
  EXPECT_EQ(wrong.free_blocks(), 4);
  EXPECT_TRUE(empty.blocks.empty());
  EXPECT_EQ(table.size, 8);
  EXPECT_EQ(table.blocks.size(), 1u);
  EXPECT_EQ(pool.free_blocks(), 3);
}

// Going back to an earlier length and continuing differently must match a
// contiguous cache that was cut at the same place.
TEST(PagedKV, RollbackMatchesTruncate) {
  const std::unique_ptr<uinfer::Qwen2Model> model = TinyModel(uinfer::Backend::Ref, 1);
  const int vocab = model->config().vocab;
  for (const int keep : {15, 16, 17, 30}) {
    PagedKVPool pool(model->config(), 4, 16);
    Pair pair{Tokens(1, 40, vocab), uinfer::KVCache(model->config(), 64), BlockTable{}, 0};
    Step(*model, pool, pair, 40);
    pair.cache.truncate(keep);
    const size_t blocks = static_cast<size_t>((keep + 15) / 16);
    while (pair.table.blocks.size() > blocks) {
      pool.free_block(pair.table.blocks.back());
      pair.table.blocks.pop_back();
    }
    pair.table.size = keep;
    pair.done = keep;
    pair.tokens = Tokens(2, 64, vocab);
    Step(*model, pool, pair, 1);
    Step(*model, pool, pair, 5);
  }
}

TEST(PagedKVPool, BlocksAreHandedOutOnceAndReturned) {
  const uinfer::ModelConfig config = uinfer::test::LoadTinyFixture().weights.config;
  PagedKVPool pool(config, 5, 4);
  EXPECT_EQ(pool.total_blocks(), 5);
  EXPECT_EQ(pool.block_tokens(), 4);
  std::set<int> blocks;
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(pool.free_blocks(), 5 - i);
    blocks.insert(pool.alloc_block());
  }
  EXPECT_EQ(blocks, (std::set<int>{0, 1, 2, 3, 4}));
  EXPECT_EQ(pool.alloc_block(), -1);
  EXPECT_EQ(pool.free_blocks(), 0);
  pool.free_block(3);
  EXPECT_THROW(pool.free_block(3), uinfer::Error);
  EXPECT_THROW(pool.free_block(5), uinfer::Error);
  EXPECT_THROW(pool.free_block(-1), uinfer::Error);
  EXPECT_EQ(pool.free_blocks(), 1);
  EXPECT_EQ(pool.alloc_block(), 3);
}

TEST(PagedKVPool, EveryRowHasItsOwnMemory) {
  uinfer::ModelConfig config = uinfer::test::LoadTinyFixture().weights.config;
  PagedKVPool pool(config, 3, 4);
  float value = 0.0f;
  for (const bool write : {true, false}) {
    value = 0.0f;
    for (int block = 0; block < 3; ++block) {
      for (int layer = 0; layer < config.n_layers; ++layer) {
        for (int head = 0; head < config.n_kv_heads; ++head) {
          for (int slot = 0; slot < 4; ++slot) {
            float* const rows[] = {pool.k(block, layer, head, slot),
                                   pool.v(block, layer, head, slot)};
            for (float* row : rows) {
              value += 1.0f;
              if (write) {
                std::fill(row, row + config.head_dim, value);
              } else {
                EXPECT_EQ(std::count(row, row + config.head_dim, value), config.head_dim);
              }
            }
          }
        }
      }
    }
  }
  // Slots of one block and head follow each other in memory.
  EXPECT_EQ(pool.k(1, 0, 0, 1), pool.k(1, 0, 0, 0) + config.head_dim);
  EXPECT_THROW(pool.k(3, 0, 0, 0), uinfer::Error);
  EXPECT_THROW(pool.k(0, config.n_layers, 0, 0), uinfer::Error);
  EXPECT_THROW(pool.v(0, 0, config.n_kv_heads, 0), uinfer::Error);
  EXPECT_THROW(pool.v(0, 0, 0, 4), uinfer::Error);
}

TEST(PagedKVPool, RejectsBadSizes) {
  const uinfer::ModelConfig config = uinfer::test::LoadTinyFixture().weights.config;
  EXPECT_THROW(PagedKVPool(config, 0, 16), uinfer::Error);
  EXPECT_THROW(PagedKVPool(config, 1, 0), uinfer::Error);
  // The size would wrap around to a small one.
  constexpr int kMost = std::numeric_limits<int>::max();
  EXPECT_THROW(PagedKVPool(config, kMost, kMost), uinfer::Error);
  EXPECT_THROW(PagedKVPool(config, 1 << 30, 1 << 30), uinfer::Error);
}
