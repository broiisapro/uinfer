#include <uinfer/kv_cache.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <uinfer/config.h>
#include <uinfer/error.h>

namespace {

uinfer::ModelConfig TestConfig() {
  uinfer::ModelConfig config;
  config.hidden = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 3;
  config.head_dim = 4;
  return config;
}

constexpr int kMaxSeq = 5;

}  // namespace

TEST(KVCache, LayoutMatchesContract) {
  const uinfer::ModelConfig config = TestConfig();
  uinfer::KVCache cache(config, kMaxSeq);
  EXPECT_EQ(cache.size(), 0);
  EXPECT_EQ(cache.max_seq(), kMaxSeq);
  EXPECT_EQ(cache.config().n_layers, config.n_layers);

  float* const k_base = cache.k(0, 0, 0);
  float* const v_base = cache.v(0, 0, 0);

  for (int layer = 0; layer < config.n_layers; ++layer) {
    for (int head = 0; head < config.n_kv_heads; ++head) {
      for (int pos = 0; pos < kMaxSeq; ++pos) {
        const size_t index =
            (static_cast<size_t>(layer) * config.n_kv_heads + head) * kMaxSeq + pos;
        float* k_row = cache.k(layer, head, pos);
        float* v_row = cache.v(layer, head, pos);
        EXPECT_EQ(k_row, k_base + index * config.head_dim)
            << "k pointer for layer " << layer << " head " << head << " pos " << pos;
        EXPECT_EQ(v_row, v_base + index * config.head_dim)
            << "v pointer for layer " << layer << " head " << head << " pos " << pos;
        for (int d = 0; d < config.head_dim; ++d) {
          const float value = static_cast<float>(index * config.head_dim + d);
          k_row[d] = value;
          v_row[d] = -value;
        }
      }
    }
  }

  for (int layer = 0; layer < config.n_layers; ++layer) {
    for (int head = 0; head < config.n_kv_heads; ++head) {
      for (int pos = 0; pos < kMaxSeq; ++pos) {
        const size_t index =
            (static_cast<size_t>(layer) * config.n_kv_heads + head) * kMaxSeq + pos;
        for (int d = 0; d < config.head_dim; ++d) {
          const float value = static_cast<float>(index * config.head_dim + d);
          EXPECT_FLOAT_EQ(cache.k(layer, head, pos)[d], value);
          EXPECT_FLOAT_EQ(cache.v(layer, head, pos)[d], -value);
        }
      }
    }
  }
}

TEST(KVCache, TruncateKeepsPrefix) {
  uinfer::KVCache cache(TestConfig(), kMaxSeq);
  for (int pos = 0; pos < kMaxSeq; ++pos) {
    cache.k(1, 2, pos)[0] = static_cast<float>(100 + pos);
    cache.v(1, 2, pos)[0] = static_cast<float>(-100 - pos);
  }
  cache.set_size(kMaxSeq);
  EXPECT_EQ(cache.size(), kMaxSeq);

  cache.truncate(2);
  EXPECT_EQ(cache.size(), 2);
  EXPECT_FLOAT_EQ(cache.k(1, 2, 0)[0], 100.0f);
  EXPECT_FLOAT_EQ(cache.k(1, 2, 1)[0], 101.0f);
  EXPECT_FLOAT_EQ(cache.v(1, 2, 1)[0], -101.0f);
  // Dropped positions still hold their bytes; only the valid boundary moved.
  EXPECT_FLOAT_EQ(cache.k(1, 2, kMaxSeq - 1)[0], 104.0f);

  cache.set_size(4);
  EXPECT_EQ(cache.size(), 4);
  cache.truncate(4);
  EXPECT_EQ(cache.size(), 4);

  cache.clear();
  EXPECT_EQ(cache.size(), 0);
  cache.set_size(0);
  EXPECT_EQ(cache.size(), 0);
}

TEST(KVCache, OverflowThrows) {
  const uinfer::ModelConfig config = TestConfig();
  EXPECT_THROW(uinfer::KVCache(config, 0), uinfer::Error);
  EXPECT_THROW(uinfer::KVCache(config, -1), uinfer::Error);

  uinfer::KVCache cache(config, kMaxSeq);
  EXPECT_THROW(cache.k(0, 0, kMaxSeq), uinfer::Error);
  EXPECT_THROW(cache.v(0, 0, kMaxSeq), uinfer::Error);
  EXPECT_THROW(cache.k(0, 0, -1), uinfer::Error);
  EXPECT_THROW(cache.k(config.n_layers, 0, 0), uinfer::Error);
  EXPECT_THROW(cache.k(-1, 0, 0), uinfer::Error);
  EXPECT_THROW(cache.k(0, config.n_kv_heads, 0), uinfer::Error);
  EXPECT_THROW(cache.v(0, -1, 0), uinfer::Error);

  EXPECT_THROW(cache.set_size(kMaxSeq + 1), uinfer::Error);
  EXPECT_THROW(cache.set_size(-1), uinfer::Error);
  EXPECT_THROW(cache.truncate(1), uinfer::Error);
  EXPECT_THROW(cache.truncate(-1), uinfer::Error);

  cache.set_size(3);
  EXPECT_THROW(cache.truncate(4), uinfer::Error);
  EXPECT_NO_THROW(cache.truncate(3));
  EXPECT_NO_THROW(cache.clear());

  uinfer::ModelConfig bad = config;
  bad.n_layers = 0;
  EXPECT_THROW(uinfer::KVCache(bad, kMaxSeq), uinfer::Error);
  bad = config;
  bad.n_kv_heads = 0;
  EXPECT_THROW(uinfer::KVCache(bad, kMaxSeq), uinfer::Error);
  bad = config;
  bad.head_dim = 0;
  EXPECT_THROW(uinfer::KVCache(bad, kMaxSeq), uinfer::Error);
}
