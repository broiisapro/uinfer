#include <uinfer/kv_cache.h>

#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include <uinfer/config.h>
#include <uinfer/error.h>

static_assert(std::is_same_v<decltype(std::declval<uinfer::KVCache&>().k(0, 0, 0)), float*>);
static_assert(std::is_same_v<decltype(std::declval<uinfer::KVCache&>().v(0, 0, 0)), float*>);
static_assert(std::is_same_v<decltype(std::declval<const uinfer::KVCache&>().size()), int>);
static_assert(std::is_same_v<decltype(std::declval<const uinfer::KVCache&>().max_seq()), int>);
static_assert(std::is_same_v<decltype(std::declval<const uinfer::KVCache&>().config()),
                             const uinfer::ModelConfig&>);

TEST(Contract, KvCache) {
  uinfer::ModelConfig config;
  config.hidden = 64;
  config.n_layers = 2;
  config.n_heads = 4;
  config.n_kv_heads = 2;
  config.head_dim = 16;

  // max_seq must be >= 1; anything smaller is rejected at construction.
  EXPECT_THROW(uinfer::KVCache cache(config, 0), uinfer::Error);
}
