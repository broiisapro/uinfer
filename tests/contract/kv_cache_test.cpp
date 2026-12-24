#include <uinfer/kv_cache.h>

#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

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

TEST(Contract, KvCacheIdentity) {
  uinfer::ModelConfig config;
  config.n_layers = 1;
  config.n_kv_heads = 1;
  config.head_dim = 2;

  uinfer::KVCache cache(config, 8);
  const uint64_t first = cache.id();
  EXPECT_NE(first, 0u);
  cache.k(0, 0, 0)[0] = 1.0f;
  cache.set_size(4);
  cache.truncate(2);
  cache.clear();
  EXPECT_EQ(cache.id(), first);

  // An older copy put back is not the cache that ran in between.
  const uinfer::KVCache snapshot = cache;
  EXPECT_NE(snapshot.id(), first);
  cache = snapshot;
  EXPECT_NE(cache.id(), first);
  EXPECT_NE(cache.id(), snapshot.id());

  // A new cache at the same address.
  std::optional<uinfer::KVCache> slot(std::in_place, config, 8);
  const uint64_t old = slot->id();
  slot.emplace(config, 8);
  EXPECT_NE(slot->id(), old);

  // The content moves, and the number with it.
  std::vector<uinfer::KVCache> caches;
  caches.push_back(std::move(cache));
  const uint64_t moved = caches[0].id();
  caches.reserve(caches.capacity() + 1);
  EXPECT_EQ(caches[0].id(), moved);
  uinfer::KVCache target(config, 8);
  target = std::move(caches[0]);
  EXPECT_EQ(target.id(), moved);
  EXPECT_NE(caches[0].id(), moved);
}
