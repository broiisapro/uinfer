#include <uinfer/threadpool.h>

#include <atomic>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

static_assert(std::is_same_v<decltype(std::declval<const uinfer::ThreadPool&>().size()), int>);

TEST(Contract, ThreadPool) {
  uinfer::ThreadPool pool(3);
  EXPECT_EQ(pool.size(), 3);
  EXPECT_THROW(uinfer::ThreadPool(0), uinfer::Error);

  // Every index in [begin, end) is covered exactly once, chunk starts are
  // begin + k*grain, and only the last chunk may end unaligned.
  constexpr int64_t kBegin = 3;
  constexpr int64_t kEnd = 251;
  constexpr int64_t kGrain = 16;
  std::vector<std::atomic<int>> hits(static_cast<size_t>(kEnd - kBegin));
  std::atomic<int64_t> covered{0};
  pool.parallel_for(kBegin, kEnd, kGrain, [&](int64_t begin, int64_t end) {
    EXPECT_LT(begin, end);
    EXPECT_GE(begin, kBegin);
    EXPECT_LE(end, kEnd);
    EXPECT_EQ((begin - kBegin) % kGrain, 0);
    EXPECT_TRUE((end - kBegin) % kGrain == 0 || end == kEnd);
    covered.fetch_add(end - begin);
    for (int64_t i = begin; i < end; ++i) {
      hits[static_cast<size_t>(i - kBegin)].fetch_add(1);
    }
  });
  EXPECT_EQ(covered.load(), kEnd - kBegin);
  for (const std::atomic<int>& hit : hits) {
    EXPECT_EQ(hit.load(), 1);
  }

  // An empty range calls nothing.
  int calls = 0;
  pool.parallel_for(7, 7, kGrain, [&](int64_t, int64_t) { ++calls; });
  EXPECT_EQ(calls, 0);

  // Invalid arguments are rejected.
  EXPECT_THROW(pool.parallel_for(5, 4, 1, [](int64_t, int64_t) {}), uinfer::Error);
  EXPECT_THROW(pool.parallel_for(0, 4, 0, [](int64_t, int64_t) {}), uinfer::Error);

  EXPECT_GE(uinfer::ThreadPool::default_threads(), 1);
}
