#include "../../src/runtime/chunk_queue.h"

#include <atomic>
#include <cstdint>
#include <optional>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

using uinfer::detail::Chunk;
using uinfer::detail::ChunkQueue;
using uinfer::detail::Partition;

TEST(ChunkQueue, HandsOutEveryIndexInOrder) {
  ChunkQueue queue;
  queue.Open(1, 1, 4);
  EXPECT_EQ(queue.Take(1), std::optional<uint32_t>(1));
  EXPECT_EQ(queue.Take(1), std::optional<uint32_t>(2));
  EXPECT_EQ(queue.Take(1), std::optional<uint32_t>(3));
  EXPECT_EQ(queue.Take(1), std::nullopt);
  EXPECT_EQ(queue.Take(1), std::nullopt);
}

TEST(ChunkQueue, LateThreadGetsNothingFromTheNextJob) {
  ChunkQueue queue;
  queue.Open(1, 0, 1);
  EXPECT_EQ(queue.Take(1), std::optional<uint32_t>(0));
  // The next job has more chunks, so only the job number can stop a thread
  // that still holds the old one.
  queue.Open(2, 0, 3);
  EXPECT_EQ(queue.Take(1), std::nullopt);
  EXPECT_EQ(queue.Take(2), std::optional<uint32_t>(0));
  EXPECT_EQ(queue.Take(1), std::nullopt);
  EXPECT_EQ(queue.Take(2), std::optional<uint32_t>(1));
  EXPECT_EQ(queue.Take(2), std::optional<uint32_t>(2));
  EXPECT_EQ(queue.Take(2), std::nullopt);
}

TEST(ChunkQueue, HoldsTheLargestJob) {
  ChunkQueue queue;
  const uint32_t count = static_cast<uint32_t>(ChunkQueue::kMaxChunks);
  queue.Open(0xffffffffu, count - 1, count);
  EXPECT_EQ(queue.Take(0xffffffffu), std::optional<uint32_t>(count - 1));
  EXPECT_EQ(queue.Take(0xffffffffu), std::nullopt);
}

TEST(ChunkQueue, ConcurrentThreadsTakeEachIndexOnce) {
  constexpr uint32_t kCount = 20000;
  ChunkQueue queue;
  queue.Open(7, 0, kCount);
  std::vector<std::atomic<int>> hits(kCount);
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] {
      while (const std::optional<uint32_t> index = queue.Take(7)) {
        hits[*index].fetch_add(1);
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  for (const std::atomic<int>& hit : hits) {
    ASSERT_EQ(hit.load(), 1);
  }
}

TEST(Partition, MoreChunksStillCoverTheRangeInOrder) {
  for (int64_t max_chunks : {int64_t{1}, int64_t{5}, int64_t{40}, int64_t{1000}}) {
    for (int64_t total : {int64_t{1}, int64_t{16}, int64_t{17}, int64_t{896}, int64_t{4865}}) {
      const Partition partition(3, 3 + total, 16, max_chunks);
      ASSERT_GE(partition.count(), 1);
      ASSERT_LE(partition.count(), max_chunks);
      int64_t expected = 3;
      for (int64_t i = 0; i < partition.count(); ++i) {
        const Chunk chunk = partition.chunk(i);
        EXPECT_EQ(chunk.begin, expected);
        EXPECT_LT(chunk.begin, chunk.end);
        EXPECT_EQ((chunk.begin - 3) % 16, 0);
        expected = chunk.end;
      }
      EXPECT_EQ(expected, 3 + total);
    }
  }
}
