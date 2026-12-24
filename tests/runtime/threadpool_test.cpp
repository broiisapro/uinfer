#include <uinfer/threadpool.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

struct ChunkRecord {
  int64_t begin;
  int64_t end;
  std::thread::id thread;
};

std::vector<ChunkRecord> SortedByBegin(std::vector<ChunkRecord> chunks) {
  std::sort(chunks.begin(), chunks.end(),
            [](const ChunkRecord& a, const ChunkRecord& b) { return a.begin < b.begin; });
  return chunks;
}

// Runs one parallel_for and checks the full partition contract: exact coverage
// of [begin, end), grain-aligned starts, only a final unaligned chunk, at most
// size() contiguous chunks (times the queue's chunks per thread), and chunk 0 executed on the
// calling thread.
void CheckPartition(uinfer::ThreadPool& pool, int64_t begin, int64_t end, int64_t grain) {
  std::mutex mutex;
  std::vector<ChunkRecord> records;
  std::vector<std::atomic<int>> hits(static_cast<size_t>(end - begin));
  const std::thread::id caller = std::this_thread::get_id();

  pool.parallel_for(begin, end, grain, [&](int64_t chunk_begin, int64_t chunk_end) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      records.push_back({chunk_begin, chunk_end, std::this_thread::get_id()});
    }
    EXPECT_LT(chunk_begin, chunk_end);
    EXPECT_GE(chunk_begin, begin);
    EXPECT_LE(chunk_end, end);
    EXPECT_EQ((chunk_begin - begin) % grain, 0);
    for (int64_t i = chunk_begin; i < chunk_end; ++i) {
      hits[static_cast<size_t>(i - begin)].fetch_add(1);
    }
  });

  const std::vector<ChunkRecord> chunks = SortedByBegin(records);
  ASSERT_FALSE(chunks.empty());
  const int per_thread = pool.schedule() == uinfer::Schedule::Dynamic
                             ? uinfer::ThreadPool::kDynamicChunksPerThread
                             : 1;
  EXPECT_LE(chunks.size(), static_cast<size_t>(pool.size()) * per_thread);
  EXPECT_EQ(chunks.front().begin, begin);
  EXPECT_EQ(chunks.front().thread, caller);
  EXPECT_EQ(chunks.back().end, end);
  for (size_t i = 0; i < chunks.size(); ++i) {
    EXPECT_EQ((chunks[i].begin - begin) % grain, 0);
    if (i + 1 != chunks.size()) {
      EXPECT_EQ((chunks[i].end - chunks[i].begin) % grain, 0);
    }
    if (i > 0) {
      EXPECT_EQ(chunks[i - 1].end, chunks[i].begin);
    }
  }
  for (const std::atomic<int>& hit : hits) {
    EXPECT_EQ(hit.load(), 1);
  }
}

}  // namespace

TEST(ThreadPool, ParallelForCoversRangeExactlyOnce) {
  for (int threads : {1, 2, 3, 4, 8}) {
    uinfer::ThreadPool pool(threads);
    for (int64_t begin : {int64_t{0}, int64_t{3}}) {
      for (int64_t count :
           {int64_t{1}, int64_t{2}, int64_t{15}, int64_t{16}, int64_t{17}, int64_t{31}, int64_t{33},
            int64_t{64}, int64_t{100}, int64_t{251}, int64_t{1000}}) {
        for (int64_t grain :
             {int64_t{1}, int64_t{2}, int64_t{3}, int64_t{7}, int64_t{16}, int64_t{64}}) {
          CheckPartition(pool, begin, begin + count, grain);
        }
      }
    }
    int calls = 0;
    pool.parallel_for(7, 7, 16, [&](int64_t, int64_t) { ++calls; });
    EXPECT_EQ(calls, 0);
  }
}

TEST(ThreadPool, NestedAndRepeatedCalls) {
  uinfer::ThreadPool pool(4);

  std::atomic<int64_t> total{0};
  for (int i = 0; i < 10000; ++i) {
    pool.parallel_for(0, 100, 16,
                      [&](int64_t begin, int64_t end) { total.fetch_add(end - begin); });
  }
  EXPECT_EQ(total.load(), 10000 * 100);

  std::atomic<int64_t> nested_total{0};
  std::atomic<int> nested_chunks{0};
  std::atomic<bool> same_thread{true};
  pool.parallel_for(0, 256, 16, [&](int64_t begin, int64_t end) {
    const std::thread::id outer = std::this_thread::get_id();
    pool.parallel_for(begin, end, 4, [&](int64_t nested_begin, int64_t nested_end) {
      nested_chunks.fetch_add(1);
      if (std::this_thread::get_id() != outer) {
        same_thread.store(false);
      }
      nested_total.fetch_add(nested_end - nested_begin);
    });
  });
  EXPECT_EQ(nested_total.load(), 256);
  EXPECT_GT(nested_chunks.load(), 1);
  EXPECT_TRUE(same_thread.load());
}

TEST(ThreadPool, ChunksAreCacheLineAligned) {
  constexpr int64_t kElements = 4096;
  void* raw = std::aligned_alloc(64, static_cast<size_t>(kElements) * sizeof(float));
  ASSERT_NE(raw, nullptr);
  float* buffer = static_cast<float*>(raw);
  ASSERT_EQ(reinterpret_cast<uintptr_t>(buffer) % 64, 0u);

  uinfer::ThreadPool pool(4);
  std::atomic<int> chunks{0};
  std::atomic<bool> aligned{true};
  pool.parallel_for(0, kElements, 16, [&](int64_t begin, int64_t) {
    chunks.fetch_add(1);
    if (reinterpret_cast<uintptr_t>(buffer + begin) % 64 != 0) {
      aligned.store(false);
    }
  });
  EXPECT_GT(chunks.load(), 1);
  EXPECT_TRUE(aligned.load());
  std::free(raw);
}

TEST(ThreadPool, PartitionIsDeterministic) {
  constexpr int64_t kBegin = 3;
  constexpr int64_t kEnd = 251;
  constexpr int64_t kGrain = 16;

  const auto collect = [](uinfer::ThreadPool& pool) {
    std::mutex mutex;
    std::vector<ChunkRecord> records;
    pool.parallel_for(kBegin, kEnd, kGrain, [&](int64_t begin, int64_t end) {
      std::lock_guard<std::mutex> lock(mutex);
      records.push_back({begin, end, std::this_thread::get_id()});
    });
    return SortedByBegin(records);
  };

  uinfer::ThreadPool pool(4);
  const std::vector<ChunkRecord> baseline = collect(pool);
  ASSERT_FALSE(baseline.empty());
  for (int repeat = 0; repeat < 8; ++repeat) {
    const std::vector<ChunkRecord> chunks = collect(pool);
    ASSERT_EQ(chunks.size(), baseline.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
      EXPECT_EQ(chunks[i].begin, baseline[i].begin);
      EXPECT_EQ(chunks[i].end, baseline[i].end);
    }
  }

  uinfer::ThreadPool other(4);
  const std::vector<ChunkRecord> from_other_pool = collect(other);
  ASSERT_EQ(from_other_pool.size(), baseline.size());
  for (size_t i = 0; i < from_other_pool.size(); ++i) {
    EXPECT_EQ(from_other_pool[i].begin, baseline[i].begin);
    EXPECT_EQ(from_other_pool[i].end, baseline[i].end);
  }
}

TEST(ThreadPool, PropagatesException) {
  uinfer::ThreadPool pool(4);

  // A worker chunk throws: every chunk still runs and the exception is
  // rethrown on the calling thread.
  std::atomic<int> completed{0};
  try {
    pool.parallel_for(0, 1024, 16, [&](int64_t begin, int64_t) {
      completed.fetch_add(1);
      if (begin == 512) {
        throw std::runtime_error("worker chunk failed");
      }
    });
    FAIL() << "expected the exception to propagate";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "worker chunk failed");
  }
  EXPECT_EQ(completed.load(), 4);

  // An exception in the caller's chunk 0 propagates the same way.
  completed = 0;
  try {
    pool.parallel_for(0, 512, 16, [&](int64_t begin, int64_t) {
      completed.fetch_add(1);
      if (begin == 0) {
        throw std::logic_error("caller chunk failed");
      }
    });
    FAIL() << "expected the exception to propagate";
  } catch (const std::logic_error& error) {
    EXPECT_STREQ(error.what(), "caller chunk failed");
  }
  EXPECT_EQ(completed.load(), 4);

  // The pool stays usable after an exception.
  std::atomic<int64_t> sum{0};
  pool.parallel_for(0, 64, 16, [&](int64_t begin, int64_t end) { sum.fetch_add(end - begin); });
  EXPECT_EQ(sum.load(), 64);
}

TEST(ThreadPool, NestedExceptionPropagates) {
  uinfer::ThreadPool pool(4);
  std::atomic<int> outer_chunks{0};
  try {
    pool.parallel_for(0, 256, 16, [&](int64_t begin, int64_t end) {
      outer_chunks.fetch_add(1);
      pool.parallel_for(begin, end, 4, [&](int64_t nested_begin, int64_t) {
        if (nested_begin == begin) {
          throw std::runtime_error("nested failed");
        }
      });
    });
    FAIL() << "expected the exception to propagate";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ(error.what(), "nested failed");
  }
  EXPECT_EQ(outer_chunks.load(), 4);
}

TEST(ThreadPool, EveryThreadMixCoversRangeExactlyOnce) {
  for (const uinfer::Schedule schedule : {uinfer::Schedule::Static, uinfer::Schedule::Dynamic}) {
    for (const auto& [threads, efficiency] :
         {std::pair{1, 0}, std::pair{1, 1}, std::pair{4, 0}, std::pair{2, 3}, std::pair{4, 6}}) {
      uinfer::ThreadPool pool({threads, efficiency, schedule});
      EXPECT_EQ(pool.size(), threads + efficiency);
      EXPECT_EQ(pool.efficiency_threads(), efficiency);
      EXPECT_EQ(pool.schedule(), schedule);
      for (int64_t count : {int64_t{1}, int64_t{17}, int64_t{251}, int64_t{1000}}) {
        for (int64_t grain : {int64_t{1}, int64_t{16}}) {
          CheckPartition(pool, 3, 3 + count, grain);
        }
      }
    }
  }
}

TEST(ThreadPool, OptionsAreValidated) {
  EXPECT_THROW(uinfer::ThreadPool({0, 4, uinfer::Schedule::Dynamic}), uinfer::Error);
  EXPECT_THROW(uinfer::ThreadPool({1, -1, uinfer::Schedule::Dynamic}), uinfer::Error);
}

// The caller holds chunk 0 until every other chunk has run, so the one worker
// must take them all. With a fixed split this could never finish.
TEST(ThreadPool, FreeThreadTakesTheRemainingChunks) {
  uinfer::ThreadPool pool({1, 1, uinfer::Schedule::Dynamic});
  constexpr int kChunks = 2 * uinfer::ThreadPool::kDynamicChunksPerThread;
  std::atomic<int> others{0};
  std::atomic<int> on_caller{0};
  const std::thread::id caller = std::this_thread::get_id();
  pool.parallel_for(0, kChunks, 1, [&](int64_t begin, int64_t) {
    if (std::this_thread::get_id() == caller) {
      on_caller.fetch_add(1);
    }
    if (begin == 0) {
      while (others.load() < kChunks - 1) {
        std::this_thread::yield();
      }
    } else {
      others.fetch_add(1);
    }
  });
  EXPECT_EQ(others.load(), kChunks - 1);
  EXPECT_EQ(on_caller.load(), 1);
}

// The other way round: the worker is stuck in the first chunk it takes, the
// caller runs everything else, and parallel_for still waits for the worker.
TEST(ThreadPool, SlowWorkerIsWaitedForAndHoldsOnlyOneChunk) {
  uinfer::ThreadPool pool({1, 1, uinfer::Schedule::Dynamic});
  constexpr int kChunks = 2 * uinfer::ThreadPool::kDynamicChunksPerThread;
  std::atomic<bool> worker_started{false};
  std::atomic<int> on_caller{0};
  std::atomic<int> on_worker{0};
  const std::thread::id caller = std::this_thread::get_id();
  pool.parallel_for(0, kChunks, 1, [&](int64_t, int64_t) {
    if (std::this_thread::get_id() == caller) {
      while (!worker_started.load()) {
        std::this_thread::yield();
      }
      on_caller.fetch_add(1);
    } else {
      worker_started.store(true);
      while (on_caller.load() < kChunks - 1) {
        std::this_thread::yield();
      }
      on_worker.fetch_add(1);
    }
  });
  EXPECT_EQ(on_caller.load(), kChunks - 1);
  EXPECT_EQ(on_worker.load(), 1);
}

// Many short calls in a row, each with its own callback on the stack: a worker
// that arrives late must not touch the previous call's callback or take a chunk
// of the wrong call.
TEST(ThreadPool, ShortDynamicCallsBackToBack) {
  uinfer::ThreadPool pool({2, 3, uinfer::Schedule::Dynamic});
  for (int64_t call = 0; call < 5000; ++call) {
    const int64_t count = 2 + call % 37;
    std::vector<int64_t> out(static_cast<size_t>(count), -1);
    pool.parallel_for(0, count, 1, [&, call](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        out[static_cast<size_t>(i)] = call + i;
      }
    });
    for (int64_t i = 0; i < count; ++i) {
      ASSERT_EQ(out[static_cast<size_t>(i)], call + i);
    }
  }
}

TEST(ThreadPool, DynamicRunsEveryChunkAndPropagatesException) {
  uinfer::ThreadPool pool({2, 2, uinfer::Schedule::Dynamic});
  constexpr int kChunks = 4 * uinfer::ThreadPool::kDynamicChunksPerThread;
  for (int64_t failing : {int64_t{0}, int64_t{kChunks / 2}, int64_t{kChunks - 1}}) {
    std::atomic<int> completed{0};
    try {
      pool.parallel_for(0, kChunks, 1, [&](int64_t begin, int64_t) {
        completed.fetch_add(1);
        if (begin == failing) {
          throw std::runtime_error("chunk failed");
        }
      });
      FAIL() << "expected the exception to propagate";
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ(error.what(), "chunk failed");
    }
    EXPECT_EQ(completed.load(), kChunks);
  }
}

TEST(ThreadPool, NestedDynamicCallsStayOnTheirThread) {
  uinfer::ThreadPool pool({2, 2, uinfer::Schedule::Dynamic});
  std::atomic<int64_t> total{0};
  std::atomic<bool> same_thread{true};
  pool.parallel_for(0, 256, 16, [&](int64_t begin, int64_t end) {
    const std::thread::id outer = std::this_thread::get_id();
    pool.parallel_for(begin, end, 4, [&](int64_t nested_begin, int64_t nested_end) {
      if (std::this_thread::get_id() != outer) {
        same_thread.store(false);
      }
      total.fetch_add(nested_end - nested_begin);
    });
  });
  EXPECT_EQ(total.load(), 256);
  EXPECT_TRUE(same_thread.load());
}

TEST(ThreadPool, DefaultThreadsIsPCoreCount) {
  EXPECT_GE(uinfer::ThreadPool::default_threads(), 1);
#if defined(__APPLE__)
  int physical = 0;
  size_t size = sizeof(physical);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &physical, &size, nullptr, 0) == 0 &&
      physical > 0) {
    EXPECT_EQ(uinfer::ThreadPool::default_threads(), physical);
    return;
  }
#endif
  const unsigned int concurrency = std::thread::hardware_concurrency();
  EXPECT_EQ(uinfer::ThreadPool::default_threads(),
            concurrency > 0 ? static_cast<int>(concurrency) : 1);
}
