// Memory read bandwidth, the ceiling for every kernel whose weights do not fit
// in a cache. Like STREAM, but only the read side: the weights are read and
// never written. Run it alone with --benchmark_filter=bandwidth.

#include <benchmark/benchmark.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <thread>

#include <uinfer/cpu_info.h>
#include <uinfer/threadpool.h>

#include "bench_register.h"

namespace uinfer::bench {
namespace {

// Far larger than any cache of a desktop or laptop CPU, so that almost every
// byte of a pass comes from memory.
constexpr int64_t kBufferBytes = int64_t{512} << 20;
constexpr int64_t kWords = kBufferBytes / static_cast<int64_t>(sizeof(uint64_t));
// Threads take blocks of 1 MiB from a shared counter instead of one equal part
// each. Efficiency cores then read less instead of making the others wait.
constexpr int64_t kBlockWords = (int64_t{1} << 20) / static_cast<int64_t>(sizeof(uint64_t));
constexpr int64_t kBlocks = kWords / kBlockWords;
// Independent sums, enough to keep the loop limited by loads and not by adds.
constexpr int64_t kSums = 16;
static_assert(kWords % kBlockWords == 0 && kBlockWords % kSums == 0);

uint64_t SumBlock(const uint64_t* words) {
  uint64_t sums[kSums] = {};
  for (int64_t i = 0; i < kBlockWords; i += kSums) {
    for (int64_t j = 0; j < kSums; ++j) {
      sums[j] += words[i + j];
    }
  }
  uint64_t total = 0;
  for (const uint64_t sum : sums) {
    total += sum;
  }
  return total;
}

// Calls fn(first word of block) once for every block, from all threads.
template <class Fn>
void ForEachBlock(ThreadPool& pool, const Fn& fn) {
  std::atomic<int64_t> next{0};
  pool.parallel_for(0, pool.size(), 1, [&](int64_t, int64_t) {
    for (int64_t block = next.fetch_add(1, std::memory_order_relaxed); block < kBlocks;
         block = next.fetch_add(1, std::memory_order_relaxed)) {
      fn(block * kBlockWords);
    }
  });
}

void RunReadBandwidth(benchmark::State& state, int threads) {
  ThreadPool pool(threads);
  // new[] leaves the memory untouched: its pages appear when the threads that
  // will read them write to them first.
  const std::unique_ptr<uint64_t[]> buffer(new uint64_t[static_cast<size_t>(kWords)]);
  uint64_t* const words = buffer.get();
  ForEachBlock(pool, [words](int64_t first) {
    for (int64_t i = 0; i < kBlockWords; ++i) {
      words[first + i] = static_cast<uint64_t>(first + i);
    }
  });

  // The words are 0, 1, 2, ..., so the sum is known. Comparing it keeps the
  // compiler from dropping any read and shows that every block was read once.
  const uint64_t count = static_cast<uint64_t>(kWords);
  const uint64_t expected = count / 2 * (count - 1);
  double total_seconds = 0.0;
  double best_seconds = 0.0;
  for (auto _ : state) {
    std::atomic<uint64_t> sum{0};
    const auto start = std::chrono::steady_clock::now();
    ForEachBlock(pool, [words, &sum](int64_t first) {
      sum.fetch_add(SumBlock(words + first), std::memory_order_relaxed);
    });
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    total_seconds += seconds;
    best_seconds = best_seconds == 0.0 ? seconds : std::min(best_seconds, seconds);
    if (sum.load() != expected) {
      state.SkipWithError("wrong sum: a block was read twice or not at all");
      break;
    }
  }
  // GB is 10^9 bytes. best_GB/s is the fastest pass, which other programs on
  // the machine disturb least.
  const double gigabytes = static_cast<double>(kBufferBytes) * 1e-9;
  state.SetBytesProcessed(state.iterations() * kBufferBytes);
  if (best_seconds > 0.0) {
    state.counters["GB/s"] = static_cast<double>(state.iterations()) * gigabytes / total_seconds;
    state.counters["best_GB/s"] = gigabytes / best_seconds;
  }
}

// Thread counts to measure and what each stands for. Counts that coincide are
// one row; without known core counts, "all cores" is what the system reports.
std::map<int, std::string> ThreadCounts() {
  const CpuInfo& cpu = CpuInfo::get();
  std::map<int, std::string> counts;
  const auto add = [&counts](int threads, const std::string& what) {
    if (threads > 0) {
      std::string& label = counts[threads];
      label += label.empty() ? what : ", " + what;
    }
  };
  add(1, "1 thread");
  add(4, "4 threads");
  add(cpu.p_cores, "all performance cores");
  add(cpu.p_cores > 0 ? cpu.p_cores + cpu.e_cores
                      : static_cast<int>(std::thread::hardware_concurrency()),
      "all cores");
  return counts;
}

}  // namespace

void RegisterBandwidthBenchmarks() {
  for (const auto& [threads, label] : ThreadCounts()) {
    // Real time, so that the rates count the work of all threads and not the
    // CPU time of the first; it adds "/real_time" to the name.
    benchmark::RegisterBenchmark("bandwidth/read/t" + std::to_string(threads),
                                 [threads = threads, label = label](benchmark::State& state) {
                                   state.SetLabel(label);
                                   RunReadBandwidth(state, threads);
                                 })
        ->UseRealTime()
        ->Unit(benchmark::kMillisecond);
  }
}

}  // namespace uinfer::bench
