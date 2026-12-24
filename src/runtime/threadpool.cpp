#include <uinfer/threadpool.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(UINFER_HAVE_OPENMP)
#include <omp.h>
#endif

#include <uinfer/error.h>

#include "chunk_queue.h"

namespace uinfer {
namespace {

using detail::Chunk;
using detail::ChunkQueue;
using detail::Partition;

ThreadPoolOptions Validate(const ThreadPoolOptions& options) {
  if (options.threads < 1) {
    throw Error("ThreadPool: n_threads must be >= 1, got " + std::to_string(options.threads));
  }
  if (options.efficiency_threads < 0) {
    throw Error("ThreadPool: efficiency_threads must be >= 0, got " +
                std::to_string(options.efficiency_threads));
  }
  if (options.efficiency_threads > std::numeric_limits<int>::max() - options.threads) {
    throw Error("ThreadPool: too many threads");
  }
  return options;
}

int TotalThreads(const ThreadPoolOptions& options) {
  return options.threads + options.efficiency_threads;
}

// How many chunks one parallel_for may be split into.
int64_t MaxChunks(const ThreadPoolOptions& options) {
  const int64_t threads = TotalThreads(options);
  if (options.schedule == Schedule::Static) {
    return threads;
  }
  return std::min(threads * ThreadPool::kDynamicChunksPerThread, ChunkQueue::kMaxChunks);
}

#if !defined(UINFER_HAVE_OPENMP)
// Asks the system to treat the calling thread as background-like work. macOS
// offers no way to pin a thread to a core; at this class it prefers efficiency
// cores, without the clock limit of QOS_CLASS_BACKGROUND. Elsewhere the thread
// stays an ordinary one. A refusal only affects speed, so it is ignored.
void PreferEfficiencyCores() {
#if defined(__APPLE__)
  (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
}
#endif

#if !defined(UINFER_HAVE_OPENMP)
// Bounded spin hint used by the std::thread workers before they park.
void CpuPause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}
#endif

// Set while a thread executes a chunk, so nested parallel_for calls run
// serially on that thread.
thread_local bool t_inside_pool = false;

class InsidePoolGuard {
 public:
  InsidePoolGuard() : previous_(t_inside_pool) { t_inside_pool = true; }
  ~InsidePoolGuard() { t_inside_pool = previous_; }

  InsidePoolGuard(const InsidePoolGuard&) = delete;
  InsidePoolGuard& operator=(const InsidePoolGuard&) = delete;

 private:
  bool previous_;
};

// Runs every chunk on the calling thread; the first exception is rethrown
// after all chunks have run.
void RunSerially(const Partition& partition, FunctionRef<void(int64_t, int64_t)> fn) {
  InsidePoolGuard guard;
  std::exception_ptr exception;
  for (int64_t index = 0; index < partition.count(); ++index) {
    const Chunk chunk = partition.chunk(index);
    try {
      fn(chunk.begin, chunk.end);
    } catch (...) {
      if (!exception) {
        exception = std::current_exception();
      }
    }
  }
  if (exception) {
    std::rethrow_exception(exception);
  }
}

}  // namespace

#if defined(UINFER_HAVE_OPENMP)

struct ThreadPool::Impl {
  explicit Impl(const ThreadPoolOptions& pool_options)
      : options(pool_options), n_threads(TotalThreads(pool_options)) {}

  // OpenMP owns the threads, and shares them between pools, so the scheduling
  // class of the efficiency threads is left alone here.
  void ParallelFor(const Partition& partition, FunctionRef<void(int64_t, int64_t)> fn) {
    std::exception_ptr exception;
    std::mutex exception_mutex;
    const auto run = [&](int64_t index) {
      const Chunk chunk = partition.chunk(index);
      try {
        fn(chunk.begin, chunk.end);
      } catch (...) {
        std::lock_guard<std::mutex> lock(exception_mutex);
        if (!exception) {
          exception = std::current_exception();
        }
      }
    };
    if (options.schedule == Schedule::Static) {
#pragma omp parallel for schedule(static, 1) num_threads(n_threads)
      for (int64_t index = 0; index < partition.count(); ++index) {
        InsidePoolGuard guard;
        run(index);
      }
    } else {
      std::atomic<int64_t> next{1};
#pragma omp parallel num_threads(n_threads)
      {
        InsidePoolGuard guard;
        if (omp_get_thread_num() == 0) {
          run(0);
        }
        for (int64_t index = next.fetch_add(1); index < partition.count();
             index = next.fetch_add(1)) {
          run(index);
        }
      }
    }
    if (exception) {
      std::rethrow_exception(exception);
    }
  }

  ThreadPoolOptions options;
  int n_threads;
};

#else

// Spin briefly before parking: work often arrives soon after the previous call.
constexpr int kSpinIterations = 1024;

struct ThreadPool::Impl {
  explicit Impl(const ThreadPoolOptions& pool_options)
      : options(pool_options), n_threads(TotalThreads(pool_options)) {
    workers_.reserve(static_cast<size_t>(n_threads - 1));
    try {
      for (int i = 1; i < n_threads; ++i) {
        workers_.emplace_back([this, i] {
          if (i >= options.threads) {
            PreferEfficiencyCores();
          }
          WorkerLoop(i);
        });
      }
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      cv_work_.notify_all();
      for (std::thread& worker : workers_) {
        worker.join();
      }
      throw;
    }
  }

  ~Impl() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      cv_work_.notify_all();
    }
    for (std::thread& worker : workers_) {
      worker.join();
    }
  }

  void ParallelFor(const Partition& partition, FunctionRef<void(int64_t, int64_t)> fn) {
    uint64_t generation = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      partition_ = partition;
      fn_.emplace(fn);
      completed_ = 0;
      exception_ = nullptr;
      generation = generation_.load(std::memory_order_relaxed) + 1;
      if (options.schedule == Schedule::Dynamic) {
        queue_.Open(static_cast<uint32_t>(generation), 1, static_cast<uint32_t>(partition.count()));
      }
      generation_.store(generation, std::memory_order_release);
    }
    cv_work_.notify_all();

    InsidePoolGuard guard;
    const int64_t done = RunChunks(partition, fn, generation, 0);

    std::unique_lock<std::mutex> lock(mutex_);
    completed_ += done;
    cv_done_.wait(lock, [&] { return completed_ == partition.count(); });
    if (exception_) {
      std::rethrow_exception(exception_);
    }
  }

  void WorkerLoop(int64_t index) {
    uint64_t last_generation = 0;
    for (;;) {
      uint64_t generation = generation_.load(std::memory_order_acquire);
      for (int spin = 0; spin < kSpinIterations && generation == last_generation; ++spin) {
        CpuPause();
        generation = generation_.load(std::memory_order_acquire);
      }

      // Copy this generation's job while holding the mutex, so a late worker
      // can never read a partition or callback that a newer call has already
      // replaced.
      Partition partition;
      std::optional<FunctionRef<void(int64_t, int64_t)> > fn;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        if (generation_.load(std::memory_order_acquire) == last_generation) {
          cv_work_.wait(lock, [&] {
            return stop_ || generation_.load(std::memory_order_acquire) != last_generation;
          });
          if (stop_) {
            return;
          }
        }
        last_generation = generation_.load(std::memory_order_acquire);
        partition = partition_;
        fn = fn_;
      }

      InsidePoolGuard guard;
      const int64_t done = RunChunks(partition, *fn, last_generation, index);
      if (done > 0) {
        bool finished = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          completed_ += done;
          finished = completed_ == partition_.count();
        }
        if (finished) {
          cv_done_.notify_all();
        }
      }
    }
  }

  // Runs this thread's share of one job and returns the number of chunks run.
  // Until that number is added to completed_, the job's parallel_for cannot
  // return, so `fn` stays valid for every chunk taken here. A worker that is
  // too late to take one never calls `fn`.
  int64_t RunChunks(const Partition& partition, FunctionRef<void(int64_t, int64_t)> fn,
                    uint64_t generation, int64_t thread_index) {
    if (options.schedule == Schedule::Static) {
      if (thread_index >= partition.count()) {
        return 0;
      }
      RunChunk(partition.chunk(thread_index), fn);
      return 1;
    }
    int64_t done = 0;
    if (thread_index == 0) {
      RunChunk(partition.chunk(0), fn);
      ++done;
    }
    while (const std::optional<uint32_t> index = queue_.Take(static_cast<uint32_t>(generation))) {
      RunChunk(partition.chunk(*index), fn);
      ++done;
    }
    return done;
  }

  void RunChunk(const Chunk& chunk, FunctionRef<void(int64_t, int64_t)> fn) {
    try {
      fn(chunk.begin, chunk.end);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!exception_) {
        exception_ = std::current_exception();
      }
    }
  }

  ThreadPoolOptions options;
  int n_threads;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::atomic<uint64_t> generation_{0};
  ChunkQueue queue_;
  Partition partition_;
  std::optional<FunctionRef<void(int64_t, int64_t)> > fn_;
  int64_t completed_ = 0;
  std::exception_ptr exception_;
  bool stop_ = false;
};

#endif  // UINFER_HAVE_OPENMP

ThreadPool::ThreadPool(int n_threads) : ThreadPool(ThreadPoolOptions{.threads = n_threads}) {}

ThreadPool::ThreadPool(const ThreadPoolOptions& options)
    : impl_(std::make_unique<Impl>(Validate(options))) {}

ThreadPool::~ThreadPool() = default;

int ThreadPool::size() const { return impl_->n_threads; }

int ThreadPool::efficiency_threads() const { return impl_->options.efficiency_threads; }

Schedule ThreadPool::schedule() const { return impl_->options.schedule; }

void ThreadPool::parallel_for(int64_t begin, int64_t end, int64_t grain,
                              FunctionRef<void(int64_t, int64_t)> fn) {
  if (end < begin) {
    throw Error("ThreadPool::parallel_for: invalid range [" + std::to_string(begin) + ", " +
                std::to_string(end) + ")");
  }
  if (grain < 1) {
    throw Error("ThreadPool::parallel_for: grain must be >= 1, got " + std::to_string(grain));
  }
  if (begin == end) {
    return;
  }
  const Partition partition(begin, end, grain, MaxChunks(impl_->options));
  if (t_inside_pool || impl_->n_threads == 1 || partition.count() == 1) {
    RunSerially(partition, fn);
    return;
  }
  impl_->ParallelFor(partition, fn);
}

int ThreadPool::default_threads() {
#if defined(__APPLE__)
  int perf_cores = 0;
  size_t size = sizeof(perf_cores);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &perf_cores, &size, nullptr, 0) == 0 &&
      perf_cores > 0) {
    return perf_cores;
  }
#endif
  const unsigned int concurrency = std::thread::hardware_concurrency();
  return concurrency > 0 ? static_cast<int>(concurrency) : 1;
}

}  // namespace uinfer
