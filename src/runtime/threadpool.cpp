#include <uinfer/threadpool.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <uinfer/error.h>

namespace uinfer {
namespace {

int ValidateThreadCount(int n_threads) {
  if (n_threads < 1) {
    throw Error("ThreadPool: n_threads must be >= 1, got " + std::to_string(n_threads));
  }
  return n_threads;
}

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

struct Chunk {
  int64_t begin = 0;
  int64_t end = 0;
};

// Deterministic static partition of [begin, end) into at most n_threads
// contiguous chunks. Every chunk starts at begin + k*grain; only the last
// chunk may end off a grain boundary. The partition depends only on
// (begin, end, grain, n_threads), never on timing.
class Partition {
 public:
  Partition() = default;

  Partition(int64_t begin, int64_t end, int64_t grain, int n_threads) {
    const int64_t total = end - begin;
    if (total <= 0) {
      return;
    }
    const int64_t full_units = total / grain;
    const int64_t remainder = total % grain;
    const int64_t units = full_units + (remainder > 0 ? 1 : 0);
    count_ = std::min<int64_t>(static_cast<int64_t>(n_threads), units);
    base_ = full_units / count_;
    extra_ = full_units % count_;
    begin_ = begin;
    end_ = end;
    grain_ = grain;
  }

  int64_t count() const { return count_; }

  Chunk chunk(int64_t index) const {
    const int64_t first_unit = index * base_ + std::min(index, extra_);
    const int64_t units = base_ + (index < extra_ ? 1 : 0);
    Chunk result;
    result.begin = begin_ + first_unit * grain_;
    result.end = (index + 1 == count_) ? end_ : result.begin + units * grain_;
    return result;
  }

 private:
  int64_t count_ = 0;
  int64_t base_ = 0;
  int64_t extra_ = 0;
  int64_t begin_ = 0;
  int64_t end_ = 0;
  int64_t grain_ = 0;
};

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
  explicit Impl(int workers) : n_threads(workers) {}
  int n_threads;
};

#else

// Spin briefly before parking: work often arrives soon after the previous call.
constexpr int kSpinIterations = 1024;

struct ThreadPool::Impl {
  explicit Impl(int workers) : n_threads(workers) {
    workers_.reserve(static_cast<size_t>(n_threads - 1));
    try {
      for (int i = 1; i < n_threads; ++i) {
        workers_.emplace_back([this, i] { WorkerLoop(i); });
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

  void ParallelFor(int64_t begin, int64_t end, int64_t grain,
                   FunctionRef<void(int64_t, int64_t)> fn) {
    if (t_inside_pool || n_threads == 1) {
      RunSerially(Partition(begin, end, grain, n_threads), fn);
      return;
    }
    const Partition partition(begin, end, grain, n_threads);
    if (partition.count() == 1) {
      RunSerially(partition, fn);
      return;
    }
    const int64_t workers_needed = partition.count() - 1;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      partition_ = partition;
      fn_.emplace(fn);
      completed_ = 0;
      exception_ = nullptr;
      generation_.fetch_add(1, std::memory_order_release);
    }
    cv_work_.notify_all();

    InsidePoolGuard guard;
    const Chunk chunk = partition.chunk(0);
    try {
      fn(chunk.begin, chunk.end);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!exception_) {
        exception_ = std::current_exception();
      }
    }

    std::unique_lock<std::mutex> lock(mutex_);
    cv_done_.wait(lock, [&] { return completed_ >= workers_needed; });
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

      // Take this generation's chunk (or the decision to skip it) while
      // holding the mutex, so a late worker can never read a partition or
      // callback that a newer call has already replaced.
      Chunk chunk;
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
        if (index < partition_.count()) {
          chunk = partition_.chunk(index);
          fn = fn_;
        }
      }

      if (fn) {
        InsidePoolGuard guard;
        try {
          (*fn)(chunk.begin, chunk.end);
        } catch (...) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!exception_) {
            exception_ = std::current_exception();
          }
        }
        {
          std::lock_guard<std::mutex> lock(mutex_);
          ++completed_;
        }
        cv_done_.notify_all();
      }
    }
  }

  int n_threads;
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::atomic<uint64_t> generation_{0};
  Partition partition_;
  std::optional<FunctionRef<void(int64_t, int64_t)> > fn_;
  int64_t completed_ = 0;
  std::exception_ptr exception_;
  bool stop_ = false;
};

#endif  // UINFER_HAVE_OPENMP

ThreadPool::ThreadPool(int n_threads)
    : impl_(std::make_unique<Impl>(ValidateThreadCount(n_threads))) {}

ThreadPool::~ThreadPool() = default;

int ThreadPool::size() const { return impl_->n_threads; }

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
#if defined(UINFER_HAVE_OPENMP)
  const Partition partition(begin, end, grain, impl_->n_threads);
  if (t_inside_pool || partition.count() == 1) {
    RunSerially(partition, fn);
    return;
  }
  std::exception_ptr exception;
  std::mutex exception_mutex;
#pragma omp parallel for schedule(static, 1) num_threads(impl_->n_threads)
  for (int64_t index = 0; index < partition.count(); ++index) {
    InsidePoolGuard guard;
    const Chunk chunk = partition.chunk(index);
    try {
      fn(chunk.begin, chunk.end);
    } catch (...) {
      std::lock_guard<std::mutex> lock(exception_mutex);
      if (!exception) {
        exception = std::current_exception();
      }
    }
  }
  if (exception) {
    std::rethrow_exception(exception);
  }
#else
  impl_->ParallelFor(begin, end, grain, fn);
#endif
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
