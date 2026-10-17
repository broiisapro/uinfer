#include <uinfer/threadpool.h>

#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <uinfer/error.h>

namespace uinfer {

struct ThreadPool::Impl {
  explicit Impl(int workers) : n_threads(workers) {}
  int n_threads;
};

ThreadPool::ThreadPool(int n_threads) : impl_(std::make_unique<Impl>(n_threads)) {
  if (n_threads < 1) {
    throw Error("ThreadPool: n_threads must be >= 1, got " + std::to_string(n_threads));
  }
}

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
  fn(begin, end);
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
