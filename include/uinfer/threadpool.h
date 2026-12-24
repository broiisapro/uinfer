#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace uinfer {

/// A non-owning reference to a callable, in the spirit of llvm::function_ref.
///
/// It stores a pointer to the callable (no allocation, no copy of the callable)
/// plus a type-erased invoker. The referenced callable must stay alive for as
/// long as the FunctionRef is used; constructing one from a temporary lambda
/// passed directly as a function argument is safe because the temporary lives
/// until the end of the full expression, and uinfer functions that take a
/// FunctionRef never retain it past their return.
template <class Signature>
class FunctionRef;

template <class R, class... A>
class FunctionRef<R(A...)> {
 public:
  /// Binds any callable invocable as `R(A...)` with `R` convertible from its
  /// result. The callable is borrowed, never copied or owned.
  template <class F, class = std::enable_if_t<std::is_invocable_r_v<R, F&, A...>>>
  // NOLINTNEXTLINE(google-explicit-constructor)
  FunctionRef(F&& callable) noexcept
      : object_(const_cast<void*>(static_cast<const void*>(std::addressof(callable)))),
        invoke_([](void* object, A... args) -> R {
          return (*static_cast<std::remove_reference_t<F>*>(object))(static_cast<A>(args)...);
        }) {}

  /// Invokes the referenced callable. Not callable after the referenced
  /// callable's lifetime has ended.
  R operator()(A... args) const { return invoke_(object_, static_cast<A>(args)...); }

 private:
  void* object_ = nullptr;
  R (*invoke_)(void*, A...) = nullptr;
};

/// How ThreadPool::parallel_for hands chunks to threads. It never changes what
/// is computed: every element of the range is covered exactly once either way.
enum class Schedule {
  /// At most one chunk per thread, assigned in advance (the default).
  Static,
  /// Up to ThreadPool::kDynamicChunksPerThread chunks per thread in a shared
  /// queue; a thread that finishes early takes the next one.
  Dynamic,
};

/// Everything a ThreadPool can be configured with.
struct ThreadPoolOptions {
  /// Ordinary workers, including the calling thread (>= 1).
  int threads = 1;
  /// Extra workers started at a lower scheduling class, which macOS places
  /// mainly on efficiency cores (>= 0; ordinary threads elsewhere).
  int efficiency_threads = 0;
  Schedule schedule = Schedule::Static;
};

/// Persistent worker pool with deterministic work partitioning.
///
/// The default build starts `n_threads - 1` worker threads and runs the first
/// chunk of each parallel_for on the calling thread; workers park between
/// calls and are joined on destruction. With OpenMP enabled, parallel_for
/// uses an OpenMP team of the same size instead. A pool of one runs every
/// chunk on the caller, and nested parallel_for calls run serially on the
/// calling thread. The partitioning contract below holds regardless of timing.
class ThreadPool {
 public:
  /// Creates a pool of `n_threads` logical workers, including the calling
  /// thread (n_threads >= 1, matching std::thread::hardware_concurrency()
  /// semantics). Throws Error if n_threads < 1.
  explicit ThreadPool(int n_threads);

  /// Chunks per thread that Schedule::Dynamic aims for.
  static constexpr int kDynamicChunksPerThread = 4;

  /// Creates a pool of `options.threads + options.efficiency_threads` workers.
  /// `ThreadPool(n)` is the same as `threads = n` with the other defaults.
  /// Throws Error when a count is out of range.
  explicit ThreadPool(const ThreadPoolOptions& options);

  /// Destroys the pool, waiting for any outstanding work.
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  /// The total worker count: threads + efficiency_threads.
  int size() const;

  /// Workers of the lower scheduling class; included in size().
  int efficiency_threads() const;

  /// How chunks are handed out.
  Schedule schedule() const;

  /// Runs `fn(begin_i, end_i)` over contiguous chunks of [begin, end).
  ///
  /// Contract: `begin <= end` and `grain >= 1` (Error otherwise). The range is
  /// split into at most size() chunks (Schedule::Static) or at most
  /// size() * kDynamicChunksPerThread chunks (Schedule::Dynamic); every chunk
  /// except a possible last one has a size that is a multiple of `grain` (so
  /// 16-row chunks never write a shared 64-byte cache line of an output); the
  /// partition depends only on (begin, end, grain, size(), schedule()), never
  /// on timing; the calling thread runs chunk 0, and under Schedule::Dynamic
  /// which thread runs any other chunk may vary; parallel_for returns only
  /// after every chunk has finished, so the referenced callback outlives the
  /// call; nested parallel_for calls run serially on the caller. An empty range
  /// calls nothing.
  void parallel_for(int64_t begin, int64_t end, int64_t grain,
                    FunctionRef<void(int64_t, int64_t)> fn);

  /// Default worker count: the number of performance cores on Apple silicon
  /// (`hw.perflevel0.physicalcpu`), else std::thread::hardware_concurrency(),
  /// and at least 1.
  static int default_threads();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace uinfer
