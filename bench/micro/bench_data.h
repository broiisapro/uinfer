#pragma once

// Shapes, filler data and counters shared by the kernel microbenchmarks.

#include <cstdint>

#include <benchmark/benchmark.h>

namespace uinfer::bench {

/// A weight matrix shape, [out, in].
struct MatrixShape {
  int m;
  int k;
};

/// Qwen2.5-0.5B: attention projections 896x896, one KV projection 128x896, MLP
/// gate/up 4864x896, MLP down 896x4864, and the tied LM head / embedding
/// 151936x896.
inline constexpr MatrixShape kModelShapes[] = {
    {896, 896}, {128, 896}, {4864, 896}, {896, 4864}, {151936, 896},
};

/// Deterministic filler in [-1, 1); the values only need to be non-degenerate.
inline float PseudoRandom(uint64_t index) {
  uint64_t value = index * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  value ^= value >> 33;
  value *= 0xFF51AFD7ED558CCDull;
  value ^= value >> 33;
  return static_cast<float>(static_cast<double>(value >> 40) / 8388608.0 - 1.0);
}

/// Reports bytes_per_second = bytes per call / wall-clock call time. The rate is
/// measured directly instead of through Counter::kIsRate because that flag
/// divides by the benchmark thread's CPU time, which excludes the pool's
/// worker threads when threads > 1; UseRealTime() would put a "/real_time"
/// suffix on every benchmark name.
inline void ReportBandwidth(benchmark::State& state, double bytes, double seconds) {
  const double per_call_seconds = seconds / static_cast<double>(state.iterations());
  state.counters["bytes_per_second"] = benchmark::Counter(bytes / per_call_seconds);
}

}  // namespace uinfer::bench
