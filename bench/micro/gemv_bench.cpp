#include <benchmark/benchmark.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <uinfer/kernels.h>
#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

#include "bench_backends.h"
#include "bench_register.h"

namespace uinfer::bench {
namespace {

// Qwen2.5-0.5B shapes: attention projections 896x896, one KV projection
// 128x896, MLP gate/up 4864x896, MLP down 896x4864, and the tied LM head /
// embedding 151936x896.
struct GemvShape {
  int m;
  int k;
};

constexpr GemvShape kGemvShapes[] = {
    {896, 896}, {128, 896}, {4864, 896}, {896, 4864}, {151936, 896},
};

// Deterministic filler; the values only need to be non-degenerate.
float PseudoRandom(uint64_t index) {
  uint64_t value = index * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  value ^= value >> 33;
  value *= 0xFF51AFD7ED558CCDull;
  value ^= value >> 33;
  return static_cast<float>(static_cast<double>(value >> 40) / 8388608.0 - 1.0);
}

struct GemvData {
  GemvData(int m, int k, bool quantized)
      : m_(m),
        k_(k),
        w_(quantized ? 0 : static_cast<size_t>(m) * static_cast<size_t>(k)),
        x_(static_cast<size_t>(k)),
        y_(static_cast<size_t>(m)),
        q_(quantized ? static_cast<size_t>(m) * static_cast<size_t>(k) : 0),
        scale_(quantized ? static_cast<size_t>(m) : 0) {
    for (size_t i = 0; i < x_.size(); ++i) {
      x_[i] = PseudoRandom(i + 1);
    }
    for (size_t i = 0; i < w_.size(); ++i) {
      w_[i] = PseudoRandom(i + 2);
    }
    for (size_t i = 0; i < q_.size(); ++i) {
      q_[i] = static_cast<int8_t>(PseudoRandom(i + 3) * 127.0f);
    }
    for (float& scale : scale_) {
      scale = 0.01f;
    }
  }

  QMatrix8 matrix() const {
    QMatrix8 result;
    result.q = q_.data();
    result.scale = scale_.data();
    result.rows = m_;
    result.cols = k_;
    result.group = 0;
    return result;
  }

  double weight_bytes() const {
    return q_.empty() ? static_cast<double>(m_) * k_ * sizeof(float)
                      : static_cast<double>(q_.size()) +
                            static_cast<double>(scale_.size()) * sizeof(float);
  }

  int m_;
  int k_;
  std::vector<float> w_;
  std::vector<float> x_;
  std::vector<float> y_;
  std::vector<int8_t> q_;
  std::vector<float> scale_;
};

std::string GemvName(const char* precision, const BenchBackend& backend, const GemvShape& shape,
                     int threads) {
  return std::string("gemv_") + precision + "/" + backend.name + "/" + std::to_string(shape.m) +
         "x" + std::to_string(shape.k) + "/t" + std::to_string(threads);
}

// Reports bytes_per_second = weight bytes / wall-clock call time. The rate is
// measured directly instead of through Counter::kIsRate because that flag
// divides by the benchmark thread's CPU time, which excludes this pool's
// worker threads when threads > 1; UseRealTime() would put a "/real_time"
// suffix on every benchmark name.
void ReportBandwidth(benchmark::State& state, double weight_bytes, double seconds) {
  const double per_call_seconds = seconds / static_cast<double>(state.iterations());
  state.counters["bytes_per_second"] = benchmark::Counter(weight_bytes / per_call_seconds);
}

void RunGemvF32(benchmark::State& state, const KernelTable* table, int m, int k, int threads) {
  GemvData data(m, k, false);
  ThreadPool pool(threads);
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    table->gemv_f32(data.w_.data(), data.x_.data(), nullptr, data.y_.data(), m, k, pool);
    const auto stop = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(stop - start).count();
    benchmark::DoNotOptimize(data.y_.data());
  }
  ReportBandwidth(state, data.weight_bytes(), seconds);
}

void RunGemvQ8(benchmark::State& state, const KernelTable* table, int m, int k, int threads) {
  GemvData data(m, k, true);
  ThreadPool pool(threads);
  const QMatrix8 matrix = data.matrix();
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    table->gemv_q8(matrix, data.x_.data(), nullptr, data.y_.data(), pool);
    const auto stop = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(stop - start).count();
    benchmark::DoNotOptimize(data.y_.data());
  }
  ReportBandwidth(state, data.weight_bytes(), seconds);
}

}  // namespace

void RegisterGemvBenchmarks() {
  for (const BenchBackend& backend : CompiledBackends()) {
    for (const GemvShape& shape : kGemvShapes) {
      for (int threads : {1, 4}) {
        if (backend.table->gemv_f32 != nullptr) {
          benchmark::RegisterBenchmark(
              GemvName("f32", backend, shape, threads),
              [table = backend.table, shape, threads](benchmark::State& state) {
                RunGemvF32(state, table, shape.m, shape.k, threads);
              });
        }
        if (backend.table->gemv_q8 != nullptr) {
          benchmark::RegisterBenchmark(
              GemvName("int8", backend, shape, threads),
              [table = backend.table, shape, threads](benchmark::State& state) {
                RunGemvQ8(state, table, shape.m, shape.k, threads);
              });
        }
      }
    }
  }
}

}  // namespace uinfer::bench
