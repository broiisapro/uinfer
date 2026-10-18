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

// Prefill shape used by the parity harness: 128 prompt tokens through the
// 896x4864 MLP down projection (Y[128,896] = X[128,4864] * W[896,4864]^T).
constexpr int kGemmN = 128;
constexpr int kGemmM = 896;
constexpr int kGemmK = 4864;

float PseudoRandom(uint64_t index) {
  uint64_t value = index * 0x9E3779B97F4A7C15ull + 0x7654321ull;
  value ^= value >> 33;
  value *= 0xFF51AFD7ED558CCDull;
  value ^= value >> 33;
  return static_cast<float>(static_cast<double>(value >> 40) / 8388608.0 - 1.0);
}

struct GemmData {
  GemmData(int n, int m, int k, bool quantized)
      : m_(m),
        k_(k),
        x_(static_cast<size_t>(n) * static_cast<size_t>(k)),
        w_(quantized ? 0 : static_cast<size_t>(m) * static_cast<size_t>(k)),
        y_(static_cast<size_t>(n) * static_cast<size_t>(m)),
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
  std::vector<float> x_;
  std::vector<float> w_;
  std::vector<float> y_;
  std::vector<int8_t> q_;
  std::vector<float> scale_;
};

std::string GemmName(const char* precision, const BenchBackend& backend, int threads) {
  return std::string("gemm_") + precision + "/" + backend.name + "/" + std::to_string(kGemmN) +
         "x" + std::to_string(kGemmM) + "x" + std::to_string(kGemmK) + "/t" +
         std::to_string(threads);
}

// See the equivalent helper in gemv_bench.cpp: wall-clock rate, because
// Counter::kIsRate would divide by the benchmark thread's CPU time only.
void ReportBandwidth(benchmark::State& state, double weight_bytes, double seconds) {
  const double per_call_seconds = seconds / static_cast<double>(state.iterations());
  state.counters["bytes_per_second"] = benchmark::Counter(weight_bytes / per_call_seconds);
}

void RunGemmF32(benchmark::State& state, const KernelTable* table, int threads) {
  GemmData data(kGemmN, kGemmM, kGemmK, false);
  ThreadPool pool(threads);
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    table->gemm_f32(data.x_.data(), data.w_.data(), nullptr, data.y_.data(), kGemmN, kGemmM, kGemmK,
                    pool);
    const auto stop = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(stop - start).count();
    benchmark::DoNotOptimize(data.y_.data());
  }
  ReportBandwidth(state, data.weight_bytes(), seconds);
}

void RunGemmQ8(benchmark::State& state, const KernelTable* table, int threads) {
  GemmData data(kGemmN, kGemmM, kGemmK, true);
  ThreadPool pool(threads);
  const QMatrix8 matrix = data.matrix();
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    table->gemm_q8(data.x_.data(), matrix, nullptr, data.y_.data(), kGemmN, pool);
    const auto stop = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(stop - start).count();
    benchmark::DoNotOptimize(data.y_.data());
  }
  ReportBandwidth(state, data.weight_bytes(), seconds);
}

}  // namespace

void RegisterGemmBenchmarks() {
  for (const BenchBackend& backend : CompiledBackends()) {
    for (int threads : {1, 4}) {
      if (backend.table->gemm_f32 != nullptr) {
        benchmark::RegisterBenchmark(GemmName("f32", backend, threads),
                                     [table = backend.table, threads](benchmark::State& state) {
                                       RunGemmF32(state, table, threads);
                                     });
      }
      if (backend.table->gemm_q8 != nullptr) {
        benchmark::RegisterBenchmark(GemmName("int8", backend, threads),
                                     [table = backend.table, threads](benchmark::State& state) {
                                       RunGemmQ8(state, table, threads);
                                     });
      }
    }
  }
}

}  // namespace uinfer::bench
