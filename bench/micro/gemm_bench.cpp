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
#include "bench_data.h"
#include "bench_register.h"

namespace uinfer::bench {
namespace {

using GemmF32Fn = decltype(KernelTable::gemm_f32);

struct GemmShape {
  int n;
  int m;
  int k;
};

// Prefill shape used by the parity harness: 128 prompt tokens through the
// 896x4864 MLP down projection (Y[128,896] = X[128,4864] * W[896,4864]^T).
constexpr GemmShape kPrefill{128, 896, 4864};

// f32 only, and not for ref: the other matrices of the model, prompts shorter
// than a tiled kernel is made for, and the output layer.
constexpr GemmShape kMoreF32Shapes[] = {
    {128, 896, 896}, {128, 128, 896}, {128, 4864, 896}, {2, 896, 896},
    {4, 896, 896},   {8, 896, 896},   {9, 896, 896},    {16, 896, 896},
    {17, 896, 896},  {24, 896, 896},  {32, 896, 896},   {48, 896, 896},
    {200, 896, 896}, {9, 128, 896},   {16, 128, 896},   {16, 151936, 896},
};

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

std::string GemmName(const char* precision, const std::string& implementation,
                     const GemmShape& shape, int threads) {
  return std::string("gemm_") + precision + "/" + implementation + "/" + std::to_string(shape.n) +
         "x" + std::to_string(shape.m) + "x" + std::to_string(shape.k) + "/t" +
         std::to_string(threads);
}

void RunGemmF32(benchmark::State& state, GemmF32Fn gemm, const GemmShape& shape, int threads) {
  GemmData data(shape.n, shape.m, shape.k, false);
  ThreadPool pool(threads);
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    gemm(data.x_.data(), data.w_.data(), nullptr, data.y_.data(), shape.n, shape.m, shape.k, pool);
    const auto stop = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(stop - start).count();
    benchmark::DoNotOptimize(data.y_.data());
  }
  ReportBandwidth(state, data.weight_bytes(), seconds);
}

// Registers a backend's gemm_f32 and, right after it, the plain loop it is
// compared with: gemm_f32/neon/... is the library, gemm_f32/neon_baseline/...
// the copy in gemm_baseline_neon.cpp.
void RegisterGemmF32(const BenchBackend& backend, const GemmShape& shape, int threads) {
  const auto add = [&](const std::string& implementation, GemmF32Fn gemm) {
    if (gemm != nullptr) {
      benchmark::RegisterBenchmark(GemmName("f32", implementation, shape, threads),
                                   [gemm, shape, threads](benchmark::State& state) {
                                     RunGemmF32(state, gemm, shape, threads);
                                   });
    }
  };
  add(backend.name, backend.table->gemm_f32);
  add(std::string(backend.name) + "_baseline", backend.gemm_f32_baseline);
}

void RunGemmQ8(benchmark::State& state, const KernelTable* table, int threads) {
  GemmData data(kPrefill.n, kPrefill.m, kPrefill.k, true);
  ThreadPool pool(threads);
  const QMatrix8 matrix = data.matrix();
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    table->gemm_q8(data.x_.data(), matrix, nullptr, data.y_.data(), kPrefill.n, pool);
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
      RegisterGemmF32(backend, kPrefill, threads);
      if (backend.table->gemm_q8 != nullptr) {
        benchmark::RegisterBenchmark(GemmName("int8", backend.name, kPrefill, threads),
                                     [table = backend.table, threads](benchmark::State& state) {
                                       RunGemmQ8(state, table, threads);
                                     });
      }
    }
    if (backend.table == &ref_kernels()) {
      continue;
    }
    for (const GemmShape& shape : kMoreF32Shapes) {
      for (int threads : {1, 4}) {
        RegisterGemmF32(backend, shape, threads);
      }
    }
  }
}

}  // namespace uinfer::bench
