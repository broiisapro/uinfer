// The KernelTable entries for quantized activations and for the int8-dot,
// grouped int8, bf16 and int4 weight formats. Backends fill them in one by one,
// so only the entries a backend has get rows; the ones that no backend has are
// listed on stderr, which leaves --benchmark_format=json output intact.

#include <benchmark/benchmark.h>

#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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

constexpr int kTokens = 128;
constexpr float kXScale = 0.01f;

// The matrices a prompt goes through. The output layer is left out: generation
// needs it for the last token only, which is the GEMV row.
constexpr MatrixShape kPromptShapes[] = {{896, 896}, {128, 896}, {4864, 896}, {896, 4864}};

// The smallest and the largest group: the most and the least work per weight.
constexpr int kGroups[] = {32, 128};

// Activation vectors that get quantized: the input of the attention and MLP
// gate/up projections (also the size of every RMSNorm), and of MLP down.
constexpr int kHidden = 896;
constexpr int kActivationSizes[] = {kHidden, 4864};

size_t Count(int a, int b) { return static_cast<size_t>(a) * static_cast<size_t>(b); }

std::vector<float> RandomFloats(size_t count, uint64_t seed) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = PseudoRandom(i + seed);
  }
  return values;
}

std::vector<int8_t> RandomCodes(size_t count, uint64_t seed) {
  std::vector<int8_t> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = static_cast<int8_t>(PseudoRandom(i + seed) * 127.0f);
  }
  return values;
}

// Weight matrices in each storage format. bytes() is what one pass over the
// matrix reads: codes plus scales.
struct Int8Weights {
  Int8Weights(const MatrixShape& shape, int group_size)
      : rows(shape.m),
        cols(shape.k),
        group(group_size),
        q(RandomCodes(Count(rows, cols), 3)),
        scale(Count(rows, group == 0 ? 1 : cols / group), 0.01f) {}
  QMatrix8 view() const {
    QMatrix8 result;
    result.q = q.data();
    result.scale = scale.data();
    result.rows = rows;
    result.cols = cols;
    result.group = group;
    return result;
  }
  double bytes() const { return static_cast<double>(q.size() + scale.size() * sizeof(float)); }

  int rows;
  int cols;
  int group;
  std::vector<int8_t> q;
  std::vector<float> scale;
};

struct Int4Weights {
  Int4Weights(const MatrixShape& shape, int group_size)
      : rows(shape.m),
        cols(shape.k),
        group(group_size),
        q(Count(rows, cols / 2)),
        scale(Count(rows, cols / group), f32_to_f16(0.01f)) {
    for (size_t i = 0; i < q.size(); ++i) {
      // Every bit pattern is a valid pair of codes.
      q[i] = static_cast<uint8_t>((PseudoRandom(i + 3) + 1.0f) * 128.0f);
    }
  }
  QMatrix4 view() const {
    QMatrix4 result;
    result.q = q.data();
    result.scale_f16 = scale.data();
    result.rows = rows;
    result.cols = cols;
    result.group = group;
    return result;
  }
  double bytes() const { return static_cast<double>(q.size() + scale.size() * sizeof(uint16_t)); }

  int rows;
  int cols;
  int group;
  std::vector<uint8_t> q;
  std::vector<uint16_t> scale;
};

struct Bf16Weights {
  explicit Bf16Weights(const MatrixShape& shape)
      : rows(shape.m), cols(shape.k), w(Count(rows, cols)) {
    for (size_t i = 0; i < w.size(); ++i) {
      w[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(PseudoRandom(i + 2)) >> 16);
    }
  }
  QMatrixBF16 view() const {
    QMatrixBF16 result;
    result.w = w.data();
    result.rows = rows;
    result.cols = cols;
    return result;
  }
  double bytes() const { return static_cast<double>(w.size() * sizeof(uint16_t)); }

  int rows;
  int cols;
  std::vector<uint16_t> w;
};

// Times `call` alone and reports `bytes` per call as bytes_per_second.
// `output` is the first element the call writes.
template <class T, class Call>
void Measure(benchmark::State& state, double bytes, T* output, const Call& call) {
  double seconds = 0.0;
  for (auto _ : state) {
    const auto start = std::chrono::steady_clock::now();
    call();
    const auto stop = std::chrono::steady_clock::now();
    seconds += std::chrono::duration<double>(stop - start).count();
    benchmark::DoNotOptimize(output);
    benchmark::ClobberMemory();
  }
  ReportBandwidth(state, bytes, seconds);
}

// Names one table entry and registers its rows as
// <entry>/<backend>/<shape>[/g<group>][/t<threads>].
class Entry {
 public:
  Entry(const char* entry, const BenchBackend& backend)
      : prefix_(std::string(entry) + "/" + backend.name + "/") {}

  template <class Run>
  void Add(const std::string& variant, const Run& run) const {
    benchmark::RegisterBenchmark(prefix_ + variant, run);
  }

 private:
  std::string prefix_;
};

std::string ShapeName(const MatrixShape& shape) {
  return std::to_string(shape.m) + "x" + std::to_string(shape.k);
}

std::string PromptName(const MatrixShape& shape) {
  return std::to_string(kTokens) + "x" + ShapeName(shape);
}

std::string GroupName(int group) { return "/g" + std::to_string(group); }

std::string ThreadsName(int threads) { return "/t" + std::to_string(threads); }

// One token through every matrix of the model. `make(shape)` builds the weights
// and `kernel(weights view, x, y, pool)` runs the entry.
template <class Make, class Kernel>
void AddGemv(const Entry& entry, const std::string& suffix, const Make& make,
             const Kernel& kernel) {
  for (const MatrixShape& shape : kModelShapes) {
    for (int threads : {1, 4}) {
      entry.Add(ShapeName(shape) + suffix + ThreadsName(threads), [=](benchmark::State& state) {
        const auto weights = make(shape);
        const std::vector<float> x = RandomFloats(Count(1, shape.k), 1);
        std::vector<float> y(Count(1, shape.m));
        ThreadPool pool(threads);
        Measure(state, weights.bytes(), y.data(),
                [&] { kernel(weights.view(), x.data(), y.data(), pool); });
      });
    }
  }
}

// kTokens tokens at once. `kernel(x, weights view, y, pool)` runs the entry.
template <class Make, class Kernel>
void AddGemm(const Entry& entry, const std::string& suffix, const Make& make,
             const Kernel& kernel) {
  for (const MatrixShape& shape : kPromptShapes) {
    for (int threads : {1, 4}) {
      entry.Add(PromptName(shape) + suffix + ThreadsName(threads), [=](benchmark::State& state) {
        const auto weights = make(shape);
        const std::vector<float> x = RandomFloats(Count(kTokens, shape.k), 1);
        std::vector<float> y(Count(kTokens, shape.m));
        ThreadPool pool(threads);
        Measure(state, weights.bytes(), y.data(),
                [&] { kernel(x.data(), weights.view(), y.data(), pool); });
      });
    }
  }
}

// Has no weights: the counter is the f32 input per second.
bool AddQuantizeAct(const BenchBackend& backend) {
  const auto kernel = backend.table->quantize_act_q8;
  if (kernel == nullptr) {
    return false;
  }
  for (const int n : kActivationSizes) {
    Entry("quantize_act_q8", backend).Add(std::to_string(n), [=](benchmark::State& state) {
      const std::vector<float> x = RandomFloats(Count(1, n), 1);
      std::vector<int8_t> q(x.size());
      float scale = 0.0f;
      Measure(state, static_cast<double>(x.size() * sizeof(float)), q.data(),
              [&] { kernel(x.data(), n, q.data(), &scale); });
      benchmark::DoNotOptimize(scale);
    });
  }
  return true;
}

// The counter is the f32 norm weights per second.
bool AddRmsNormQuant(const BenchBackend& backend) {
  const auto kernel = backend.table->rmsnorm_quant_q8;
  if (kernel == nullptr) {
    return false;
  }
  Entry("rmsnorm_quant_q8", backend).Add(std::to_string(kHidden), [=](benchmark::State& state) {
    const std::vector<float> x = RandomFloats(kHidden, 1);
    const std::vector<float> w = RandomFloats(kHidden, 2);
    std::vector<int8_t> q(kHidden);
    float scale = 0.0f;
    Measure(state, static_cast<double>(w.size() * sizeof(float)), q.data(),
            [&] { kernel(x.data(), w.data(), 1e-6f, kHidden, q.data(), &scale); });
    benchmark::DoNotOptimize(scale);
  });
  return true;
}

// The int8-dot entries take int8 activations, so they do not fit AddGemv and
// AddGemm. The activations are quantized beforehand and not timed.
bool AddGemvQ8Dot(const BenchBackend& backend) {
  const auto kernel = backend.table->gemv_q8_dot;
  if (kernel == nullptr) {
    return false;
  }
  for (const MatrixShape& shape : kModelShapes) {
    for (int threads : {1, 4}) {
      Entry("gemv_q8_dot", backend)
          .Add(ShapeName(shape) + ThreadsName(threads), [=](benchmark::State& state) {
            const Int8Weights weights(shape, 0);
            const std::vector<int8_t> xq = RandomCodes(Count(1, shape.k), 1);
            std::vector<float> y(Count(1, shape.m));
            ThreadPool pool(threads);
            Measure(state, weights.bytes(), y.data(),
                    [&] { kernel(weights.view(), xq.data(), kXScale, nullptr, y.data(), pool); });
          });
    }
  }
  return true;
}

bool AddGemmQ8Dot(const BenchBackend& backend) {
  const auto kernel = backend.table->gemm_q8_dot;
  if (kernel == nullptr) {
    return false;
  }
  for (const MatrixShape& shape : kPromptShapes) {
    for (int threads : {1, 4}) {
      Entry("gemm_q8_dot", backend)
          .Add(PromptName(shape) + ThreadsName(threads), [=](benchmark::State& state) {
            const Int8Weights weights(shape, 0);
            const std::vector<int8_t> xq = RandomCodes(Count(kTokens, shape.k), 1);
            const std::vector<float> x_scales(kTokens, kXScale);
            std::vector<float> y(Count(kTokens, shape.m));
            ThreadPool pool(threads);
            Measure(state, weights.bytes(), y.data(), [&] {
              kernel(xq.data(), x_scales.data(), weights.view(), nullptr, y.data(), kTokens, pool);
            });
          });
    }
  }
  return true;
}

bool AddGemvQ8Grouped(const BenchBackend& backend) {
  const auto kernel = backend.table->gemv_q8g;
  if (kernel == nullptr) {
    return false;
  }
  for (const int group : kGroups) {
    AddGemv(
        Entry("gemv_q8g", backend), GroupName(group),
        [group](const MatrixShape& shape) { return Int8Weights(shape, group); },
        [kernel](const QMatrix8& w, const float* x, float* y, ThreadPool& pool) {
          kernel(w, x, nullptr, y, pool);
        });
  }
  return true;
}

bool AddGemmQ8Grouped(const BenchBackend& backend) {
  const auto kernel = backend.table->gemm_q8g;
  if (kernel == nullptr) {
    return false;
  }
  for (const int group : kGroups) {
    AddGemm(
        Entry("gemm_q8g", backend), GroupName(group),
        [group](const MatrixShape& shape) { return Int8Weights(shape, group); },
        [kernel](const float* x, const QMatrix8& w, float* y, ThreadPool& pool) {
          kernel(x, w, nullptr, y, kTokens, pool);
        });
  }
  return true;
}

bool AddGemvBf16(const BenchBackend& backend) {
  const auto kernel = backend.table->gemv_bf16;
  if (kernel == nullptr) {
    return false;
  }
  AddGemv(
      Entry("gemv_bf16", backend), "", [](const MatrixShape& shape) { return Bf16Weights(shape); },
      [kernel](const QMatrixBF16& w, const float* x, float* y, ThreadPool& pool) {
        kernel(w, x, nullptr, y, pool);
      });
  return true;
}

bool AddGemmBf16(const BenchBackend& backend) {
  const auto kernel = backend.table->gemm_bf16;
  if (kernel == nullptr) {
    return false;
  }
  AddGemm(
      Entry("gemm_bf16", backend), "", [](const MatrixShape& shape) { return Bf16Weights(shape); },
      [kernel](const float* x, const QMatrixBF16& w, float* y, ThreadPool& pool) {
        kernel(x, w, nullptr, y, kTokens, pool);
      });
  return true;
}

bool AddGemvQ4(const BenchBackend& backend) {
  const auto kernel = backend.table->gemv_q4;
  if (kernel == nullptr) {
    return false;
  }
  for (const int group : kGroups) {
    AddGemv(
        Entry("gemv_q4", backend), GroupName(group),
        [group](const MatrixShape& shape) { return Int4Weights(shape, group); },
        [kernel](const QMatrix4& w, const float* x, float* y, ThreadPool& pool) {
          kernel(w, x, nullptr, y, pool);
        });
  }
  return true;
}

bool AddGemmQ4(const BenchBackend& backend) {
  const auto kernel = backend.table->gemm_q4;
  if (kernel == nullptr) {
    return false;
  }
  for (const int group : kGroups) {
    AddGemm(
        Entry("gemm_q4", backend), GroupName(group),
        [group](const MatrixShape& shape) { return Int4Weights(shape, group); },
        [kernel](const float* x, const QMatrix4& w, float* y, ThreadPool& pool) {
          kernel(x, w, nullptr, y, kTokens, pool);
        });
  }
  return true;
}

}  // namespace

void RegisterQuantBenchmarks() {
  struct Adder {
    const char* entry;
    bool (*add)(const BenchBackend&);
  };
  constexpr Adder kAdders[] = {
      {"quantize_act_q8", AddQuantizeAct},
      {"gemv_q8_dot", AddGemvQ8Dot},
      {"gemm_q8_dot", AddGemmQ8Dot},
      {"gemv_q8g", AddGemvQ8Grouped},
      {"gemm_q8g", AddGemmQ8Grouped},
      {"gemv_bf16", AddGemvBf16},
      {"gemm_bf16", AddGemmBf16},
      {"gemv_q4", AddGemvQ4},
      {"gemm_q4", AddGemmQ4},
      {"rmsnorm_quant_q8", AddRmsNormQuant},
  };
  const std::vector<BenchBackend> backends = CompiledBackends();
  std::string missing;
  for (const Adder& adder : kAdders) {
    bool added = false;
    for (const BenchBackend& backend : backends) {
      added = adder.add(backend) || added;
    }
    if (!added) {
      missing += missing.empty() ? "" : ", ";
      missing += adder.entry;
    }
  }
  if (!missing.empty()) {
    std::fprintf(stderr, "No benchmark rows, because no backend in this build has the entry: %s\n",
                 missing.c_str());
  }
}

}  // namespace uinfer::bench
