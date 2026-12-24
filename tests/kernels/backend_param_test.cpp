#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

#include "../../src/kernels/backends.h"
#include "../thresholds.h"

namespace {

struct BackendCase {
  const char* name;
  const uinfer::KernelTable& (*table)();
};

// Every backend compiled into this binary. Every f32 entry is required; the
// only permitted skips are the documented null q8 entries of accelerate.
std::vector<BackendCase> CompiledBackends() {
  std::vector<BackendCase> backends{{"ref", &uinfer::ref_kernels}};
#if UINFER_HAVE_NEON
  backends.push_back({"neon", &uinfer::neon_kernels});
#endif
#if UINFER_HAVE_ACCELERATE
  backends.push_back({"accelerate", &uinfer::accelerate_kernels});
#endif
#if UINFER_HAVE_AVX2
  backends.push_back({"avx2", &uinfer::avx2_kernels});
#endif
#if UINFER_HAVE_SME
  // Only where the CPU has SME; elsewhere its instructions are illegal.
  if (uinfer::kernels_for(uinfer::Backend::Sme) != nullptr) {
    backends.push_back({"sme", &uinfer::sme_kernels});
  }
#endif
  return backends;
}

class Kernels : public testing::TestWithParam<BackendCase> {
 protected:
  const uinfer::KernelTable& table() const { return GetParam().table(); }
};

std::vector<float> RandomVector(size_t n, uint32_t seed, float low = -1.0f, float high = 1.0f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(n);
  for (float& value : values) {
    value = dist(rng);
  }
  return values;
}

// Scale-aware relative tolerance: |a - b| <= tol * max(1, sum_k |w_k x_k|).
// A dot that is small only through cancellation is therefore tested against
// the magnitude of the terms, not against zero.
double Tolerance(double magnitude) {
  return uinfer::thresholds::KERNEL_REL_TOL * std::max(1.0, magnitude);
}

double Int8Tolerance(double magnitude) {
  return uinfer::thresholds::INT8_KERNEL_REL_TOL * std::max(1.0, magnitude);
}

const std::vector<std::pair<int, int>>& GemvShapes() {
  static const std::vector<std::pair<int, int>> shapes = {
      {1, 1},   {1, 15},  {3, 17},    {15, 3},     {16, 16},
      {17, 17}, {64, 64}, {896, 896}, {896, 4864}, {4864, 896},
  };
  return shapes;
}

const std::vector<std::pair<int, int>>& GemmShapes() {
  static const std::vector<std::pair<int, int>> shapes = {
      {1, 1}, {3, 15}, {17, 17}, {64, 64}, {896, 896}, {896, 4864}, {4864, 896},
  };
  return shapes;
}

void ExpectAllNear(const std::vector<float>& got, const std::vector<float>& want,
                   const std::vector<double>& magnitudes, bool int8 = false) {
  ASSERT_EQ(got.size(), want.size());
  ASSERT_EQ(got.size(), magnitudes.size());
  for (size_t i = 0; i < got.size(); ++i) {
    const double tolerance = int8 ? Int8Tolerance(magnitudes[i]) : Tolerance(magnitudes[i]);
    EXPECT_NEAR(got[i], want[i], tolerance) << "element " << i;
  }
}

TEST_P(Kernels, GemvF32) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.gemv_f32, nullptr) << "gemv_f32 is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  uinfer::ThreadPool pool_one(1);
  uinfer::ThreadPool pool_four(4);

  for (const auto& [m, k] : GemvShapes()) {
    SCOPED_TRACE("M=" + std::to_string(m) + " K=" + std::to_string(k));
    const size_t weight_count = static_cast<size_t>(m) * static_cast<size_t>(k);
    const std::vector<float> w = RandomVector(weight_count, 1000u + 131u * m + k);
    const std::vector<float> x = RandomVector(static_cast<size_t>(k), 2000u + 131u * m + k);
    const std::vector<float> bias = RandomVector(static_cast<size_t>(m), 3000u + m);

    std::vector<float> expected(static_cast<size_t>(m));
    std::vector<float> got_one(static_cast<size_t>(m));
    std::vector<float> got_four(static_cast<size_t>(m));
    ref.gemv_f32(w.data(), x.data(), bias.data(), expected.data(), m, k, pool_one);
    kernel.gemv_f32(w.data(), x.data(), bias.data(), got_one.data(), m, k, pool_one);
    kernel.gemv_f32(w.data(), x.data(), bias.data(), got_four.data(), m, k, pool_four);

    EXPECT_EQ(std::memcmp(got_one.data(), got_four.data(), got_one.size() * sizeof(float)), 0)
        << "result changed with the thread count";

    std::vector<double> magnitudes(static_cast<size_t>(m), 0.0);
    for (int r = 0; r < m; ++r) {
      for (int j = 0; j < k; ++j) {
        magnitudes[static_cast<size_t>(r)] +=
            std::abs(static_cast<double>(w[static_cast<size_t>(r) * k + j]) * x[j]);
      }
    }
    ExpectAllNear(got_one, expected, magnitudes);
  }

  // No bias.
  {
    SCOPED_TRACE("bias=nullptr");
    constexpr int m = 17;
    constexpr int k = 17;
    const std::vector<float> w = RandomVector(m * k, 4001u);
    const std::vector<float> x = RandomVector(k, 4002u);
    std::vector<float> expected(m);
    std::vector<float> got(m);
    ref.gemv_f32(w.data(), x.data(), nullptr, expected.data(), m, k, pool_one);
    kernel.gemv_f32(w.data(), x.data(), nullptr, got.data(), m, k, pool_one);
    std::vector<double> magnitudes(m, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int j = 0; j < k; ++j) {
        magnitudes[static_cast<size_t>(r)] +=
            std::abs(static_cast<double>(w[static_cast<size_t>(r) * k + j]) * x[j]);
      }
    }
    ExpectAllNear(got, expected, magnitudes);
  }
}

TEST_P(Kernels, GemmF32) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.gemm_f32, nullptr) << "gemm_f32 is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  uinfer::ThreadPool pool_one(1);
  uinfer::ThreadPool pool_four(4);

  // Every shape for the common token counts. Tiled kernels also have leftover
  // tokens, and a second block of them, which small shapes reach cheaply. The
  // last two have enough rows for a kernel that packs its input only when many
  // rows share it.
  const std::vector<std::pair<int, int>> small_shapes = {{1, 1},   {11, 5},    {17, 17},  {13, 513},
                                                         {64, 64}, {133, 300}, {150, 193}};
  for (const int n : {1, 3, 5, 7, 8, 9, 13, 15, 37, 130}) {
    for (const auto& [m, k] : n <= 8 ? GemmShapes() : small_shapes) {
      SCOPED_TRACE("N=" + std::to_string(n) + " M=" + std::to_string(m) +
                   " K=" + std::to_string(k));
      const size_t weight_count = static_cast<size_t>(m) * static_cast<size_t>(k);
      const size_t token_count = static_cast<size_t>(n) * static_cast<size_t>(k);
      const size_t output_count = static_cast<size_t>(n) * static_cast<size_t>(m);
      const std::vector<float> x = RandomVector(token_count, 5000u + 131u * m + k + n);
      const std::vector<float> w = RandomVector(weight_count, 6000u + 131u * m + k + n);
      const std::vector<float> bias = RandomVector(static_cast<size_t>(m), 7000u + m);

      std::vector<float> expected(output_count);
      std::vector<float> got_one(output_count);
      std::vector<float> got_four(output_count);
      // The largest token count runs without a bias.
      const float* b = n == 130 ? nullptr : bias.data();
      ref.gemm_f32(x.data(), w.data(), b, expected.data(), n, m, k, pool_one);
      kernel.gemm_f32(x.data(), w.data(), b, got_one.data(), n, m, k, pool_one);
      kernel.gemm_f32(x.data(), w.data(), b, got_four.data(), n, m, k, pool_four);

      EXPECT_EQ(std::memcmp(got_one.data(), got_four.data(), got_one.size() * sizeof(float)), 0)
          << "result changed with the thread count";

      std::vector<double> magnitudes(output_count, 0.0);
      for (int i = 0; i < n; ++i) {
        for (int r = 0; r < m; ++r) {
          double magnitude = 0.0;
          for (int j = 0; j < k; ++j) {
            magnitude += std::abs(static_cast<double>(x[static_cast<size_t>(i) * k + j]) *
                                  w[static_cast<size_t>(r) * k + j]);
          }
          magnitudes[static_cast<size_t>(i) * m + r] = magnitude;
        }
      }
      ExpectAllNear(got_one, expected, magnitudes);
    }
  }
}

TEST_P(Kernels, RmsNorm) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.rmsnorm, nullptr) << "rmsnorm is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  for (const int n : {1, 3, 15, 16, 17, 64, 896, 4864}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    constexpr float kEps = 1e-6f;
    const std::vector<float> x = RandomVector(static_cast<size_t>(n), 8000u + n, -2.0f, 2.0f);
    const std::vector<float> w = RandomVector(static_cast<size_t>(n), 8100u + n, -1.0f, 1.0f);
    std::vector<float> expected(static_cast<size_t>(n));
    std::vector<float> got(static_cast<size_t>(n));
    ref.rmsnorm(x.data(), w.data(), expected.data(), n, kEps);
    kernel.rmsnorm(x.data(), w.data(), got.data(), n, kEps);
    std::vector<double> magnitudes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      magnitudes[static_cast<size_t>(i)] = std::abs(static_cast<double>(x[i]) * w[i]);
    }
    ExpectAllNear(got, expected, magnitudes);

    // y may alias x.
    std::vector<float> aliased = x;
    kernel.rmsnorm(aliased.data(), w.data(), aliased.data(), n, kEps);
    ExpectAllNear(aliased, expected, magnitudes);
  }

  // All-zero input yields exactly zero output.
  {
    constexpr int n = 896;
    const std::vector<float> x(static_cast<size_t>(n), 0.0f);
    const std::vector<float> w = RandomVector(static_cast<size_t>(n), 8200u);
    std::vector<float> got(static_cast<size_t>(n), 1.0f);
    kernel.rmsnorm(x.data(), w.data(), got.data(), n, 1e-6f);
    for (const float value : got) {
      EXPECT_EQ(value, 0.0f);
    }
  }
}

TEST_P(Kernels, Rope) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.rope, nullptr) << "rope is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  for (const int n_heads : {1, 2, 14}) {
    for (const int head_dim : {2, 6, 64, 128}) {
      SCOPED_TRACE("heads=" + std::to_string(n_heads) + " head_dim=" + std::to_string(head_dim));
      const int half = head_dim / 2;
      const std::vector<float> cos = RandomVector(static_cast<size_t>(half), 9000u + head_dim);
      const std::vector<float> sin = RandomVector(static_cast<size_t>(half), 9100u + head_dim);
      const std::vector<float> v = RandomVector(
          static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim), 9200u + head_dim);

      std::vector<float> expected = v;
      std::vector<float> got = v;
      ref.rope(expected.data(), n_heads, head_dim, 7, cos.data(), sin.data());
      kernel.rope(got.data(), n_heads, head_dim, 7, cos.data(), sin.data());

      std::vector<double> magnitudes(got.size(), 0.0);
      for (int h = 0; h < n_heads; ++h) {
        const size_t base = static_cast<size_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
          const double v0 = v[base + i];
          const double v1 = v[base + i + half];
          magnitudes[base + i] = std::abs(v0 * cos[i]) + std::abs(v1 * sin[i]);
          magnitudes[base + i + half] = std::abs(v1 * cos[i]) + std::abs(v0 * sin[i]);
        }
      }
      ExpectAllNear(got, expected, magnitudes);
    }
  }
}

TEST_P(Kernels, Softmax) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.softmax, nullptr) << "softmax is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  for (const int n : {1, 3, 16, 17, 64, 896, 32768}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    for (const float offset : {0.0f, 1000.0f, -1000.0f}) {
      std::vector<float> x = RandomVector(static_cast<size_t>(n), 10000u + n, -8.0f, 8.0f);
      for (float& value : x) {
        value += offset;
      }
      std::vector<float> expected = x;
      std::vector<float> got = x;
      ref.softmax(expected.data(), n);
      kernel.softmax(got.data(), n);
      const std::vector<double> magnitudes(static_cast<size_t>(n), 1.0);
      ExpectAllNear(got, expected, magnitudes);
      double sum = 0.0;
      for (const float value : got) {
        sum += static_cast<double>(value);
      }
      EXPECT_NEAR(sum, 1.0, 1e-5) << "offset=" << offset;
    }
  }

  // All-equal inputs produce a uniform distribution.
  {
    constexpr int n = 17;
    std::vector<float> got(static_cast<size_t>(n), 3.5f);
    kernel.softmax(got.data(), n);
    for (const float value : got) {
      EXPECT_NEAR(value, 1.0f / n, 1e-6f);
    }
  }
}

TEST_P(Kernels, SiluMul) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.silu_mul, nullptr) << "silu_mul is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  for (const int n : {0, 1, 3, 15, 16, 17, 64, 896, 4864}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    const std::vector<float> gate = RandomVector(static_cast<size_t>(n), 11000u + n, -8.0f, 8.0f);
    const std::vector<float> up = RandomVector(static_cast<size_t>(n), 11100u + n, -2.0f, 2.0f);
    std::vector<float> expected(static_cast<size_t>(n));
    std::vector<float> got(static_cast<size_t>(n));
    ref.silu_mul(gate.data(), up.data(), expected.data(), n);
    kernel.silu_mul(gate.data(), up.data(), got.data(), n);
    std::vector<double> magnitudes(static_cast<size_t>(n));
    for (size_t i = 0; i < magnitudes.size(); ++i) {
      magnitudes[i] = std::abs(static_cast<double>(expected[i]));
    }
    ExpectAllNear(got, expected, magnitudes);

    // out may alias gate or up.
    std::vector<float> aliased_gate = gate;
    kernel.silu_mul(aliased_gate.data(), up.data(), aliased_gate.data(), n);
    ExpectAllNear(aliased_gate, expected, magnitudes);
    std::vector<float> aliased_up = up;
    kernel.silu_mul(gate.data(), aliased_up.data(), aliased_up.data(), n);
    ExpectAllNear(aliased_up, expected, magnitudes);
  }
}

TEST_P(Kernels, Dot) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.dot, nullptr) << "dot is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  for (const int n : {0, 1, 3, 15, 16, 17, 64, 896, 4864}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    const std::vector<float> a = RandomVector(static_cast<size_t>(n), 12000u + n);
    const std::vector<float> b = RandomVector(static_cast<size_t>(n), 12100u + n);
    double magnitude = 0.0;
    for (int i = 0; i < n; ++i) {
      magnitude += std::abs(static_cast<double>(a[i]) * b[i]);
    }
    const float expected = ref.dot(a.data(), b.data(), n);
    const float got = kernel.dot(a.data(), b.data(), n);
    EXPECT_NEAR(got, expected, Tolerance(magnitude));
  }
}

TEST_P(Kernels, Axpy) {
  const uinfer::KernelTable& kernel = table();
  ASSERT_NE(kernel.axpy, nullptr) << "axpy is null for compiled backend " << kernel.name;
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  for (const int n : {0, 1, 3, 15, 16, 17, 64, 896}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    const float alpha = 0.75f;
    const std::vector<float> x = RandomVector(static_cast<size_t>(n), 13000u + n);
    const std::vector<float> y = RandomVector(static_cast<size_t>(n), 13100u + n);
    std::vector<float> expected = y;
    std::vector<float> got = y;
    ref.axpy(alpha, x.data(), expected.data(), n);
    kernel.axpy(alpha, x.data(), got.data(), n);
    std::vector<double> magnitudes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      magnitudes[static_cast<size_t>(i)] =
          std::abs(static_cast<double>(y[i])) + std::abs(static_cast<double>(alpha) * x[i]);
    }
    ExpectAllNear(got, expected, magnitudes);

    // x and y may alias.
    std::vector<float> expected_alias = y;
    ref.axpy(alpha, expected_alias.data(), expected_alias.data(), n);
    std::vector<float> aliased = y;
    kernel.axpy(alpha, aliased.data(), aliased.data(), n);
    std::vector<double> alias_magnitudes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      alias_magnitudes[static_cast<size_t>(i)] =
          std::abs(static_cast<double>(y[i]) * (1.0 + alpha));
    }
    ExpectAllNear(aliased, expected_alias, alias_magnitudes);
  }
}

#if UINFER_HAVE_ACCELERATE
TEST(AccelerateBackend, CompleteF32TableAndNoQ8Entries) {
  const uinfer::KernelTable* accelerate = uinfer::kernels_for(uinfer::Backend::Accelerate);
  ASSERT_NE(accelerate, nullptr) << "macOS always compiles the Accelerate backend";
  EXPECT_STREQ(accelerate->name, "accelerate");
  // The kernel table is the gate for `--quant int8 --backend accelerate`: the
  // q8 entries are null, so int8 callers must reject the combination.
  EXPECT_EQ(accelerate->gemv_q8, nullptr);
  EXPECT_EQ(accelerate->gemm_q8, nullptr);
  EXPECT_NE(accelerate->gemv_f32, nullptr);
  EXPECT_NE(accelerate->gemm_f32, nullptr);
  EXPECT_NE(accelerate->rmsnorm, nullptr);
  EXPECT_NE(accelerate->rope, nullptr);
  EXPECT_NE(accelerate->softmax, nullptr);
  EXPECT_NE(accelerate->silu_mul, nullptr);
  EXPECT_NE(accelerate->dot, nullptr);
  EXPECT_NE(accelerate->axpy, nullptr);
}
#endif

TEST(BackendSelection, NeonIsCompleteAndAutoSelectedOnArm64) {
#if UINFER_HAVE_NEON
  const uinfer::KernelTable* neon = uinfer::kernels_for(uinfer::Backend::Neon);
  ASSERT_NE(neon, nullptr) << "all f32 entries are implemented, so neon must be available";
  EXPECT_STREQ(neon->name, "neon");
  EXPECT_NE(neon->gemv_f32, nullptr);
  EXPECT_NE(neon->gemm_f32, nullptr);
  EXPECT_NE(neon->rmsnorm, nullptr);
  EXPECT_NE(neon->rope, nullptr);
  EXPECT_NE(neon->softmax, nullptr);
  EXPECT_NE(neon->silu_mul, nullptr);
  EXPECT_NE(neon->dot, nullptr);
  EXPECT_NE(neon->axpy, nullptr);
  EXPECT_EQ(uinfer::resolve_auto(), uinfer::Backend::Neon);
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Auto), neon);
#endif
}

// ---------------------------------------------------------------------------
// Int8 weight-only kernels: q8 rows with per-row f32 scales (W8A32).
// ---------------------------------------------------------------------------

struct Q8Data {
  std::vector<int8_t> q;
  std::vector<float> scale;
  int rows = 0;
  int cols = 0;
  int group = 0;

  uinfer::QMatrix8 view() const {
    return uinfer::QMatrix8{q.data(), scale.data(), rows, cols, group};
  }
};

Q8Data MakeRandomQ8(int rows, int cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> qdist(-127, 127);
  std::uniform_real_distribution<float> sdist(1e-3f, 2.0f);
  Q8Data data;
  data.rows = rows;
  data.cols = cols;
  data.q.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  data.scale.resize(static_cast<size_t>(rows));
  for (int8_t& value : data.q) {
    value = static_cast<int8_t>(qdist(rng));
  }
  for (float& value : data.scale) {
    value = sdist(rng);
  }
  return data;
}

// The dequantize-then-f32 reference: W[r,j] = q[r,j] * scale[r].
std::vector<float> DequantizeQ8(const Q8Data& data) {
  std::vector<float> wd(static_cast<size_t>(data.rows) * static_cast<size_t>(data.cols));
  for (int r = 0; r < data.rows; ++r) {
    const float scale = data.scale[static_cast<size_t>(r)];
    for (int j = 0; j < data.cols; ++j) {
      wd[static_cast<size_t>(r) * data.cols + j] =
          static_cast<float>(data.q[static_cast<size_t>(r) * data.cols + j]) * scale;
    }
  }
  return wd;
}

const std::vector<std::pair<int, int>>& Q8GemvShapes() {
  static const std::vector<std::pair<int, int>> shapes = {
      {1, 1},     {1, 15},     {3, 17},     {17, 17},    {64, 64},
      {896, 896}, {4096, 896}, {896, 4864}, {4864, 896},
  };
  return shapes;
}

const std::vector<std::pair<int, int>>& Q8GemmShapes() {
  static const std::vector<std::pair<int, int>> shapes = {
      {1, 1}, {3, 15}, {17, 17}, {896, 896}, {4096, 896}, {896, 4864},
  };
  return shapes;
}

class Int8 : public testing::TestWithParam<BackendCase> {
 protected:
  const uinfer::KernelTable& table() const { return GetParam().table(); }
};

TEST_P(Int8, KernelMatchesDequantRef) {
  const uinfer::KernelTable& kernel = table();
  if (kernel.gemv_q8 == nullptr) {
    ASSERT_STREQ(kernel.name, "accelerate") << "only the accelerate backend may omit q8 entries";
    GTEST_SKIP() << "gemv_q8 is null for the documented accelerate backend";
  }
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  uinfer::ThreadPool pool_one(1);
  uinfer::ThreadPool pool_four(4);

  for (const auto& [rows, cols] : Q8GemvShapes()) {
    SCOPED_TRACE("rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
    const Q8Data data = MakeRandomQ8(rows, cols, 20000u + 131u * rows + cols);
    const std::vector<float> wd = DequantizeQ8(data);
    const std::vector<float> x =
        RandomVector(static_cast<size_t>(cols), 21000u + 131u * rows + cols);
    const std::vector<float> bias = RandomVector(static_cast<size_t>(rows), 22000u + rows);
    std::vector<float> expected(static_cast<size_t>(rows));
    std::vector<float> got_one(static_cast<size_t>(rows));
    std::vector<float> got_four(static_cast<size_t>(rows));
    ref.gemv_f32(wd.data(), x.data(), bias.data(), expected.data(), rows, cols, pool_one);
    const uinfer::QMatrix8 view = data.view();
    kernel.gemv_q8(view, x.data(), bias.data(), got_one.data(), pool_one);
    kernel.gemv_q8(view, x.data(), bias.data(), got_four.data(), pool_four);

    EXPECT_EQ(std::memcmp(got_one.data(), got_four.data(), got_one.size() * sizeof(float)), 0)
        << "result changed with the thread count";

    std::vector<double> magnitudes(static_cast<size_t>(rows), 0.0);
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < cols; ++j) {
        magnitudes[static_cast<size_t>(r)] +=
            std::abs(static_cast<double>(wd[static_cast<size_t>(r) * cols + j]) * x[j]);
      }
    }
    ExpectAllNear(got_one, expected, magnitudes, /*int8=*/true);
  }

  // group != 0 is rejected before any work happens.
  {
    Q8Data data = MakeRandomQ8(17, 17, 23000u);
    data.group = 8;
    const std::vector<float> x = RandomVector(17, 23001u);
    std::vector<float> y(17);
    const uinfer::QMatrix8 view = data.view();
    EXPECT_THROW(kernel.gemv_q8(view, x.data(), nullptr, y.data(), pool_one), uinfer::Error);
  }
}

TEST_P(Int8, GemmMatchesDequantRef) {
  const uinfer::KernelTable& kernel = table();
  if (kernel.gemm_q8 == nullptr) {
    ASSERT_STREQ(kernel.name, "accelerate") << "only the accelerate backend may omit q8 entries";
    GTEST_SKIP() << "gemm_q8 is null for the documented accelerate backend";
  }
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  uinfer::ThreadPool pool_one(1);
  uinfer::ThreadPool pool_four(4);

  // Many tokens on wide rows reach the tiles and blocks of a tiled kernel.
  const std::vector<std::pair<int, int>> tiled_shapes = {{17, 17}, {13, 2049}, {5, 4871}};
  for (const int n : {1, 3, 5, 7, 9, 40, 130}) {
    for (const auto& [rows, cols] : n <= 7 ? Q8GemmShapes() : tiled_shapes) {
      SCOPED_TRACE("N=" + std::to_string(n) + " rows=" + std::to_string(rows) +
                   " cols=" + std::to_string(cols));
      const Q8Data data = MakeRandomQ8(rows, cols, 24000u + 131u * rows + cols + n);
      const std::vector<float> wd = DequantizeQ8(data);
      const std::vector<float> x = RandomVector(static_cast<size_t>(n) * static_cast<size_t>(cols),
                                                25000u + rows + cols + n);
      const std::vector<float> bias = RandomVector(static_cast<size_t>(rows), 26000u + rows);
      const size_t output_count = static_cast<size_t>(n) * static_cast<size_t>(rows);
      std::vector<float> expected(output_count);
      std::vector<float> got_one(output_count);
      std::vector<float> got_four(output_count);
      ref.gemm_f32(x.data(), wd.data(), bias.data(), expected.data(), n, rows, cols, pool_one);
      const uinfer::QMatrix8 view = data.view();
      kernel.gemm_q8(x.data(), view, bias.data(), got_one.data(), n, pool_one);
      kernel.gemm_q8(x.data(), view, bias.data(), got_four.data(), n, pool_four);

      EXPECT_EQ(std::memcmp(got_one.data(), got_four.data(), got_one.size() * sizeof(float)), 0)
          << "result changed with the thread count";

      std::vector<double> magnitudes(output_count, 0.0);
      for (int i = 0; i < n; ++i) {
        for (int r = 0; r < rows; ++r) {
          double magnitude = 0.0;
          for (int j = 0; j < cols; ++j) {
            magnitude += std::abs(static_cast<double>(wd[static_cast<size_t>(r) * cols + j]) *
                                  x[static_cast<size_t>(i) * cols + j]);
          }
          magnitudes[static_cast<size_t>(i) * rows + r] = magnitude;
        }
      }
      ExpectAllNear(got_one, expected, magnitudes, /*int8=*/true);
    }
  }

  // group != 0 is rejected before any work happens.
  {
    Q8Data data = MakeRandomQ8(17, 17, 27000u);
    data.group = 8;
    const std::vector<float> x = RandomVector(17, 27001u);
    std::vector<float> y(17);
    const uinfer::QMatrix8 view = data.view();
    EXPECT_THROW(kernel.gemm_q8(x.data(), view, nullptr, y.data(), 1, pool_one), uinfer::Error);
  }
}

TEST(BackendTables, CompleteF32AndDocumentedQ8Skips) {
  std::vector<std::string> skips;
  for (const BackendCase& backend : CompiledBackends()) {
    const uinfer::KernelTable& table = backend.table();
    EXPECT_NE(table.gemv_f32, nullptr) << table.name;
    EXPECT_NE(table.gemm_f32, nullptr) << table.name;
    EXPECT_NE(table.rmsnorm, nullptr) << table.name;
    EXPECT_NE(table.rope, nullptr) << table.name;
    EXPECT_NE(table.softmax, nullptr) << table.name;
    EXPECT_NE(table.silu_mul, nullptr) << table.name;
    EXPECT_NE(table.dot, nullptr) << table.name;
    EXPECT_NE(table.axpy, nullptr) << table.name;
    if (table.gemv_q8 == nullptr) {
      skips.push_back(std::string(table.name) + ":gemv_q8");
    }
    if (table.gemm_q8 == nullptr) {
      skips.push_back(std::string(table.name) + ":gemm_q8");
    }
  }

  std::vector<std::string> expected;
#if UINFER_HAVE_ACCELERATE
  expected = {"accelerate:gemv_q8", "accelerate:gemm_q8"};
#endif
  std::cout << "kernel entries skipped:";
  if (skips.empty()) {
    std::cout << " none";
  } else {
    for (const std::string& entry : skips) {
      std::cout << " " << entry;
    }
  }
  std::cout << "\n";
  EXPECT_EQ(skips, expected);
}

std::string BackendCaseName(const testing::TestParamInfo<BackendCase>& info) {
  return std::string(info.param.name);
}

INSTANTIATE_TEST_SUITE_P(CompiledBackends, Kernels, testing::ValuesIn(CompiledBackends()),
                         BackendCaseName);

INSTANTIATE_TEST_SUITE_P(CompiledBackends, Int8, testing::ValuesIn(CompiledBackends()),
                         BackendCaseName);

}  // namespace
