#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

// Every backend compiled into this binary. Tables that are still incomplete
// are exercised entry by entry: a null entry is reported as skipped, not as a
// failure (D-WAVE-2.2).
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

// D-WAVE-2.6 scale-aware relative tolerance: |a - b| <= KERNEL_REL_TOL *
// max(1, sum_k |w_k x_k|). A dot that is small only through cancellation is
// therefore tested against the magnitude of the terms, not against zero.
double Tolerance(double magnitude) {
  return uinfer::thresholds::KERNEL_REL_TOL * std::max(1.0, magnitude);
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
                   const std::vector<double>& magnitudes) {
  ASSERT_EQ(got.size(), want.size());
  ASSERT_EQ(got.size(), magnitudes.size());
  for (size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], want[i], Tolerance(magnitudes[i])) << "element " << i;
  }
}

TEST_P(Kernels, GemvF32) {
  const uinfer::KernelTable& kernel = table();
  if (kernel.gemv_f32 == nullptr) {
    GTEST_SKIP() << "gemv_f32 is null for backend " << kernel.name;
  }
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
  if (kernel.gemm_f32 == nullptr) {
    GTEST_SKIP() << "gemm_f32 is null for backend " << kernel.name;
  }
  const uinfer::KernelTable& ref = uinfer::ref_kernels();
  uinfer::ThreadPool pool_one(1);
  uinfer::ThreadPool pool_four(4);

  for (const int n : {1, 3, 8}) {
    for (const auto& [m, k] : GemmShapes()) {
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
      ref.gemm_f32(x.data(), w.data(), bias.data(), expected.data(), n, m, k, pool_one);
      kernel.gemm_f32(x.data(), w.data(), bias.data(), got_one.data(), n, m, k, pool_one);
      kernel.gemm_f32(x.data(), w.data(), bias.data(), got_four.data(), n, m, k, pool_four);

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
  if (kernel.rmsnorm == nullptr) {
    GTEST_SKIP() << "rmsnorm is null for backend " << kernel.name;
  }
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
  if (kernel.rope == nullptr) {
    GTEST_SKIP() << "rope is null for backend " << kernel.name;
  }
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
  if (kernel.softmax == nullptr) {
    GTEST_SKIP() << "softmax is null for backend " << kernel.name;
  }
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
  if (kernel.silu_mul == nullptr) {
    GTEST_SKIP() << "silu_mul is null for backend " << kernel.name;
  }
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
  if (kernel.dot == nullptr) {
    GTEST_SKIP() << "dot is null for backend " << kernel.name;
  }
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
  if (kernel.axpy == nullptr) {
    GTEST_SKIP() << "axpy is null for backend " << kernel.name;
  }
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

INSTANTIATE_TEST_SUITE_P(CompiledBackends, Kernels, testing::ValuesIn(CompiledBackends()),
                         [](const testing::TestParamInfo<BackendCase>& info) {
                           return std::string(info.param.name);
                         });

}  // namespace
