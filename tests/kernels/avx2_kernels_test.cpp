#include <uinfer/kernels.h>
#include <uinfer/tensor.h>

#include "../../src/kernels/backends.h"
#include "../thresholds.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if UINFER_HAVE_AVX2

namespace {

const uinfer::KernelTable& Avx2() { return uinfer::avx2_kernels(); }
const uinfer::KernelTable& Ref() { return *uinfer::kernels_for(uinfer::Backend::Ref); }

std::vector<float> RandomVector(std::mt19937& gen, size_t n, float lo = -1.0f, float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> values(n);
  for (float& value : values) {
    value = dist(gen);
  }
  return values;
}

// FR-1.22/D-WAVE-2 tolerance: |actual - expected| <= KERNEL_REL_TOL *
// max(1, sum_k |w_k x_k|), with the scale supplied by the caller.
void ExpectRelative(float actual, float expected, double scale, const std::string& what) {
  EXPECT_NEAR(static_cast<double>(actual), static_cast<double>(expected),
              uinfer::thresholds::KERNEL_REL_TOL * std::max(1.0, scale))
      << what;
}

double GemvMagnitude(const std::vector<float>& w, const std::vector<float>& x, int r, int k) {
  double scale = 0.0;
  for (int j = 0; j < k; ++j) {
    scale += std::abs(static_cast<double>(w[static_cast<size_t>(r) * k + j]) * x[j]);
  }
  return scale;
}

}  // namespace

TEST(Avx2, RegistryReportsAvailable) {
  const uinfer::KernelTable* table = uinfer::kernels_for(uinfer::Backend::Avx2);
  ASSERT_NE(table, nullptr);
  EXPECT_STREQ(table->name, "avx2");
}

// The shapes below are chosen so that every residual class of the 32-wide main
// loop, the 8-wide second loop and the scalar tail is exercised for each
// entry; the representative shapes live in D's parameterized suite
// (CompiledBackends/Kernels.*/avx2).
TEST(Avx2, GemvAndGemmLaneTailShapes) {
  std::mt19937 gen(1234);
  uinfer::ThreadPool pool(1);
  for (const auto& [m, k] : std::vector<std::pair<int, int>>{
           {3, 9}, {1, 23}, {17, 47}, {5, 71}, {33, 1007}, {9, 1000}}) {
    const std::vector<float> w = RandomVector(gen, static_cast<size_t>(m) * k);
    const std::vector<float> x = RandomVector(gen, k);
    const std::vector<float> bias = RandomVector(gen, m);
    std::vector<float> expected(m);
    std::vector<float> actual(m);
    Ref().gemv_f32(w.data(), x.data(), bias.data(), expected.data(), m, k, pool);
    Avx2().gemv_f32(w.data(), x.data(), bias.data(), actual.data(), m, k, pool);
    for (int r = 0; r < m; ++r) {
      ExpectRelative(actual[r], expected[r], GemvMagnitude(w, x, r, k),
                     "gemv_f32 m=" + std::to_string(m) + " k=" + std::to_string(k));
    }
    std::vector<float> actual_no_bias(m);
    Avx2().gemv_f32(w.data(), x.data(), nullptr, actual_no_bias.data(), m, k, pool);
    Ref().gemv_f32(w.data(), x.data(), nullptr, expected.data(), m, k, pool);
    for (int r = 0; r < m; ++r) {
      ExpectRelative(actual_no_bias[r], expected[r], GemvMagnitude(w, x, r, k),
                     "gemv_f32 without bias");
    }
  }

  for (const auto& shape : std::vector<std::array<int, 3>>{
           {5, 3, 9}, {3, 17, 23}, {9, 5, 47}, {2, 33, 71}, {11, 64, 1007}}) {
    const int n = shape[0];
    const int m = shape[1];
    const int k = shape[2];
    const std::vector<float> x = RandomVector(gen, static_cast<size_t>(n) * k);
    const std::vector<float> w = RandomVector(gen, static_cast<size_t>(m) * k);
    const std::vector<float> bias = RandomVector(gen, m);
    std::vector<float> expected(static_cast<size_t>(n) * m);
    std::vector<float> actual(static_cast<size_t>(n) * m);
    Ref().gemm_f32(x.data(), w.data(), bias.data(), expected.data(), n, m, k, pool);
    Avx2().gemm_f32(x.data(), w.data(), bias.data(), actual.data(), n, m, k, pool);
    for (int i = 0; i < n; ++i) {
      for (int r = 0; r < m; ++r) {
        double scale = 0.0;
        for (int j = 0; j < k; ++j) {
          scale += std::abs(static_cast<double>(w[static_cast<size_t>(r) * k + j]) *
                            x[static_cast<size_t>(i) * k + j]);
        }
        ExpectRelative(actual[static_cast<size_t>(i) * m + r],
                       expected[static_cast<size_t>(i) * m + r], scale,
                       "gemm_f32 n=" + std::to_string(n) + " m=" + std::to_string(m) +
                           " k=" + std::to_string(k));
      }
    }
  }
}

TEST(Avx2, DotAndAxpyLaneTailShapes) {
  std::mt19937 gen(2345);
  for (const int n : {0, 1, 7, 8, 9, 15, 23, 31, 33, 47, 1000}) {
    const std::vector<float> a = RandomVector(gen, n);
    const std::vector<float> b = RandomVector(gen, n);
    double scale = 0.0;
    for (int i = 0; i < n; ++i) {
      scale += std::abs(static_cast<double>(a[i]) * b[i]);
    }
    ExpectRelative(Avx2().dot(a.data(), b.data(), n), Ref().dot(a.data(), b.data(), n), scale,
                   "dot n=" + std::to_string(n));

    const std::vector<float> x = RandomVector(gen, n);
    const std::vector<float> y = RandomVector(gen, n);
    std::vector<float> expected_y = y;
    std::vector<float> actual_y = y;
    const float alpha = -1.25f;
    Ref().axpy(alpha, x.data(), expected_y.data(), n);
    Avx2().axpy(alpha, x.data(), actual_y.data(), n);
    for (int i = 0; i < n; ++i) {
      ExpectRelative(actual_y[i], expected_y[i],
                     std::abs(static_cast<double>(alpha) * x[i]) + std::abs(y[i]),
                     "axpy n=" + std::to_string(n));
    }
    std::vector<float> aliased = x;
    Avx2().axpy(alpha, aliased.data(), aliased.data(), n);
    for (int i = 0; i < n; ++i) {
      ExpectRelative(aliased[i], x[i] * (1.0f + alpha),
                     std::abs(static_cast<double>(alpha) * x[i]) + std::abs(x[i]), "axpy alias");
    }
  }
}

TEST(Avx2, ElementwiseLaneTailShapes) {
  std::mt19937 gen(3456);
  for (const int n : {1, 7, 9, 17, 23, 1000}) {
    const std::vector<float> x = RandomVector(gen, n);
    const std::vector<float> w = RandomVector(gen, n, 0.5f, 1.5f);
    std::vector<float> expected(n);
    std::vector<float> actual(n);
    Ref().rmsnorm(x.data(), w.data(), expected.data(), n, 1e-6f);
    Avx2().rmsnorm(x.data(), w.data(), actual.data(), n, 1e-6f);
    for (int i = 0; i < n; ++i) {
      ExpectRelative(actual[i], expected[i], std::abs(static_cast<double>(x[i]) * w[i]),
                     "rmsnorm n=" + std::to_string(n));
    }
    std::vector<float> inplace = x;
    Avx2().rmsnorm(inplace.data(), w.data(), inplace.data(), n, 1e-6f);
    for (int i = 0; i < n; ++i) {
      ExpectRelative(inplace[i], expected[i], std::abs(static_cast<double>(x[i]) * w[i]),
                     "rmsnorm in-place");
    }

    const std::vector<float> logits = RandomVector(gen, n, -30.0f, 30.0f);
    std::vector<float> expected_softmax = logits;
    std::vector<float> actual_softmax = logits;
    Ref().softmax(expected_softmax.data(), n);
    Avx2().softmax(actual_softmax.data(), n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      ExpectRelative(actual_softmax[i], expected_softmax[i],
                     std::abs(static_cast<double>(expected_softmax[i])),
                     "softmax n=" + std::to_string(n));
      sum += actual_softmax[i];
    }
    EXPECT_NEAR(sum, 1.0, 1e-5) << "softmax n=" << n;

    const std::vector<float> gate = RandomVector(gen, n, -20.0f, 20.0f);
    const std::vector<float> up = RandomVector(gen, n);
    std::vector<float> expected_silu(n);
    std::vector<float> actual_silu(n);
    Ref().silu_mul(gate.data(), up.data(), expected_silu.data(), n);
    Avx2().silu_mul(gate.data(), up.data(), actual_silu.data(), n);
    for (int i = 0; i < n; ++i) {
      ExpectRelative(actual_silu[i], expected_silu[i],
                     std::abs(static_cast<double>(expected_silu[i])),
                     "silu_mul n=" + std::to_string(n));
    }
    std::vector<float> aliased_gate = gate;
    Avx2().silu_mul(aliased_gate.data(), up.data(), aliased_gate.data(), n);
    for (int i = 0; i < n; ++i) {
      ExpectRelative(aliased_gate[i], expected_silu[i],
                     std::abs(static_cast<double>(expected_silu[i])), "silu_mul alias gate");
    }
  }

  for (const int head_dim : {18, 24, 66}) {
    for (const int n_heads : {1, 2, 14}) {
      const size_t total = static_cast<size_t>(n_heads) * head_dim;
      const std::vector<float> v = RandomVector(gen, total);
      const std::vector<float> cos = RandomVector(gen, head_dim / 2);
      const std::vector<float> sin = RandomVector(gen, head_dim / 2);
      std::vector<float> expected_rope = v;
      std::vector<float> actual_rope = v;
      ;
      Ref().rope(expected_rope.data(), n_heads, head_dim, 3, cos.data(), sin.data());
      Avx2().rope(actual_rope.data(), n_heads, head_dim, 3, cos.data(), sin.data());
      for (size_t i = 0; i < total; ++i) {
        ExpectRelative(actual_rope[i], expected_rope[i], std::abs(static_cast<double>(v[i])),
                       "rope head_dim=" + std::to_string(head_dim));
      }
    }
  }
}

#endif  // UINFER_HAVE_AVX2
