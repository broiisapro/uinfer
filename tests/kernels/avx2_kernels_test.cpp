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

namespace {

struct Q8Data {
  std::vector<int8_t> q;
  std::vector<float> scale;
};

// Per-output-row symmetric quantization, kept local so the AVX2 test does not
// depend on the quantization module (same format as the int8 weight storage:
// scale[r] = max_j |W[r, j]| / 127, round half away from zero).
Q8Data QuantizeRows(const std::vector<float>& w, int rows, int cols) {
  Q8Data out;
  out.q.assign(w.size(), 0);
  out.scale.assign(rows, 0.0f);
  for (int r = 0; r < rows; ++r) {
    float max_abs = 0.0f;
    for (int j = 0; j < cols; ++j) {
      max_abs = std::max(max_abs, std::abs(w[static_cast<size_t>(r) * cols + j]));
    }
    const float scale = max_abs / 127.0f;
    out.scale[r] = scale;
    if (scale == 0.0f) {
      continue;
    }
    for (int j = 0; j < cols; ++j) {
      const float value = w[static_cast<size_t>(r) * cols + j] / scale;
      out.q[static_cast<size_t>(r) * cols + j] = static_cast<int8_t>(std::lround(value));
    }
  }
  return out;
}

std::vector<float> Dequantize(const Q8Data& data, int rows, int cols) {
  std::vector<float> w(static_cast<size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < cols; ++j) {
      w[static_cast<size_t>(r) * cols + j] =
          static_cast<float>(data.q[static_cast<size_t>(r) * cols + j]) * data.scale[r];
    }
  }
  return w;
}

void ExpectInt8Relative(float actual, float expected, double scale, const std::string& what) {
  EXPECT_NEAR(static_cast<double>(actual), static_cast<double>(expected),
              uinfer::thresholds::INT8_KERNEL_REL_TOL * std::max(1.0, scale))
      << what;
}

}  // namespace

// D's parameterized suite covers q8 on representative shapes; this adds the
// widening-load tails (cols not a multiple of 8), K = 1, a null bias and a
// gemm token block.
TEST(Int8, Q8LaneTailShapes) {
  std::mt19937 gen(4321);
  uinfer::ThreadPool pool(1);
  for (const auto& [rows, cols] :
       std::vector<std::pair<int, int>>{{1, 1}, {3, 9}, {5, 10}, {7, 22}, {9, 23}, {33, 1006}}) {
    const std::vector<float> w = RandomVector(gen, static_cast<size_t>(rows) * cols, -2.0f, 2.0f);
    const Q8Data quantized = QuantizeRows(w, rows, cols);
    const std::vector<float> dequantized = Dequantize(quantized, rows, cols);
    const uinfer::QMatrix8 view{quantized.q.data(), quantized.scale.data(), rows, cols, 0};
    const std::vector<float> x = RandomVector(gen, cols);
    const std::vector<float> bias = RandomVector(gen, rows);
    const auto gemv_magnitude = [&](int r) {
      double scale = 0.0;
      for (int j = 0; j < cols; ++j) {
        scale +=
            std::abs(static_cast<double>(dequantized[static_cast<size_t>(r) * cols + j]) * x[j]);
      }
      return scale;
    };
    std::vector<float> expected(rows);
    std::vector<float> actual(rows);
    Ref().gemv_f32(dequantized.data(), x.data(), bias.data(), expected.data(), rows, cols, pool);
    Avx2().gemv_q8(view, x.data(), bias.data(), actual.data(), pool);
    for (int r = 0; r < rows; ++r) {
      ExpectInt8Relative(actual[r], expected[r], gemv_magnitude(r),
                         "gemv_q8 rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
    }
    std::vector<float> actual_no_bias(rows);
    Ref().gemv_f32(dequantized.data(), x.data(), nullptr, expected.data(), rows, cols, pool);
    Avx2().gemv_q8(view, x.data(), nullptr, actual_no_bias.data(), pool);
    for (int r = 0; r < rows; ++r) {
      ExpectInt8Relative(actual_no_bias[r], expected[r], gemv_magnitude(r), "gemv_q8 without bias");
    }

    const int n = 5;
    const std::vector<float> xm = RandomVector(gen, static_cast<size_t>(n) * cols);
    const auto gemm_magnitude = [&](int i, int r) {
      double scale = 0.0;
      for (int j = 0; j < cols; ++j) {
        scale += std::abs(static_cast<double>(dequantized[static_cast<size_t>(r) * cols + j]) *
                          xm[static_cast<size_t>(i) * cols + j]);
      }
      return scale;
    };
    std::vector<float> expected_m(static_cast<size_t>(n) * rows);
    Ref().gemm_f32(xm.data(), dequantized.data(), bias.data(), expected_m.data(), n, rows, cols,
                   pool);
    std::vector<float> actual_m(static_cast<size_t>(n) * rows);
    Avx2().gemm_q8(xm.data(), view, bias.data(), actual_m.data(), n, pool);
    for (int i = 0; i < n; ++i) {
      for (int r = 0; r < rows; ++r) {
        ExpectInt8Relative(
            actual_m[static_cast<size_t>(i) * rows + r],
            expected_m[static_cast<size_t>(i) * rows + r], gemm_magnitude(i, r),
            "gemm_q8 rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
      }
    }
  }
}

#endif  // UINFER_HAVE_AVX2
