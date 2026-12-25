// Every NEON code path by name. A CPU only picks its best one, so the shared
// suite never reaches the others. Paths this CPU cannot run are left out.
#if defined(__aarch64__) || defined(__arm64__)

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <uinfer/cpu_info.h>
#include <uinfer/kernels.h>
#include <uinfer/quant.h>

#include "../../src/kernels/neon/neon_kernels.h"
#include "../thresholds.h"

namespace {

using uinfer::NeonBf16Isa;
using uinfer::NeonInt8Isa;

// Below, at and above a tile of tokens, and past a block of 128; columns past
// one, two and four blocks of 512.
constexpr int kTokens[] = {1, 8, 9, 17, 129};
constexpr int kCols[] = {17, 513, 1025, 2049};
constexpr int kRows = 19;

const uinfer::KernelTable& Ref() { return *uinfer::kernels_for(uinfer::Backend::Ref); }

std::vector<float> Random(size_t n, uint32_t seed, float low, float high) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(low, high);
  std::vector<float> values(n);
  std::generate(values.begin(), values.end(), [&] { return dist(rng); });
  return values;
}

// `got` has one more element than `want`, which must still hold `kGuard`.
constexpr float kGuard = 12345.0f;

void ExpectNear(const std::vector<float>& got, const std::vector<float>& want,
                const std::vector<double>& magnitude, double tolerance) {
  ASSERT_EQ(got.size(), want.size() + 1);
  EXPECT_EQ(got.back(), kGuard) << "written past the end";
  for (size_t i = 0; i < want.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], tolerance * std::max(1.0, magnitude[i])) << "element " << i;
  }
}

TEST(NeonPaths, Int8DotMatchesRef) {
  const uinfer::CpuInfo& cpu = uinfer::CpuInfo::get();
  std::vector<NeonInt8Isa> paths = {NeonInt8Isa::Base};
  if (cpu.dotprod) {
    paths.push_back(NeonInt8Isa::DotProd);
  }
  if (cpu.dotprod && cpu.i8mm) {
    paths.push_back(NeonInt8Isa::I8mm);
  }
  uinfer::ThreadPool one(1);
  uinfer::ThreadPool three(3);
  std::mt19937 rng(1);
  for (const int cols : kCols) {
    std::vector<int8_t> q(static_cast<size_t>(kRows) * cols);
    std::generate(q.begin(), q.end(),
                  [&] { return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); });
    const auto scale = Random(kRows, 2, 0.001f, 0.02f);
    const auto bias = Random(kRows, 3, -1.0f, 1.0f);
    uinfer::QMatrix8 w;
    w.q = q.data();
    w.scale = scale.data();
    w.rows = kRows;
    w.cols = cols;
    for (const int n : kTokens) {
      std::vector<int8_t> x(static_cast<size_t>(n) * cols);
      std::generate(x.begin(), x.end(),
                    [&] { return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); });
      const auto x_scales = Random(static_cast<size_t>(n), 4, 0.001f, 0.02f);
      std::vector<float> want(static_cast<size_t>(n) * kRows);
      Ref().gemm_q8_dot(x.data(), x_scales.data(), w, bias.data(), want.data(), n, one);
      std::vector<double> magnitude(want.size());
      for (size_t i = 0; i < want.size(); ++i) {
        magnitude[i] = std::fabs(double{want[i]});
      }
      for (const NeonInt8Isa path : paths) {
        SCOPED_TRACE("path " + std::to_string(static_cast<int>(path)) + ", " + std::to_string(n) +
                     " tokens, " + std::to_string(cols) + " columns");
        std::vector<float> got(want.size() + 1, kGuard), again(got);
        uinfer::NeonGemmQ8DotIsa(path, x.data(), x_scales.data(), w, bias.data(), got.data(), n,
                                 one);
        ExpectNear(got, want, magnitude, uinfer::thresholds::INT8_KERNEL_REL_TOL);
        uinfer::NeonGemmQ8DotIsa(path, x.data(), x_scales.data(), w, bias.data(), again.data(), n,
                                 three);
        EXPECT_EQ(std::memcmp(got.data(), again.data(), got.size() * sizeof(float)), 0);
        std::vector<float> row(kRows + 1, kGuard);
        uinfer::NeonGemvQ8DotIsa(path, w, x.data(), x_scales[0], bias.data(), row.data(), three);
        EXPECT_EQ(std::memcmp(row.data(), got.data(), kRows * sizeof(float)), 0);
      }
    }
  }
}

// The int8 GEMMs with f32 inputs. NeonGemmQ8 takes one by CPU and shape.
TEST(NeonPaths, Int8GemmMatchesRef) {
  const uinfer::CpuInfo& cpu = uinfer::CpuInfo::get();
  using Gemm = std::function<void(const float*, const uinfer::QMatrix8&, const float*, float*, int,
                                  uinfer::ThreadPool&)>;
  std::vector<std::pair<std::string, Gemm>> paths = {{"widen", uinfer::NeonGemmQ8Widen},
                                                     {"tiled", uinfer::NeonGemmQ8Tiled}};
  const auto split = [](NeonInt8Isa isa) {
    return [isa](const float* x, const uinfer::QMatrix8& w, const float* bias, float* y, int n,
                 uinfer::ThreadPool& pool) {
      ASSERT_TRUE(uinfer::NeonGemmQ8SplitIsa(isa, x, w, bias, y, n, pool));
    };
  };
  if (cpu.dotprod) {
    paths.emplace_back("split, SDOT", split(NeonInt8Isa::DotProd));
  }
  if (cpu.dotprod && cpu.i8mm) {
    paths.emplace_back("split, SMMLA", split(NeonInt8Isa::I8mm));
  }
  uinfer::ThreadPool one(1);
  uinfer::ThreadPool three(3);
  std::mt19937 rng(5);
  for (const int cols : {5, 17, 513, 2049}) {
    std::vector<int8_t> q(static_cast<size_t>(kRows) * cols);
    std::generate(q.begin(), q.end(),
                  [&] { return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); });
    const auto scale = Random(kRows, 6, 0.001f, 0.02f);
    const auto bias = Random(kRows, 7, -1.0f, 1.0f);
    uinfer::QMatrix8 w;
    w.q = q.data();
    w.scale = scale.data();
    w.rows = kRows;
    w.cols = cols;
    for (const int n : {2, 4, 7, 8, 9, 32}) {
      const auto x = Random(static_cast<size_t>(n) * cols, 8, -2.0f, 2.0f);
      std::vector<float> want(static_cast<size_t>(n) * kRows);
      Ref().gemm_q8(x.data(), w, bias.data(), want.data(), n, one);
      std::vector<double> magnitude(want.size());
      for (int i = 0; i < n; ++i) {
        for (int r = 0; r < kRows; ++r) {
          double sum = std::fabs(double{bias[static_cast<size_t>(r)]});
          for (int j = 0; j < cols; ++j) {
            sum += std::fabs(double{x[static_cast<size_t>(i) * cols + j]} *
                             q[static_cast<size_t>(r) * cols + j] * scale[static_cast<size_t>(r)]);
          }
          magnitude[static_cast<size_t>(i) * kRows + r] = sum;
        }
      }
      for (const auto& [name, gemm] : paths) {
        SCOPED_TRACE(name + ", " + std::to_string(n) + " tokens, " + std::to_string(cols) +
                     " columns");
        std::vector<float> got(want.size() + 1, kGuard), again(got);
        gemm(x.data(), w, bias.data(), got.data(), n, one);
        ExpectNear(got, want, magnitude, uinfer::thresholds::INT8_KERNEL_REL_TOL);
        gemm(x.data(), w, bias.data(), again.data(), n, three);
        EXPECT_EQ(std::memcmp(got.data(), again.data(), got.size() * sizeof(float)), 0);
      }
    }
  }
}

// One value far above the rest does not fit the fixed-point copy of a token, which
// then takes the widening code while its neighbours do not. In the even rows that
// value meets a zero weight, so there it hides no error in the other columns.
TEST(NeonPaths, OneHugeValueInATokenMatchesRef) {
  constexpr float kHuge = 1e10f;
  uinfer::ThreadPool one(1);
  uinfer::ThreadPool three(3);
  const uinfer::KernelTable& neon = *uinfer::kernels_for(uinfer::Backend::Neon);
  const uinfer::CpuInfo& cpu = uinfer::CpuInfo::get();
  const auto bias = Random(kRows, 14, -1.0f, 1.0f);

  // `dense` holds the weights as f32. `run` is called with (x, y, n, pool).
  const auto check = [&](const std::string& name, const std::vector<float>& dense, int cols,
                         int huge_col, const auto& reference, const auto& run) {
    for (const int n : {1, 3, 8}) {
      for (const int huge_token : {0, n / 2, n - 1}) {
        SCOPED_TRACE(name + ", " + std::to_string(cols) + " columns, token " +
                     std::to_string(huge_token) + " of " + std::to_string(n));
        auto x = Random(static_cast<size_t>(n) * cols, 15, -2.0f, 2.0f);
        x[static_cast<size_t>(huge_token) * cols + huge_col] = kHuge;
        std::vector<float> want(static_cast<size_t>(n) * kRows);
        reference(x.data(), want.data(), n, one);
        std::vector<double> magnitude(want.size());
        for (int i = 0; i < n; ++i) {
          for (int r = 0; r < kRows; ++r) {
            double sum = std::fabs(double{bias[static_cast<size_t>(r)]});
            for (int j = 0; j < cols; ++j) {
              sum += std::fabs(double{x[static_cast<size_t>(i) * cols + j]} *
                               dense[static_cast<size_t>(r) * cols + j]);
            }
            magnitude[static_cast<size_t>(i) * kRows + r] = sum;
          }
        }
        std::vector<float> got(want.size() + 1, kGuard), again(got);
        run(x.data(), got.data(), n, one);
        ExpectNear(got, want, magnitude, uinfer::thresholds::INT8_KERNEL_REL_TOL);
        run(x.data(), again.data(), n, three);
        EXPECT_EQ(std::memcmp(got.data(), again.data(), got.size() * sizeof(float)), 0);
      }
    }
  };

  for (const int cols : {45, 128, 896}) {
    // Rows of very different sizes, so that each has a scale of its own.
    const int huge_col = cols / 3;
    auto weights = Random(static_cast<size_t>(kRows) * cols, 16, -1.0f, 1.0f);
    for (int r = 0; r < kRows; ++r) {
      float* row = weights.data() + static_cast<size_t>(r) * cols;
      if (r % 2 == 0) {
        row[huge_col] = 0.0f;
      }
      std::for_each(row, row + cols, [&](float& value) { value *= static_cast<float>(r + 1); });
    }
    std::vector<float> dense(weights.size());

    const uinfer::Q8Matrix q8 = uinfer::quantize_rows_q8(weights.data(), kRows, cols, 0);
    const uinfer::QMatrix8 w8 = q8.view();
    for (int r = 0; r < kRows; ++r) {
      uinfer::dequantize_row_q8(w8, r, dense.data() + static_cast<size_t>(r) * cols);
    }
    const auto ref_q8 = [&](const float* x, float* y, int n, uinfer::ThreadPool& pool) {
      Ref().gemm_q8(x, w8, bias.data(), y, n, pool);
    };
    check("gemm_q8", dense, cols, huge_col, ref_q8,
          [&](const float* x, float* y, int n, uinfer::ThreadPool& pool) {
            neon.gemm_q8(x, w8, bias.data(), y, n, pool);
          });
    check("gemv_q8", dense, cols, huge_col, ref_q8,
          [&](const float* x, float* y, int n, uinfer::ThreadPool& pool) {
            for (int i = 0; i < n; ++i) {
              neon.gemv_q8(w8, x + static_cast<size_t>(i) * cols, bias.data(),
                           y + static_cast<size_t>(i) * kRows, pool);
            }
          });
    if (cpu.dotprod) {
      check("gemm_q8 with SDOT", dense, cols, huge_col, ref_q8,
            [&](const float* x, float* y, int n, uinfer::ThreadPool& pool) {
              ASSERT_TRUE(
                  uinfer::NeonGemmQ8SplitIsa(NeonInt8Isa::DotProd, x, w8, bias.data(), y, n, pool));
            });
    }
    if (cols % 32 != 0) {
      continue;
    }

    const uinfer::Q4Matrix q4 = uinfer::quantize_rows_q4_rtn(weights.data(), kRows, cols, 32);
    const uinfer::QMatrix4 w4 = q4.view();
    for (int r = 0; r < kRows; ++r) {
      uinfer::dequantize_row_q4(w4, r, dense.data() + static_cast<size_t>(r) * cols);
    }
    check(
        "gemm_q4", dense, cols, huge_col,
        [&](const float* x, float* y, int n, uinfer::ThreadPool& pool) {
          Ref().gemm_q4(x, w4, bias.data(), y, n, pool);
        },
        [&](const float* x, float* y, int n, uinfer::ThreadPool& pool) {
          neon.gemm_q4(x, w4, bias.data(), y, n, pool);
        });
  }
}

// With the dynamic schedule the tiled GEMM packs the tokens once for all threads.
// That code depends on the block of 512 columns and of 128 tokens it is in, so the
// shapes go past the second of both. The schedule must not change a single bit.
TEST(NeonPaths, TiledGemmDynamicScheduleMatchesStatic) {
  uinfer::ThreadPoolOptions options;
  options.threads = 3;
  uinfer::ThreadPool fixed(options);
  options.schedule = uinfer::Schedule::Dynamic;
  uinfer::ThreadPool dynamic(options);
  ASSERT_EQ(fixed.schedule(), uinfer::Schedule::Static);
  ASSERT_EQ(dynamic.schedule(), uinfer::Schedule::Dynamic);

  constexpr int kManyRows = 50;
  std::mt19937 rng(9);
  for (const int cols : {512, 513, 1300}) {
    const size_t elements = static_cast<size_t>(kManyRows) * cols;
    const auto weights = Random(elements, 10, -0.5f, 0.5f);
    std::vector<int8_t> q(elements);
    std::generate(q.begin(), q.end(),
                  [&] { return static_cast<int8_t>(static_cast<int>(rng() % 255) - 127); });
    const auto scale = Random(kManyRows, 11, 0.001f, 0.02f);
    const auto bias = Random(kManyRows, 12, -1.0f, 1.0f);
    uinfer::QMatrix8 w;
    w.q = q.data();
    w.scale = scale.data();
    w.rows = kManyRows;
    w.cols = cols;
    for (const int n : {128, 129, 261}) {
      SCOPED_TRACE(std::to_string(n) + " tokens, " + std::to_string(cols) + " columns");
      const auto x = Random(static_cast<size_t>(n) * cols, 13, -2.0f, 2.0f);
      const size_t outputs = static_cast<size_t>(n) * kManyRows;
      const auto check = [&](const char* format, double tolerance, const auto& weight,
                             const auto& reference, const auto& tiled) {
        SCOPED_TRACE(format);
        std::vector<float> want(outputs);
        reference(want.data());
        std::vector<double> magnitude(outputs);
        for (int i = 0; i < n; ++i) {
          for (int r = 0; r < kManyRows; ++r) {
            double sum = std::fabs(double{bias[static_cast<size_t>(r)]});
            for (int j = 0; j < cols; ++j) {
              sum += std::fabs(double{x[static_cast<size_t>(i) * cols + j]} * weight(r, j));
            }
            magnitude[static_cast<size_t>(i) * kManyRows + r] = sum;
          }
        }
        std::vector<float> got(outputs + 1, kGuard), again(got);
        tiled(got.data(), fixed);
        ExpectNear(got, want, magnitude, tolerance);
        tiled(again.data(), dynamic);
        EXPECT_EQ(std::memcmp(got.data(), again.data(), got.size() * sizeof(float)), 0);
      };
      check(
          "f32", uinfer::thresholds::KERNEL_REL_TOL,
          [&](int r, int j) { return double{weights[static_cast<size_t>(r) * cols + j]}; },
          [&](float* y) {
            Ref().gemm_f32(x.data(), weights.data(), bias.data(), y, n, kManyRows, cols, fixed);
          },
          [&](float* y, uinfer::ThreadPool& pool) {
            uinfer::NeonGemmF32Tiled(x.data(), weights.data(), bias.data(), y, n, kManyRows, cols,
                                     pool);
          });
      check(
          "int8, widened", uinfer::thresholds::INT8_KERNEL_REL_TOL,
          [&](int r, int j) {
            return double{scale[static_cast<size_t>(r)]} * q[static_cast<size_t>(r) * cols + j];
          },
          [&](float* y) { Ref().gemm_q8(x.data(), w, bias.data(), y, n, fixed); },
          [&](float* y, uinfer::ThreadPool& pool) {
            uinfer::NeonGemmQ8Tiled(x.data(), w, bias.data(), y, n, pool);
          });
    }
  }
}

TEST(NeonPaths, Bf16MatchesRef) {
  std::vector<NeonBf16Isa> paths = {NeonBf16Isa::Widen};
  if (uinfer::CpuInfo::get().bf16) {
    paths.push_back(NeonBf16Isa::Bf16);
  }
  uinfer::ThreadPool one(1);
  uinfer::ThreadPool three(3);
  for (const int cols : kCols) {
    const auto values = Random(static_cast<size_t>(kRows) * cols, 5, -1.0f, 1.0f);
    const uinfer::BF16Matrix owned = uinfer::to_bf16_matrix(values.data(), kRows, cols);
    const uinfer::QMatrixBF16 w = owned.view();
    const auto bias = Random(kRows, 6, -1.0f, 1.0f);
    for (const int n : kTokens) {
      const auto x = Random(static_cast<size_t>(n) * cols, 7, -2.0f, 2.0f);
      std::vector<float> want(static_cast<size_t>(n) * kRows);
      Ref().gemm_bf16(x.data(), w, bias.data(), want.data(), n, one);
      std::vector<double> magnitude(want.size());
      for (int i = 0; i < n; ++i) {
        for (int r = 0; r < kRows; ++r) {
          for (int j = 0; j < cols; ++j) {
            magnitude[static_cast<size_t>(i) * kRows + r] +=
                std::fabs(double{x[static_cast<size_t>(i) * cols + j]} *
                          values[static_cast<size_t>(r) * cols + j]);
          }
        }
      }
      for (const NeonBf16Isa path : paths) {
        SCOPED_TRACE("path " + std::to_string(static_cast<int>(path)) + ", " + std::to_string(n) +
                     " tokens, " + std::to_string(cols) + " columns");
        const double tolerance = path == NeonBf16Isa::Widen
                                     ? uinfer::thresholds::KERNEL_REL_TOL
                                     : uinfer::thresholds::BF16_KERNEL_REL_TOL;
        std::vector<float> got(want.size() + 1, kGuard), again(got);
        uinfer::NeonGemmBf16Isa(path, x.data(), w, bias.data(), got.data(), n, one);
        ExpectNear(got, want, magnitude, tolerance);
        uinfer::NeonGemmBf16Isa(path, x.data(), w, bias.data(), again.data(), n, three);
        EXPECT_EQ(std::memcmp(got.data(), again.data(), got.size() * sizeof(float)), 0);
        std::vector<float> row(kRows + 1, kGuard);
        uinfer::NeonGemvBf16Isa(path, w, x.data(), bias.data(), row.data(), three);
        ExpectNear(row, {want.begin(), want.begin() + kRows}, magnitude, tolerance);
      }
    }
  }
}

// max|x * w| overflows or vanishes here, the normalized values do not.
TEST(NeonPaths, RmsNormQuantFarFromOne) {
  for (const auto& [x_size, w_size] : {std::pair{1e34f, 1e6f}, {1e-30f, 1e-12f}}) {
    std::vector<float> x = Random(37, 8, -1.0f, 1.0f);
    for (float& value : x) {
      value *= x_size;
    }
    const std::vector<float> w(37, w_size);
    std::vector<int8_t> want(37), got(37);
    float want_scale = 0.0f;
    float got_scale = 0.0f;
    Ref().rmsnorm_quant_q8(x.data(), w.data(), 0.0f, 37, want.data(), &want_scale);
    uinfer::NeonRmsNormQuantQ8(x.data(), w.data(), 0.0f, 37, got.data(), &got_scale);
    ASSERT_TRUE(std::isfinite(want_scale) && want_scale > 0.0f);
    EXPECT_NEAR(got_scale, want_scale, uinfer::thresholds::KERNEL_REL_TOL * want_scale);
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_LE(std::abs(got[i] - want[i]), 1) << i;
    }
  }
}

}  // namespace

#endif  // arm64
