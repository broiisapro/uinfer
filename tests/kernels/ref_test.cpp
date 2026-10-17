#include <uinfer/kernels.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/threadpool.h>

#include "../thresholds.h"

namespace {

namespace fs = std::filesystem;

std::string Trim(std::string_view text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string_view::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(first, last - first + 1));
}

std::vector<int64_t> ParseShape(std::string_view header) {
  const auto key = header.find("'shape':");
  EXPECT_NE(key, std::string_view::npos) << "npy header has no shape";
  const auto open = header.find('(', key);
  EXPECT_NE(open, std::string_view::npos) << "npy shape has no '('";
  const auto close = header.find(')', open);
  EXPECT_NE(close, std::string_view::npos) << "npy shape has no ')'";
  const std::string body(header.substr(open + 1, close - open - 1));
  std::vector<int64_t> shape;
  std::string_view rest(body);
  while (true) {
    const auto comma = rest.find(',');
    const std::string token = Trim(rest.substr(0, comma));
    if (!token.empty()) {
      shape.push_back(std::stoll(token));
    }
    if (comma == std::string_view::npos) {
      break;
    }
    rest.remove_prefix(comma + 1);
  }
  return shape;
}

struct Npy {
  std::vector<int64_t> shape;
  std::vector<float> data;

  int64_t ElementCount() const {
    int64_t count = 1;
    for (const int64_t dim : shape) {
      count *= dim;
    }
    return count;
  }
};

Npy LoadNpy(const std::string& name) {
  const fs::path path = fs::path(UINFER_FIXTURES_DIR) / "kernels" / (name + ".npy");
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + path.string());
  }
  char magic[6] = {};
  in.read(magic, 6);
  if (!in || std::string(magic, 6) != std::string("\x93NUMPY", 6)) {
    throw std::runtime_error("bad npy magic in " + path.string());
  }
  uint8_t major = 0;
  uint8_t minor = 0;
  in.read(reinterpret_cast<char*>(&major), 1);
  in.read(reinterpret_cast<char*>(&minor), 1);
  uint32_t header_size = 0;
  if (major == 1) {
    uint16_t size16 = 0;
    in.read(reinterpret_cast<char*>(&size16), 2);
    header_size = size16;
  } else if (major == 2 || major == 3) {
    in.read(reinterpret_cast<char*>(&header_size), 4);
  } else {
    throw std::runtime_error("unsupported npy version in " + path.string());
  }
  std::string header(header_size, '\0');
  in.read(header.data(), static_cast<std::streamsize>(header_size));
  if (!in) {
    throw std::runtime_error("truncated npy header in " + path.string());
  }
  if (header.find("'<f4'") == std::string::npos) {
    throw std::runtime_error("not little-endian f32: " + path.string());
  }
  if (header.find("'fortran_order': False") == std::string::npos) {
    throw std::runtime_error("not C order: " + path.string());
  }
  Npy result;
  result.shape = ParseShape(header);
  const int64_t count = result.ElementCount();
  result.data.resize(static_cast<size_t>(count));
  if (count > 0) {
    in.read(reinterpret_cast<char*>(result.data.data()),
            count * static_cast<int64_t>(sizeof(float)));
    if (!in) {
      throw std::runtime_error("truncated npy data in " + path.string());
    }
  }
  return result;
}

double AbsoluteScale(double value) { return std::max(1.0, std::fabs(value)); }

bool WithinTolerance(double actual, double expected, double scale) {
  return std::fabs(actual - expected) <= uinfer::thresholds::KERNEL_REL_TOL * std::max(1.0, scale);
}

void ExpectClose(double actual, double expected, double scale, const std::string& where) {
  EXPECT_LE(std::fabs(actual - expected), uinfer::thresholds::KERNEL_REL_TOL * std::max(1.0, scale))
      << where << ": actual=" << actual << " expected=" << expected;
}

double DotProductScale(const float* a, const float* b, int64_t n) {
  double scale = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    scale += std::fabs(static_cast<double>(a[i]) * static_cast<double>(b[i]));
  }
  return scale;
}

struct Q8Fixture {
  std::vector<int8_t> q;
  std::vector<float> scale;
  int rows = 0;
  int cols = 0;

  uinfer::QMatrix8 view() const { return uinfer::QMatrix8{q.data(), scale.data(), rows, cols, 0}; }
};

Q8Fixture MakeQ8(const Npy& q, const Npy& scale) {
  EXPECT_EQ(q.shape.size(), 2u);
  EXPECT_EQ(scale.shape.size(), 1u);
  Q8Fixture fixture;
  fixture.rows = static_cast<int>(q.shape[0]);
  fixture.cols = static_cast<int>(q.shape[1]);
  fixture.scale = scale.data;
  fixture.q.resize(q.data.size());
  std::transform(q.data.begin(), q.data.end(), fixture.q.begin(),
                 [](float value) { return static_cast<int8_t>(value); });
  return fixture;
}

}  // namespace

TEST(RefKernels, GemvMatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->gemv_f32, nullptr);
  uinfer::ThreadPool pool(1);

  for (const auto& [m, k] :
       std::vector<std::pair<int, int>>{{1, 1}, {5, 37}, {17, 64}, {33, 100}}) {
    const std::string prefix = "gemv_m" + std::to_string(m) + "_k" + std::to_string(k);
    const Npy w = LoadNpy(prefix + "_w");
    const Npy x = LoadNpy(prefix + "_x");
    const Npy bias = LoadNpy(prefix + "_bias");
    const Npy golden = LoadNpy(prefix + "_y");
    ASSERT_EQ(w.ElementCount(), m * k) << prefix;
    ASSERT_EQ(x.ElementCount(), k) << prefix;
    ASSERT_EQ(bias.ElementCount(), m) << prefix;
    ASSERT_EQ(golden.ElementCount(), m) << prefix;

    std::vector<float> y(static_cast<size_t>(m), 0.0f);
    ref->gemv_f32(w.data.data(), x.data.data(), bias.data.data(), y.data(), m, k, pool);
    for (int r = 0; r < m; ++r) {
      const double scale =
          DotProductScale(w.data.data() + static_cast<int64_t>(r) * k, x.data.data(), k);
      ExpectClose(y[r], golden.data[r], scale, prefix + " row " + std::to_string(r));
    }
  }
}

TEST(RefKernels, GemmMatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->gemm_f32, nullptr);
  uinfer::ThreadPool pool(1);

  const std::vector<std::array<int, 3>> shapes = {{2, 5, 37}, {3, 17, 64}, {4, 33, 100}, {5, 1, 1}};
  for (const auto& [n, m, k] : shapes) {
    const std::string prefix =
        "gemm_n" + std::to_string(n) + "_m" + std::to_string(m) + "_k" + std::to_string(k);
    const Npy x = LoadNpy(prefix + "_x");
    const Npy w = LoadNpy(prefix + "_w");
    const Npy bias = LoadNpy(prefix + "_bias");
    const Npy golden = LoadNpy(prefix + "_y");
    ASSERT_EQ(x.ElementCount(), n * k) << prefix;
    ASSERT_EQ(w.ElementCount(), m * k) << prefix;
    ASSERT_EQ(bias.ElementCount(), m) << prefix;
    ASSERT_EQ(golden.ElementCount(), n * m) << prefix;

    std::vector<float> y(static_cast<size_t>(n) * m, 0.0f);
    ref->gemm_f32(x.data.data(), w.data.data(), bias.data.data(), y.data(), n, m, k, pool);
    for (int i = 0; i < n; ++i) {
      for (int r = 0; r < m; ++r) {
        const double scale = DotProductScale(x.data.data() + static_cast<int64_t>(i) * k,
                                             w.data.data() + static_cast<int64_t>(r) * k, k);
        ExpectClose(y[static_cast<int64_t>(i) * m + r],
                    golden.data[static_cast<int64_t>(i) * m + r], scale,
                    prefix + " token " + std::to_string(i) + " row " + std::to_string(r));
      }
    }
  }
}

TEST(RefKernels, Q8GemvMatchesDequantizedNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->gemv_q8, nullptr);
  uinfer::ThreadPool pool(1);

  for (const auto& [m, k] :
       std::vector<std::pair<int, int>>{{1, 1}, {5, 37}, {17, 64}, {33, 100}}) {
    const std::string prefix = "q8gemv_m" + std::to_string(m) + "_k" + std::to_string(k);
    const Npy q = LoadNpy(prefix + "_q");
    const Npy scale = LoadNpy(prefix + "_scale");
    const Npy x = LoadNpy(prefix + "_x");
    const Npy bias = LoadNpy(prefix + "_bias");
    const Npy golden = LoadNpy(prefix + "_y");
    const Q8Fixture q8 = MakeQ8(q, scale);
    const uinfer::QMatrix8 matrix = q8.view();
    ASSERT_EQ(matrix.rows, m) << prefix;
    ASSERT_EQ(matrix.cols, k) << prefix;

    std::vector<float> y(static_cast<size_t>(m), 0.0f);
    ref->gemv_q8(matrix, x.data.data(), bias.data.data(), y.data(), pool);
    for (int r = 0; r < m; ++r) {
      double scale_sum = 0.0;
      for (int j = 0; j < k; ++j) {
        const double weight = static_cast<double>(matrix.q[static_cast<int64_t>(r) * k + j]) *
                              static_cast<double>(matrix.scale[r]);
        scale_sum += std::fabs(weight * static_cast<double>(x.data[j]));
      }
      ExpectClose(y[r], golden.data[r], scale_sum, prefix + " row " + std::to_string(r));
    }
  }
}

TEST(RefKernels, Q8GemmMatchesDequantizedNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->gemm_q8, nullptr);
  uinfer::ThreadPool pool(1);

  const std::vector<std::array<int, 3>> shapes = {{2, 5, 37}, {3, 17, 64}, {4, 33, 100}, {5, 1, 1}};
  for (const auto& [n, m, k] : shapes) {
    const std::string prefix =
        "q8gemm_n" + std::to_string(n) + "_m" + std::to_string(m) + "_k" + std::to_string(k);
    const Npy q = LoadNpy(prefix + "_q");
    const Npy scale = LoadNpy(prefix + "_scale");
    const Npy x = LoadNpy(prefix + "_x");
    const Npy bias = LoadNpy(prefix + "_bias");
    const Npy golden = LoadNpy(prefix + "_y");
    const Q8Fixture q8 = MakeQ8(q, scale);
    const uinfer::QMatrix8 matrix = q8.view();
    std::vector<float> y(static_cast<size_t>(n) * m, 0.0f);
    ref->gemm_q8(x.data.data(), matrix, bias.data.data(), y.data(), n, pool);
    for (int i = 0; i < n; ++i) {
      for (int r = 0; r < m; ++r) {
        double scale_sum = 0.0;
        for (int j = 0; j < k; ++j) {
          const double weight = static_cast<double>(matrix.q[static_cast<int64_t>(r) * k + j]) *
                                static_cast<double>(matrix.scale[r]);
          scale_sum +=
              std::fabs(weight * static_cast<double>(x.data[static_cast<int64_t>(i) * k + j]));
        }
        ExpectClose(y[static_cast<int64_t>(i) * m + r],
                    golden.data[static_cast<int64_t>(i) * m + r], scale_sum,
                    prefix + " token " + std::to_string(i) + " row " + std::to_string(r));
      }
    }
  }
}

TEST(RmsNorm, MatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->rmsnorm, nullptr);

  for (const auto& [prefix, n] :
       std::vector<std::pair<std::string, int>>{{"rmsnorm_normal_n64", 64},
                                                {"rmsnorm_large_n64", 64},
                                                {"rmsnorm_zero_n37", 37},
                                                {"rmsnorm_single_n1", 1}}) {
    const Npy x = LoadNpy(prefix + "_x");
    const Npy w = LoadNpy(prefix + "_w");
    const Npy eps = LoadNpy(prefix + "_eps");
    const Npy golden = LoadNpy(prefix + "_y");
    ASSERT_EQ(x.ElementCount(), n) << prefix;
    ASSERT_EQ(w.ElementCount(), n) << prefix;
    ASSERT_EQ(golden.ElementCount(), n) << prefix;
    std::vector<float> y(static_cast<size_t>(n), 0.0f);
    ref->rmsnorm(x.data.data(), w.data.data(), y.data(), n, eps.data[0]);
    for (int i = 0; i < n; ++i) {
      ExpectClose(y[i], golden.data[i], AbsoluteScale(golden.data[i]),
                  prefix + " element " + std::to_string(i));
    }
  }
}

TEST(RmsNorm, EpsAndF32Accumulation) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->rmsnorm, nullptr);

  const Npy large_x = LoadNpy("rmsnorm_large_n64_x");
  const Npy large_w = LoadNpy("rmsnorm_large_n64_w");
  const Npy large_eps = LoadNpy("rmsnorm_large_n64_eps");
  const Npy large_golden = LoadNpy("rmsnorm_large_n64_y");
  ASSERT_GE(std::fabs(large_x.data[0]), 9.9e3f);
  std::vector<float> large_out(large_x.data.size(), 0.0f);
  ref->rmsnorm(large_x.data.data(), large_w.data.data(), large_out.data(),
               static_cast<int>(large_x.data.size()), large_eps.data[0]);
  for (size_t i = 0; i < large_out.size(); ++i) {
    ASSERT_TRUE(std::isfinite(large_out[i])) << "large input produced a non-finite value";
    ExpectClose(large_out[i], large_golden.data[i], AbsoluteScale(large_golden.data[i]),
                "magnitude-1e4 element " + std::to_string(i));
  }

  const Npy zero_x = LoadNpy("rmsnorm_zero_n37_x");
  const Npy zero_w = LoadNpy("rmsnorm_zero_n37_w");
  const Npy zero_eps = LoadNpy("rmsnorm_zero_n37_eps");
  const Npy zero_golden = LoadNpy("rmsnorm_zero_n37_y");
  std::vector<float> zero_out(zero_x.data.size(), 1.0f);
  ref->rmsnorm(zero_x.data.data(), zero_w.data.data(), zero_out.data(),
               static_cast<int>(zero_x.data.size()), zero_eps.data[0]);
  for (size_t i = 0; i < zero_out.size(); ++i) {
    EXPECT_EQ(zero_out[i], 0.0f) << "all-zero input must produce exact zeros";
    EXPECT_EQ(zero_golden.data[i], 0.0f);
    EXPECT_TRUE(std::isfinite(zero_out[i])) << "eps must keep the all-zero scale finite";
  }
}

TEST(Rope, RotateHalfNotInterleaved) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->rope, nullptr);

  for (const int pos : {0, 1, 17, 4095}) {
    const std::string prefix = "rope_pos" + std::to_string(pos);
    const Npy input = LoadNpy(prefix + "_in");
    const Npy cos = LoadNpy(prefix + "_cos");
    const Npy sin = LoadNpy(prefix + "_sin");
    const Npy golden = LoadNpy(prefix + "_out");
    const int n_heads = 2;
    const int head_dim = 64;
    ASSERT_EQ(input.ElementCount(), n_heads * head_dim) << prefix;
    ASSERT_EQ(cos.ElementCount(), head_dim / 2) << prefix;
    ASSERT_EQ(sin.ElementCount(), head_dim / 2) << prefix;

    std::vector<float> out = input.data;
    ref->rope(out.data(), n_heads, head_dim, pos, cos.data.data(), sin.data.data());
    for (int h = 0; h < n_heads; ++h) {
      for (int i = 0; i < head_dim; ++i) {
        const int64_t index = static_cast<int64_t>(h) * head_dim + i;
        const int64_t pair =
            static_cast<int64_t>(h) * head_dim + (i < head_dim / 2 ? i : i - head_dim / 2);
        const double scale = std::fabs(static_cast<double>(input.data[index])) +
                             std::fabs(static_cast<double>(input.data[pair]));
        ExpectClose(out[index], golden.data[index], scale,
                    prefix + " head " + std::to_string(h) + " dim " + std::to_string(i));
      }
    }

    // llama2.c-style interleaved pairing (dim i with i + 1) must not match the
    // rotate_half golden. At pos 0 cos=1 and sin=0, so only nonzero positions
    // can distinguish the two conventions.
    std::vector<float> interleaved = input.data;
    for (int h = 0; h < n_heads; ++h) {
      float* head = interleaved.data() + static_cast<int64_t>(h) * head_dim;
      for (int i = 0; i < head_dim / 2; ++i) {
        const float v0 = head[2 * i];
        const float v1 = head[2 * i + 1];
        head[2 * i] = v0 * cos.data[i] - v1 * sin.data[i];
        head[2 * i + 1] = v1 * cos.data[i] + v0 * sin.data[i];
      }
    }
    bool interleaved_matches = true;
    for (size_t i = 0; i < interleaved.size(); ++i) {
      if (!WithinTolerance(interleaved[i], golden.data[i], AbsoluteScale(golden.data[i]))) {
        interleaved_matches = false;
      }
    }
    if (pos == 0) {
      EXPECT_TRUE(interleaved_matches) << "pos 0 has sin=0 and cannot distinguish conventions";
    } else {
      EXPECT_FALSE(interleaved_matches) << "interleaved pairing must fail the rotate_half golden";
    }
  }
}

TEST(Softmax, MatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->softmax, nullptr);

  for (const auto& [prefix, n] : std::vector<std::pair<std::string, int>>{
           {"softmax_normal_n37", 37}, {"softmax_large_n64", 64}, {"softmax_uniform_n16", 16}}) {
    const Npy x = LoadNpy(prefix + "_x");
    const Npy golden = LoadNpy(prefix + "_y");
    ASSERT_EQ(x.ElementCount(), n) << prefix;
    std::vector<float> out = x.data;
    ref->softmax(out.data(), n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      EXPECT_TRUE(std::isfinite(out[i])) << prefix;
      ExpectClose(out[i], golden.data[i], AbsoluteScale(golden.data[i]),
                  prefix + " element " + std::to_string(i));
      sum += out[i];
    }
    EXPECT_NEAR(sum, 1.0, 1e-6) << prefix;
  }
}

TEST(Softmax, StableForLargeInputs) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->softmax, nullptr);

  const Npy x = LoadNpy("softmax_large_n64_x");
  const Npy golden = LoadNpy("softmax_large_n64_y");
  const int n = static_cast<int>(x.data.size());
  ASSERT_EQ(n, 64);
  ASSERT_GE(std::fabs(x.data[0]), 9.9e3f);
  std::vector<float> out = x.data;
  ref->softmax(out.data(), n);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    ASSERT_TRUE(std::isfinite(out[i])) << "stable softmax must not overflow";
    ExpectClose(out[i], golden.data[i], AbsoluteScale(golden.data[i]), "large input element");
    sum += out[i];
  }
  EXPECT_NEAR(sum, 1.0, 1e-6);

  // A softmax that exponentiates without subtracting the maximum overflows to
  // inf/inf = NaN on this input; the golden and the ref implementation do not.
  std::vector<double> naive(x.data.begin(), x.data.end());
  double naive_sum = 0.0;
  for (double& value : naive) {
    value = std::exp(value);
    naive_sum += value;
  }
  bool naive_is_finite = std::isfinite(naive_sum);
  for (const double value : naive) {
    naive_is_finite = naive_is_finite && std::isfinite(value / naive_sum);
  }
  EXPECT_FALSE(naive_is_finite) << "the large-magnitude case must defeat a naive softmax";
}

TEST(RefKernels, SiluMulMatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->silu_mul, nullptr);

  for (const auto& [prefix, n] : std::vector<std::pair<std::string, int>>{
           {"silu_normal_n37", 37}, {"silu_sat_n100", 100}, {"silu_single_n1", 1}}) {
    const Npy gate = LoadNpy(prefix + "_gate");
    const Npy up = LoadNpy(prefix + "_up");
    const Npy golden = LoadNpy(prefix + "_out");
    ASSERT_EQ(gate.ElementCount(), n) << prefix;
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    ref->silu_mul(gate.data.data(), up.data.data(), out.data(), n);
    for (int i = 0; i < n; ++i) {
      ExpectClose(out[i], golden.data[i], AbsoluteScale(golden.data[i]),
                  prefix + " element " + std::to_string(i));
    }
  }
}

TEST(RefKernels, DotMatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->dot, nullptr);

  for (const int n : {1, 37, 100}) {
    const std::string prefix = "dot_n" + std::to_string(n);
    const Npy a = LoadNpy(prefix + "_a");
    const Npy b = LoadNpy(prefix + "_b");
    const Npy golden = LoadNpy(prefix + "_y");
    ASSERT_EQ(a.ElementCount(), n) << prefix;
    ASSERT_EQ(golden.ElementCount(), 1) << prefix;
    const float value = ref->dot(a.data.data(), b.data.data(), n);
    ExpectClose(value, golden.data[0], DotProductScale(a.data.data(), b.data.data(), n), prefix);
  }
}

TEST(RefKernels, AxpyMatchesNumpy) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);
  ASSERT_NE(ref->axpy, nullptr);

  for (const int n : {0, 37, 100}) {
    const std::string prefix = "axpy_n" + std::to_string(n);
    const Npy alpha = LoadNpy(prefix + "_a");
    const Npy x = LoadNpy(prefix + "_x");
    const Npy y0 = LoadNpy(prefix + "_y0");
    const Npy golden = LoadNpy(prefix + "_y");
    ASSERT_EQ(x.ElementCount(), n) << prefix;
    std::vector<float> y = y0.data;
    ref->axpy(alpha.data[0], x.data.data(), y.data(), n);
    for (int i = 0; i < n; ++i) {
      const double scale = std::fabs(static_cast<double>(y0.data[i])) +
                           std::fabs(static_cast<double>(alpha.data[0]) * x.data[i]);
      ExpectClose(y[i], golden.data[i], scale, prefix + " element " + std::to_string(i));
    }
  }
}

TEST(RefKernels, DeterministicAcrossThreadCounts) {
  const uinfer::KernelTable* ref = uinfer::kernels_for(uinfer::Backend::Ref);
  ASSERT_NE(ref, nullptr);

  const Npy w = LoadNpy("gemv_m33_k100_w");
  const Npy x = LoadNpy("gemv_m33_k100_x");
  const Npy bias = LoadNpy("gemv_m33_k100_bias");
  const Npy q = LoadNpy("q8gemv_m33_k100_q");
  const Npy q_scale = LoadNpy("q8gemv_m33_k100_scale");
  const Q8Fixture q8 = MakeQ8(q, q_scale);
  const uinfer::QMatrix8 matrix = q8.view();

  const Npy gx = LoadNpy("gemm_n3_m17_k64_x");
  const Npy gw = LoadNpy("gemm_n3_m17_k64_w");
  const Npy gbias = LoadNpy("gemm_n3_m17_k64_bias");
  const Npy gq = LoadNpy("q8gemm_n3_m17_k64_q");
  const Npy gq_scale = LoadNpy("q8gemm_n3_m17_k64_scale");
  const Q8Fixture gq8 = MakeQ8(gq, gq_scale);
  const uinfer::QMatrix8 gmatrix = gq8.view();

  std::vector<float> reference_gemv(33, 0.0f);
  std::vector<float> reference_gemm(3 * 17, 0.0f);
  std::vector<float> reference_q8gemv(33, 0.0f);
  std::vector<float> reference_q8gemm(3 * 17, 0.0f);

  {
    uinfer::ThreadPool pool(1);
    ref->gemv_f32(w.data.data(), x.data.data(), bias.data.data(), reference_gemv.data(), 33, 100,
                  pool);
    ref->gemm_f32(gx.data.data(), gw.data.data(), gbias.data.data(), reference_gemm.data(), 3, 17,
                  64, pool);
    ref->gemv_q8(matrix, x.data.data(), bias.data.data(), reference_q8gemv.data(), pool);
    ref->gemm_q8(gx.data.data(), gmatrix, gbias.data.data(), reference_q8gemm.data(), 3, pool);
  }

  for (const int threads : {2, 4}) {
    uinfer::ThreadPool pool(threads);
    std::vector<float> gemv(33, 0.0f);
    std::vector<float> gemm(3 * 17, 0.0f);
    std::vector<float> q8gemv(33, 0.0f);
    std::vector<float> q8gemm(3 * 17, 0.0f);
    ref->gemv_f32(w.data.data(), x.data.data(), bias.data.data(), gemv.data(), 33, 100, pool);
    ref->gemm_f32(gx.data.data(), gw.data.data(), gbias.data.data(), gemm.data(), 3, 17, 64, pool);
    ref->gemv_q8(matrix, x.data.data(), bias.data.data(), q8gemv.data(), pool);
    ref->gemm_q8(gx.data.data(), gmatrix, gbias.data.data(), q8gemm.data(), 3, pool);
    EXPECT_EQ(std::memcmp(gemv.data(), reference_gemv.data(), gemv.size() * sizeof(float)), 0)
        << "gemv_f32 differs with " << threads << " threads";
    EXPECT_EQ(std::memcmp(gemm.data(), reference_gemm.data(), gemm.size() * sizeof(float)), 0)
        << "gemm_f32 differs with " << threads << " threads";
    EXPECT_EQ(std::memcmp(q8gemv.data(), reference_q8gemv.data(), q8gemv.size() * sizeof(float)), 0)
        << "gemv_q8 differs with " << threads << " threads";
    EXPECT_EQ(std::memcmp(q8gemm.data(), reference_q8gemm.data(), q8gemm.size() * sizeof(float)), 0)
        << "gemm_q8 differs with " << threads << " threads";
  }
}
