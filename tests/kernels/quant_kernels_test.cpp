// Tests shared by every compiled backend for the kernels that work on int8
// activations, grouped int8, bf16 and int4 weights (quantize_act_q8 to
// rmsnorm_quant_q8 in KernelTable). A backend is compared with `ref` within the
// documented tolerance; `ref` itself is compared with sums computed here in
// double. An entry a backend does not have yet is skipped by name.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/cpu_info.h>
#include <uinfer/error.h>
#include <uinfer/kernels.h>
#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

#include "../../src/kernels/backends.h"
#include "../thresholds.h"

namespace {

using uinfer::KernelTable;
using uinfer::ThreadPool;
using uinfer::thresholds::BF16_KERNEL_REL_TOL;
using uinfer::thresholds::INT8_KERNEL_REL_TOL;
using uinfer::thresholds::KERNEL_REL_TOL;

// ---------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------

struct BackendCase {
  const char* name;
  const KernelTable& (*table)();
  bool supported;  // Whether this CPU can run the backend's instructions.
};

// Names the backend in failure messages instead of printing raw bytes.
void PrintTo(const BackendCase& backend, std::ostream* out) { *out << backend.name; }

std::vector<BackendCase> CompiledBackends() {
  std::vector<BackendCase> backends{{"ref", &uinfer::ref_kernels, true}};
#if UINFER_HAVE_NEON
  backends.push_back({"neon", &uinfer::neon_kernels, true});
#endif
#if UINFER_HAVE_ACCELERATE
  backends.push_back({"accelerate", &uinfer::accelerate_kernels, true});
#endif
#if UINFER_HAVE_AVX2
  backends.push_back(
      {"avx2", &uinfer::avx2_kernels, uinfer::CpuInfo::get().avx2 && uinfer::CpuInfo::get().fma});
#endif
#if UINFER_HAVE_SME
  backends.push_back({"sme", &uinfer::sme_kernels, uinfer::CpuInfo::get().sme});
#endif
  return backends;
}

class QuantKernels : public testing::TestWithParam<BackendCase> {
 protected:
  void SetUp() override {
    if (!GetParam().supported) {
      GTEST_SKIP() << "this CPU cannot run the " << GetParam().name << " backend";
    }
  }

  const KernelTable& table() const { return GetParam().table(); }
  static const KernelTable& ref() { return uinfer::ref_kernels(); }
  bool is_ref() const { return &table() == &ref(); }

  ThreadPool pool_one_{1};
  ThreadPool pool_four_{4};
};

// Ends the test when the backend does not have `entry`: a skip, except that
// `ref` must have every entry.
#define REQUIRE_ENTRY(entry)                                              \
  do {                                                                    \
    if (table().entry == nullptr && !is_ref()) {                          \
      GTEST_SKIP() << #entry " is null for backend " << table().name;     \
    }                                                                     \
    ASSERT_NE(ref().entry, nullptr) << #entry " is null for backend ref"; \
  } while (false)

// ---------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------

// SplitMix64. The standard distributions differ between libraries and are slow
// in debug builds; the largest matrices here have more than 4 million elements.
class Random {
 public:
  explicit Random(uint64_t seed) : state_(seed) {}

  uint64_t Next() {
    state_ += 0x9E3779B97F4A7C15ull;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  // Uniform in [low, high], both included.
  int Int(int low, int high) {
    return low + static_cast<int>(Next() % static_cast<uint64_t>(high - low + 1));
  }

  // Uniform in [low, high).
  float Float(float low, float high) {
    return low + (high - low) * (static_cast<float>(Next() >> 40) * 0x1p-24f);
  }

  // Positive, with a uniform exponent: from 2^low up to 2^(high + 1).
  float Spread(int low, int high) { return std::ldexp(Float(1.0f, 2.0f), Int(low, high)); }

  std::vector<float> Floats(size_t n, float low, float high) {
    std::vector<float> values(n);
    for (float& value : values) {
      value = Float(low, high);
    }
    return values;
  }

  // Codes in [-127, 127], never -128.
  std::vector<int8_t> Codes(size_t n) {
    std::vector<int8_t> codes(n);
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; ++i) {
      bytes = i % 8 == 0 ? Next() : bytes >> 8;
      const int code = static_cast<int>(bytes & 0xFF) - 128;
      codes[i] = static_cast<int8_t>(std::max(code, -127));
    }
    return codes;
  }

 private:
  uint64_t state_;
};

size_t Count(int a, int b) { return static_cast<size_t>(a) * static_cast<size_t>(b); }

// Decoded here and not with f16_to_f32, so that a mistake there would show.
double F16Value(uint16_t bits) {
  const int exponent = bits >> 10;
  const int fraction = bits & 0x3FF;
  return exponent == 0 ? std::ldexp(fraction, -24) : std::ldexp(1024 + fraction, exponent - 25);
}

float Bf16Value(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

// An output buffer with guard values on both sides.
template <class T>
class Guarded {
 public:
  Guarded(size_t n, T fill) : n_(n), fill_(fill), cells_(n + 2 * kGuard, fill) {}

  T* data() { return cells_.data() + kGuard; }
  std::vector<T> values() const {
    return std::vector<T>(cells_.begin() + kGuard, cells_.end() - kGuard);
  }

  void ExpectGuardsIntact() const {
    const auto is_fill = [this](T cell) { return cell == fill_; };
    EXPECT_TRUE(std::all_of(cells_.begin(), cells_.begin() + kGuard, is_fill))
        << "wrote before the output";
    EXPECT_TRUE(std::all_of(cells_.end() - kGuard, cells_.end(), is_fill))
        << "wrote past the end of the output";
  }

  void ExpectUntouched() const {
    EXPECT_TRUE(std::all_of(cells_.begin(), cells_.end(), [this](T cell) { return cell == fill_; }))
        << "wrote although there is nothing to compute";
  }

 private:
  static constexpr std::ptrdiff_t kGuard = 64;
  size_t n_;
  T fill_;
  std::vector<T> cells_;
};

constexpr float kFill = -12345.678f;

// ---------------------------------------------------------------------------
// Weight formats. Each one says how to make a matrix and activations, what
// their exact values are, and which two entries work on them.
// ---------------------------------------------------------------------------

struct FloatInput {
  std::vector<float> values;
  int cols = 0;

  static FloatInput Dense(int n, int cols, Random& random) {
    return {random.Floats(Count(n, cols), -2.0f, 2.0f), cols};
  }

  // Row i is zero except for column i: gemm then returns single weights.
  static FloatInput Unit(int cols) {
    FloatInput x{std::vector<float>(Count(cols, cols), 0.0f), cols};
    for (int j = 0; j < cols; ++j) {
      x.values[Count(j, cols) + static_cast<size_t>(j)] = 64.0f;
    }
    return x;
  }

  void KeepColumn(size_t index, bool keep) { values[index] = keep ? values[index] : 0.0f; }
  size_t size() const { return values.size(); }
  double at(size_t index) const { return values[index]; }
  const float* row(int i) const { return values.data() + Count(i, cols); }
};

struct CodeInput {
  std::vector<int8_t> codes;
  std::vector<float> scales;
  int cols = 0;

  static CodeInput Dense(int n, int cols, Random& random) {
    CodeInput x{random.Codes(Count(n, cols)), {}, cols};
    for (int i = 0; i < n; ++i) {
      x.scales.push_back(random.Spread(-9, -3));  // One scale per row, far apart.
    }
    return x;
  }

  static CodeInput Unit(int cols) {
    CodeInput x{std::vector<int8_t>(Count(cols, cols), 0), {}, cols};
    for (int j = 0; j < cols; ++j) {
      x.codes[Count(j, cols) + static_cast<size_t>(j)] = static_cast<int8_t>(j % 2 ? -127 : 127);
      x.scales.push_back(0.25f + 0.01f * static_cast<float>(j));
    }
    return x;
  }

  void KeepColumn(size_t index, bool keep) {
    codes[index] = keep ? codes[index] : static_cast<int8_t>(0);
  }
  size_t size() const { return codes.size(); }
  double at(size_t index) const {
    return static_cast<double>(codes[index]) * scales[index / static_cast<size_t>(cols)];
  }
  const int8_t* row(int i) const { return codes.data() + Count(i, cols); }
};

struct Q8Data {
  std::vector<int8_t> q;
  std::vector<float> scale;
  int rows = 0;
  int cols = 0;
  int group = 0;

  uinfer::QMatrix8 view() const { return {q.data(), scale.data(), rows, cols, group}; }

  double at(size_t index) const {
    return static_cast<double>(q[index]) * scale[index / static_cast<size_t>(group ? group : cols)];
  }
};

Q8Data MakeQ8(int rows, int cols, int group, Random& random) {
  Q8Data w{random.Codes(Count(rows, cols)), {}, rows, cols, group};
  w.scale.resize(Count(rows, group ? cols / group : 1));
  for (float& scale : w.scale) {
    scale = random.Spread(-9, 1);
  }
  return w;
}

struct Q8Dot {
  using View = uinfer::QMatrix8;
  using Matrix = Q8Data;
  using Input = CodeInput;
  static constexpr double kTolerance = INT8_KERNEL_REL_TOL;

  static Matrix Make(int rows, int cols, int, Random& random) {
    return MakeQ8(rows, cols, 0, random);
  }
  static bool HasGemv(const KernelTable& t) { return t.gemv_q8_dot != nullptr; }
  static void Gemv(const KernelTable& t, const View& w, const Input& x, int i, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemv_q8_dot(w, x.row(i), x.scales[static_cast<size_t>(i)], bias, y, pool);
  }
  static void Gemm(const KernelTable& t, const View& w, const Input& x, int n, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemm_q8_dot(x.codes.data(), x.scales.data(), w, bias, y, n, pool);
  }
};

struct Q8Grouped {
  using View = uinfer::QMatrix8;
  using Matrix = Q8Data;
  using Input = FloatInput;
  static constexpr double kTolerance = INT8_KERNEL_REL_TOL;

  static Matrix Make(int rows, int cols, int group, Random& random) {
    return MakeQ8(rows, cols, group, random);
  }
  static bool HasGemv(const KernelTable& t) { return t.gemv_q8g != nullptr; }
  static void Gemv(const KernelTable& t, const View& w, const Input& x, int i, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemv_q8g(w, x.row(i), bias, y, pool);
  }
  static void Gemm(const KernelTable& t, const View& w, const Input& x, int n, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemm_q8g(x.values.data(), w, bias, y, n, pool);
  }
};

struct Bf16 {
  using View = uinfer::QMatrixBF16;
  using Input = FloatInput;
  static constexpr double kTolerance = BF16_KERNEL_REL_TOL;

  struct Matrix {
    std::vector<uint16_t> w;
    int rows = 0;
    int cols = 0;

    View view() const { return {w.data(), rows, cols}; }
    double at(size_t index) const { return Bf16Value(w[index]); }
  };

  static Matrix Make(int rows, int cols, int, Random& random) {
    Matrix m{std::vector<uint16_t>(Count(rows, cols)), rows, cols};
    for (uint16_t& bits : m.w) {
      // Either sign, magnitudes from 2^-4 to 2^6, any fraction.
      const uint64_t draw = random.Next();
      const uint64_t magnitude = (123u << 7) + (draw >> 8) % (10u << 7);
      bits = static_cast<uint16_t>((draw & 1) << 15 | magnitude);
    }
    return m;
  }
  static bool HasGemv(const KernelTable& t) { return t.gemv_bf16 != nullptr; }
  static void Gemv(const KernelTable& t, const View& w, const Input& x, int i, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemv_bf16(w, x.row(i), bias, y, pool);
  }
  static void Gemm(const KernelTable& t, const View& w, const Input& x, int n, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemm_bf16(x.values.data(), w, bias, y, n, pool);
  }
};

struct Q4 {
  using View = uinfer::QMatrix4;
  using Input = FloatInput;
  static constexpr double kTolerance = KERNEL_REL_TOL;

  struct Matrix {
    std::vector<uint8_t> q;
    std::vector<uint16_t> scale;
    int rows = 0;
    int cols = 0;
    int group = 0;

    View view() const { return {q.data(), scale.data(), rows, cols, group}; }
    double at(size_t index) const {
      // cols is even, so the parity of the index is the parity of the column.
      const int stored = index % 2 == 0 ? q[index / 2] % 16 : q[index / 2] / 16;
      return (stored - 8) * F16Value(scale[index / static_cast<size_t>(group)]);
    }
  };

  static Matrix Make(int rows, int cols, int group, Random& random) {
    Matrix m{std::vector<uint8_t>(Count(rows, cols / 2)),
             std::vector<uint16_t>(Count(rows, cols / group)), rows, cols, group};
    for (uint8_t& byte : m.q) {
      byte = static_cast<uint8_t>(random.Next() >> 56);
    }
    for (uint16_t& bits : m.scale) {
      bits = static_cast<uint16_t>(random.Int(5 << 10, (17 << 10) - 1));  // 2^-10 to 2^2.
    }
    return m;
  }
  static bool HasGemv(const KernelTable& t) { return t.gemv_q4 != nullptr; }
  static void Gemv(const KernelTable& t, const View& w, const Input& x, int i, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemv_q4(w, x.row(i), bias, y, pool);
  }
  static void Gemm(const KernelTable& t, const View& w, const Input& x, int n, const float* bias,
                   float* y, ThreadPool& pool) {
    t.gemm_q4(x.values.data(), w, bias, y, n, pool);
  }
};

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

const float* BiasOrNull(const std::vector<float>& bias) {
  return bias.empty() ? nullptr : bias.data();
}

// Y[n, rows] in double, and sum_j |w_j * x_j| for the tolerance.
struct Sums {
  std::vector<double> values;
  std::vector<double> sizes;
};

template <class Format>
Sums ExactSums(const typename Format::Matrix& w, const typename Format::Input& x, int n,
               const std::vector<float>& bias) {
  const size_t rows = static_cast<size_t>(w.rows);
  const size_t cols = static_cast<size_t>(w.cols);
  std::vector<double> inputs(x.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    inputs[i] = x.at(i);
  }
  std::vector<double> weights(cols);
  Sums sums;
  sums.values.resize(Count(n, w.rows));
  sums.sizes.resize(Count(n, w.rows));
  for (size_t r = 0; r < rows; ++r) {
    for (size_t j = 0; j < cols; ++j) {
      weights[j] = w.at(r * cols + j);
    }
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
      const double* input = inputs.data() + i * cols;
      const double* weight = weights.data();
      double sum = 0.0;
      double size = 0.0;
      for (size_t j = 0; j < cols; ++j) {
        const double term = weight[j] * input[j];
        sum += term;
        size += std::abs(term);
      }
      sums.values[i * rows + r] = sum + (bias.empty() ? 0.0 : static_cast<double>(bias[r]));
      sums.sizes[i * rows + r] = size;
    }
  }
  return sums;
}

// |got - want| <= tolerance * max(1, size) for every element. Reports the first
// failure and how many there are, not one message for each of 151936 rows.
template <class Want>
void ExpectWithin(const std::vector<float>& got, const std::vector<Want>& want,
                  const std::vector<double>& sizes, double tolerance, int rows, const char* what) {
  ASSERT_EQ(got.size(), want.size());
  ASSERT_EQ(got.size(), sizes.size());
  size_t failures = 0;
  size_t first = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double difference = std::abs(static_cast<double>(got[i]) - static_cast<double>(want[i]));
    if (!(difference <= tolerance * std::max(1.0, sizes[i]))) {  // Also catches NaN.
      first = failures == 0 ? i : first;
      ++failures;
    }
  }
  if (failures > 0) {
    ADD_FAILURE() << what << ": " << failures << " of " << got.size()
                  << " elements are off, first token " << first / static_cast<size_t>(rows)
                  << " row " << first % static_cast<size_t>(rows) << ": got " << got[first]
                  << ", want " << want[first] << ", limit "
                  << tolerance * std::max(1.0, sizes[first]);
  }
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

struct Pools {
  ThreadPool& one;
  ThreadPool& four;
};

// Runs `call(table, y, pool)` with one and with four threads, checks the guards
// and that both results have the same bits, and compares with `ref` (or, for
// `ref`, with the sums in double).
template <class Call>
std::vector<float> RunAndCompare(const KernelTable& table, const Sums& exact, double tolerance,
                                 int rows, Pools pools, const Call& call) {
  Guarded<float> one(exact.values.size(), kFill);
  Guarded<float> four(exact.values.size(), kFill);
  call(table, one.data(), pools.one);
  call(table, four.data(), pools.four);
  one.ExpectGuardsIntact();
  four.ExpectGuardsIntact();
  const std::vector<float> got = one.values();
  EXPECT_TRUE(SameBits(got, four.values())) << "the result depends on the number of threads";

  const KernelTable& ref = uinfer::ref_kernels();
  if (&table == &ref) {
    // The documented steps are f32, and no format makes ref round its
    // activations, so ref gets the f32 limit even where others get more.
    ExpectWithin(got, exact.values, exact.sizes, std::min(tolerance, KERNEL_REL_TOL), rows,
                 "against the sums in double");
  } else {
    std::vector<float> want(exact.values.size(), kFill);
    call(ref, want.data(), pools.one);
    ExpectWithin(got, want, exact.sizes, tolerance, rows, "against ref");
  }
  return got;
}

template <class Format>
void CheckGemv(const KernelTable& table, const typename Format::Matrix& w,
               const typename Format::Input& x, const std::vector<float>& bias, Pools pools) {
  const Sums exact = ExactSums<Format>(w, x, 1, bias);
  RunAndCompare(table, exact, Format::kTolerance, w.rows, pools,
                [&](const KernelTable& t, float* y, ThreadPool& pool) {
                  Format::Gemv(t, w.view(), x, 0, BiasOrNull(bias), y, pool);
                });
}

template <class Format>
void CheckGemm(const KernelTable& table, const typename Format::Matrix& w,
               const typename Format::Input& x, int n, const std::vector<float>& bias,
               Pools pools) {
  const Sums exact = ExactSums<Format>(w, x, n, bias);
  const std::vector<float> got =
      RunAndCompare(table, exact, Format::kTolerance, w.rows, pools,
                    [&](const KernelTable& t, float* y, ThreadPool& pool) {
                      Format::Gemm(t, w.view(), x, n, BiasOrNull(bias), y, pool);
                    });

  // Token i of a matrix product is the matrix-vector product of that token.
  if (Format::HasGemv(table)) {
    std::vector<float> rows(got.size(), kFill);
    for (int i = 0; i < n; ++i) {
      Format::Gemv(table, w.view(), x, i, BiasOrNull(bias), rows.data() + Count(i, w.rows),
                   pools.one);
    }
    ExpectWithin(got, rows, exact.sizes, Format::kTolerance, w.rows, "against gemv of each token");
  }
}

struct Shape {
  int rows;
  int cols;
  int group = 0;
};

std::string Describe(const Shape& shape, int n) {
  return "N=" + std::to_string(n) + " rows=" + std::to_string(shape.rows) +
         " cols=" + std::to_string(shape.cols) + " group=" + std::to_string(shape.group);
}

// Leaves about 6 columns per token nonzero, always including the last one. The
// limit is relative to the size of the sum, so with 1 % (bf16) one lost term out
// of a thousand would go unnoticed; one out of 6 does not.
template <class Input>
void MakeSparse(Input& x, Random& random) {
  const size_t cols = static_cast<size_t>(x.cols);
  for (size_t index = 0; index < x.size(); ++index) {
    x.KeepColumn(index, index % cols == cols - 1 || random.Next() % cols < 5);
  }
}

// Every shape with a bias, all but the largest ones also without, and the ones
// with many columns again with a sparse input when the tolerance is wide.
template <class Format>
void CheckShape(const KernelTable& table, const Shape& shape, int n, bool gemm, Pools pools) {
  SCOPED_TRACE(Describe(shape, n));
  Random random(1000003ull * static_cast<uint64_t>(shape.rows) +
                1009ull * static_cast<uint64_t>(shape.cols) +
                17ull * static_cast<uint64_t>(shape.group) + static_cast<uint64_t>(n));
  const typename Format::Matrix w = Format::Make(shape.rows, shape.cols, shape.group, random);
  typename Format::Input x = Format::Input::Dense(n, shape.cols, random);
  const std::vector<float> bias = random.Floats(static_cast<size_t>(shape.rows), -4.0f, 4.0f);
  const auto check = [&](const std::vector<float>& b) {
    if (gemm) {
      CheckGemm<Format>(table, w, x, n, b, pools);
    } else {
      CheckGemv<Format>(table, w, x, b, pools);
    }
  };
  check(bias);
  if (Count(shape.rows, shape.cols) <= 1000000) {
    SCOPED_TRACE("no bias");
    check({});
  }
  if (shape.cols > 64 && Format::kTolerance > 1e-3) {
    SCOPED_TRACE("sparse input");
    MakeSparse(x, random);
    check(bias);
  }
}

// Row and column counts around the block sizes of the backends, then the sizes
// of the 0.5B model. Row counts are odd where a kernel could pair rows up.
const std::vector<Shape>& UngroupedShapes() {
  static const std::vector<Shape> shapes = {
      {1, 1},      {1, 33},     {7, 1},       {2, 3},     {3, 15},
      {5, 16},     {17, 17},    {33, 31},     {13, 100},  {896, 896},
      {4864, 896}, {896, 4864}, {151936, 32}, {13, 2049}, {5, 4871},
  };
  return shapes;
}

const std::vector<Shape>& GroupedShapes() {
  static const std::vector<Shape> shapes = {
      {1, 32, 32},      {2, 64, 32},    {17, 96, 32},    {35, 160, 32},    {1, 64, 64},
      {3, 64, 64},      {33, 192, 64},  {1, 128, 128},   {5, 128, 128},    {19, 384, 128},
      {896, 896, 32},   {896, 896, 64}, {896, 896, 128}, {4864, 896, 128}, {896, 4864, 64},
      {151936, 32, 32}, {13, 2080, 32}, {5, 4928, 64},   {13, 2176, 128},
  };
  return shapes;
}

template <class Format>
void CheckGemvShapes(const KernelTable& table, const std::vector<Shape>& shapes, Pools pools) {
  for (const Shape& shape : shapes) {
    CheckShape<Format>(table, shape, 1, /*gemm=*/false, pools);
  }
}

template <class Format>
void CheckGemmShapes(const KernelTable& table, const std::vector<Shape>& shapes, Pools pools) {
  for (const Shape& shape : shapes) {
    if (shape.rows > 100000) {
      continue;  // The output layer is only ever a matrix-vector product here.
    }
    if (shape.rows <= 16 && shape.cols > 1000) {
      // Tiled kernels split wide rows into blocks of columns and many tokens
      // into tiles and blocks of tokens; only both together reach all of that.
      for (const int n : {3, 9, 40, 130}) {
        CheckShape<Format>(table, shape, n, /*gemm=*/true, pools);
      }
      continue;
    }
    if (Count(shape.rows, shape.cols) > 10000) {
      // Two tokens for the largest shapes keep the sanitizer builds short.
      const int n = Count(shape.rows, shape.cols) > 1000000 ? 2 : 3;
      CheckShape<Format>(table, shape, n, /*gemm=*/true, pools);
      continue;
    }
    for (const int n : {1, 3, 17, 40}) {
      CheckShape<Format>(table, shape, n, /*gemm=*/true, pools);
    }
  }
}

// Reads the weights back one at a time: with a unit vector as input there is no
// other term that could hide a wrong weight, scale, sign or position.
template <class Format>
void CheckEveryWeight(const KernelTable& table, const Shape& shape, bool gemm, Pools pools) {
  SCOPED_TRACE(Describe(shape, shape.cols));
  Random random(77u + static_cast<uint64_t>(shape.cols + shape.group));
  const typename Format::Matrix w = Format::Make(shape.rows, shape.cols, shape.group, random);
  const typename Format::Input x = Format::Input::Unit(shape.cols);
  const std::vector<float> bias = random.Floats(static_cast<size_t>(shape.rows), -4.0f, 4.0f);
  const Sums exact = ExactSums<Format>(w, x, shape.cols, bias);
  RunAndCompare(table, exact, Format::kTolerance, shape.rows, pools,
                [&](const KernelTable& t, float* y, ThreadPool& pool) {
                  if (gemm) {
                    Format::Gemm(t, w.view(), x, shape.cols, bias.data(), y, pool);
                    return;
                  }
                  for (int j = 0; j < shape.cols; ++j) {
                    Format::Gemv(t, w.view(), x, j, bias.data(), y + Count(j, shape.rows), pool);
                  }
                });
}

template <class Format>
void CheckNothingToCompute(const KernelTable& table, int group, bool gemm, ThreadPool& pool) {
  Random random(5);
  constexpr int kRows = 5;
  constexpr int kCols = 128;
  constexpr int kN = 3;
  const typename Format::Matrix w = Format::Make(kRows, kCols, group, random);
  const typename Format::Input x = Format::Input::Dense(kN, kCols, random);
  const std::vector<float> bias = random.Floats(kRows, 1.0f, 2.0f);
  typename Format::View no_rows = w.view();
  no_rows.rows = 0;

  for (const float* b : {bias.data(), static_cast<const float*>(nullptr)}) {
    Guarded<float> y(Count(kN, kRows), kFill);
    if (gemm) {
      Format::Gemm(table, no_rows, x, kN, b, y.data(), pool);
      Format::Gemm(table, w.view(), x, 0, b, y.data(), pool);
    } else {
      Format::Gemv(table, no_rows, x, 0, b, y.data(), pool);
    }
    y.ExpectUntouched();
  }
}

// An invalid matrix is an Error, also when there is nothing to compute. `w` and
// `x` own more than any of the rejected views could reach, so a kernel that
// forgets a check fails the test and not the process.
template <class Format>
void ExpectRejected(const KernelTable& table, const typename Format::View& view,
                    const typename Format::Input& x, bool gemm, ThreadPool& pool) {
  std::vector<float> y(static_cast<size_t>(view.rows));
  for (const int rows : {view.rows, 0}) {
    typename Format::View w = view;
    w.rows = rows;
    SCOPED_TRACE("group=" + std::to_string(w.group) + " cols=" + std::to_string(w.cols) +
                 " rows=" + std::to_string(rows));
    if (gemm) {
      for (const int n : {1, 0}) {
        EXPECT_THROW(Format::Gemm(table, w, x, n, nullptr, y.data(), pool), uinfer::Error)
            << "N=" << n;
      }
    } else {
      EXPECT_THROW(Format::Gemv(table, w, x, 0, nullptr, y.data(), pool), uinfer::Error);
    }
  }
}

template <class Format>
void CheckGroupErrors(const KernelTable& table, bool gemm, ThreadPool& pool) {
  // 768 is a multiple of every group tried here, so only the group is wrong.
  constexpr int kCols = 768;
  Random random(6);
  typename Format::Matrix w = Format::Make(2, kCols, 32, random);
  w.scale.resize(Count(2, kCols), w.scale[0]);
  const typename Format::Input x = Format::Input::Dense(1, kCols, random);
  for (const int group : {0, 1, 8, 16, 48, 96, 256, 768, -32}) {
    typename Format::View view = w.view();
    view.group = group;
    ExpectRejected<Format>(table, view, x, gemm, pool);
  }
  // Valid groups that do not divide the number of columns.
  for (const Shape& shape : {Shape{2, 34, 32}, Shape{2, 16, 32}, Shape{2, 96, 64}, Shape{2, 32, 64},
                             Shape{2, 192, 128}, Shape{2, 64, 128}}) {
    typename Format::View view = w.view();
    view.cols = shape.cols;
    view.group = shape.group;
    ExpectRejected<Format>(table, view, x, gemm, pool);
  }
}

// ---------------------------------------------------------------------------
// quantize_act_q8
// ---------------------------------------------------------------------------

struct Quantized {
  std::vector<int8_t> q;
  float scale = 0.0f;
};

// The documented steps, written without a rounding function.
Quantized QuantizeAct(const std::vector<float>& x) {
  Quantized result;
  float largest = 0.0f;
  for (const float value : x) {
    largest = std::max(largest, std::abs(value));
  }
  result.scale = largest / 127.0f;
  for (const float value : x) {
    double code = 0.0;
    if (result.scale != 0.0f) {
      const float quotient = value / result.scale;
      code = std::floor(std::abs(static_cast<double>(quotient)) + 0.5);  // Exact in double.
      code = std::min(code, 127.0);
      code = value < 0.0f ? -code : code;
    }
    result.q.push_back(static_cast<int8_t>(code));
  }
  return result;
}

void ExpectSameCodes(const std::vector<int8_t>& got, const std::vector<int8_t>& want,
                     int allowed_difference, const std::vector<float>& x) {
  ASSERT_EQ(got.size(), want.size());
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_LE(std::abs(int{got[i]} - int{want[i]}), allowed_difference)
        << "element " << i << " of " << got.size() << ", x=" << x[i] << ": got " << int{got[i]}
        << ", want " << int{want[i]};
    ASSERT_GE(int{got[i]}, -127) << "element " << i;
  }
}

// Checks the codes and the bits of the scale against `ref` and against the
// steps above.
void CheckQuantizeAct(const KernelTable& table, const std::vector<float>& x) {
  const int n = static_cast<int>(x.size());
  Guarded<int8_t> q(x.size(), 99);
  Guarded<float> scale(1, kFill);
  table.quantize_act_q8(x.data(), n, q.data(), scale.data());
  q.ExpectGuardsIntact();
  scale.ExpectGuardsIntact();

  Quantized ref{std::vector<int8_t>(x.size() + 1, 99), kFill};
  uinfer::ref_kernels().quantize_act_q8(x.data(), n, ref.q.data(), &ref.scale);
  ref.q.pop_back();
  const Quantized steps = QuantizeAct(x);
  EXPECT_EQ(std::bit_cast<uint32_t>(*scale.data()), std::bit_cast<uint32_t>(ref.scale));
  EXPECT_EQ(std::bit_cast<uint32_t>(*scale.data()), std::bit_cast<uint32_t>(steps.scale));
  ExpectSameCodes(q.values(), ref.q, 0, x);
  ExpectSameCodes(q.values(), steps.q, 0, x);
}

TEST_P(QuantKernels, QuantizeActRandom) {
  REQUIRE_ENTRY(quantize_act_q8);
  Random random(101);
  for (const int n : {1,  2,  3,  4,  7,  8,  9,   15,  16,  17,  31,   32,  33,
                      47, 48, 49, 63, 64, 65, 100, 127, 129, 896, 4864, 4871}) {
    for (const float size : {1.0f, 1e-20f, 1e-3f, 37.5f, 1e30f}) {
      SCOPED_TRACE("n=" + std::to_string(n) + " size=" + std::to_string(size));
      CheckQuantizeAct(table(), random.Floats(static_cast<size_t>(n), -size, size));
    }
  }
}

TEST_P(QuantKernels, QuantizeActFindsTheLargestValueAnywhere) {
  REQUIRE_ENTRY(quantize_act_q8);
  Random random(102);
  for (const int n : {16, 67}) {
    for (size_t position = 0; position < static_cast<size_t>(n); ++position) {
      SCOPED_TRACE("n=" + std::to_string(n) + " position=" + std::to_string(position));
      std::vector<float> x = random.Floats(static_cast<size_t>(n), -1.0f, 1.0f);
      x[position] = position % 2 == 0 ? 300.0f : -300.0f;
      CheckQuantizeAct(table(), x);
    }
  }
}

TEST_P(QuantKernels, QuantizeActRoundsTiesAwayFromZero) {
  REQUIRE_ENTRY(quantize_act_q8);
  for (const float unit : {1.0f, 0x1p-20f, 0x1p60f}) {
    SCOPED_TRACE(unit);
    std::vector<float> x = {127.0f * unit};  // The scale is exactly `unit`.
    for (int code = 0; code < 127; ++code) {
      const float tie = (static_cast<float>(code) + 0.5f) * unit;
      for (const float value : {tie, std::nextafter(tie, 0.0f), std::nextafter(tie, 1e30f)}) {
        x.push_back(value);
        x.push_back(-value);
      }
    }
    CheckQuantizeAct(table(), x);

    std::vector<int8_t> q(x.size());
    float scale = 0.0f;
    table().quantize_act_q8(x.data(), static_cast<int>(x.size()), q.data(), &scale);
    EXPECT_EQ(scale, unit);
    EXPECT_EQ(int{q[1]}, 1) << "0.5 rounds away from zero";
    EXPECT_EQ(int{q[2]}, -1) << "-0.5 rounds away from zero";
    EXPECT_EQ(int{q[3]}, 0) << "the value below 0.5 rounds to zero";
    EXPECT_EQ(int{q[4]}, 0) << "the value above -0.5 rounds to zero";
  }
}

TEST_P(QuantKernels, QuantizeActDivides) {
  REQUIRE_ENTRY(quantize_act_q8);
  Random random(103);
  size_t sensitive = 0;
  for (int trial = 0; trial < 40; ++trial) {
    SCOPED_TRACE("trial " + std::to_string(trial));
    const float largest = random.Spread(-8, 8);
    const float unit = largest / 127.0f;
    std::vector<float> x;
    for (int code = 0; code < 126; ++code) {
      const float tie = (static_cast<float>(code) + 0.5f) * unit;
      const float sign = code % 2 == 0 ? 1.0f : -1.0f;
      x.push_back(sign * std::nextafter(tie, 0.0f));
      x.push_back(sign * tie);
      x.push_back(sign * std::nextafter(tie, largest));
    }
    x.push_back(-largest);
    CheckQuantizeAct(table(), x);

    // Make sure the inputs can tell a division from the forbidden shortcut.
    const std::vector<int8_t> divided = QuantizeAct(x).q;
    const float inverse = 1.0f / unit;
    for (size_t i = 0; i < x.size(); ++i) {
      sensitive += std::round(x[i] * inverse) != static_cast<float>(divided[i]) ? 1u : 0u;
    }
  }
  EXPECT_GT(sensitive, 100u);
}

TEST_P(QuantKernels, QuantizeActZeroAndSubnormalScales) {
  REQUIRE_ENTRY(quantize_act_q8);
  const float unit = std::numeric_limits<float>::denorm_min();
  for (const int n : {1, 16, 37}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    const size_t count = static_cast<size_t>(n);
    for (const float value : {0.0f, -0.0f, 63.0f * unit, -63.0f * unit}) {
      SCOPED_TRACE(value);
      const std::vector<float> x(count, value);
      CheckQuantizeAct(table(), x);
      std::vector<int8_t> q(count, 99);
      float scale = kFill;
      table().quantize_act_q8(x.data(), n, q.data(), &scale);
      EXPECT_EQ(std::bit_cast<uint32_t>(scale), 0u);
      EXPECT_EQ(q, std::vector<int8_t>(count, 0));
    }

    // The scale rounds to one subnormal unit, so the quotients reach 190 and
    // have to be clamped: to -127 and not to -128 on the negative side.
    std::vector<float> x(count, -190.0f * unit);
    x[count / 2] = 189.0f * unit;
    x[0] = -190.0f * unit;
    CheckQuantizeAct(table(), x);
  }
  CheckQuantizeAct(table(), {1e34f, -1.0f, 3e33f, -9.99e33f});  // The largest activations.
}

TEST_P(QuantKernels, QuantizeActLengthZeroAndErrors) {
  REQUIRE_ENTRY(quantize_act_q8);
  const std::vector<float> x(4, 1.0f);
  Guarded<int8_t> q(4, 99);
  float scale = kFill;
  table().quantize_act_q8(x.data(), 0, q.data(), &scale);
  EXPECT_EQ(std::bit_cast<uint32_t>(scale), 0u);
  q.ExpectUntouched();
  EXPECT_THROW(table().quantize_act_q8(x.data(), -1, q.data(), &scale), uinfer::Error);
}

// ---------------------------------------------------------------------------
// gemv_q8_dot and gemm_q8_dot
// ---------------------------------------------------------------------------

int32_t IntegerSum(const Q8Data& w, int r, const CodeInput& x, int i) {
  const int8_t* row = w.q.data() + Count(r, w.cols);
  const int8_t* input = x.row(i);
  int64_t sum = 0;
  for (int j = 0; j < w.cols; ++j) {
    sum += int64_t{row[j]} * input[j];
  }
  EXPECT_LE(std::abs(sum), int64_t{std::numeric_limits<int32_t>::max()});
  return static_cast<int32_t>(sum);
}

// With every scale 1 and no bias the output is float(sum), without rounding for
// sums up to 2^24 and rounded once above, so the integer itself can be compared.
void CheckIntegerSums(const KernelTable& table, bool gemm, const Q8Data& w, const CodeInput& x,
                      Pools pools) {
  const int n = static_cast<int>(x.scales.size());
  for (ThreadPool* pool : {&pools.one, &pools.four}) {
    Guarded<float> y(Count(n, w.rows), kFill);
    if (gemm) {
      Q8Dot::Gemm(table, w.view(), x, n, nullptr, y.data(), *pool);
    } else {
      for (int i = 0; i < n; ++i) {
        Q8Dot::Gemv(table, w.view(), x, i, nullptr, y.data() + Count(i, w.rows), *pool);
      }
    }
    y.ExpectGuardsIntact();
    for (int i = 0; i < n; ++i) {
      for (int r = 0; r < w.rows; ++r) {
        const int32_t sum = IntegerSum(w, r, x, i);
        ASSERT_EQ(y.data()[Count(i, w.rows) + static_cast<size_t>(r)], static_cast<float>(sum))
            << "token " << i << " row " << r << " sum " << sum;
      }
    }
  }
}

Q8Data UnitScaleMatrix(std::vector<int8_t> codes, int rows, int cols) {
  return {std::move(codes), std::vector<float>(static_cast<size_t>(rows), 1.0f), rows, cols, 0};
}

CodeInput UnitScaleInput(std::vector<int8_t> codes, int n, int cols) {
  return {std::move(codes), std::vector<float>(static_cast<size_t>(n), 1.0f), cols};
}

void CheckExactSums(const KernelTable& table, bool gemm, Pools pools) {
  Random random(201);
  // 1040 * 127 * 127 < 2^24: every sum is a float.
  for (const int cols : {1,  2,  3,  4,  5,  7,  8,  9,  15, 16,  17,  31,  32,
                         33, 47, 48, 63, 64, 65, 79, 96, 97, 127, 896, 1040}) {
    for (const int rows : {1, 2, 3, 4, 5, 17}) {
      for (const int n : {1, 2, 3, 4, 7, 9, 18}) {
        SCOPED_TRACE(Describe({rows, cols}, n));
        CheckIntegerSums(table, gemm, UnitScaleMatrix(random.Codes(Count(rows, cols)), rows, cols),
                         UnitScaleInput(random.Codes(Count(n, cols)), n, cols), pools);
      }
    }
  }
}

void CheckExtremeCodes(const KernelTable& table, bool gemm, Pools pools) {
  constexpr int kRows = 3;
  constexpr int kN = 9;
  // 133144 is the documented maximum: 133144 * 127 * 127 is just below 2^31.
  for (const int cols : {1, 2, 3, 8, 15, 16, 17, 33, 64, 133, 896, 1024, 4864, 133144}) {
    for (const int weight : {127, -127}) {
      for (const int input : {127, -127}) {
        SCOPED_TRACE("cols=" + std::to_string(cols) + " weight=" + std::to_string(weight) +
                     " input=" + std::to_string(input));
        Q8Data w = UnitScaleMatrix(
            std::vector<int8_t>(Count(kRows, cols), static_cast<int8_t>(weight)), kRows, cols);
        CodeInput x = UnitScaleInput(
            std::vector<int8_t>(Count(kN, cols), static_cast<int8_t>(input)), kN, cols);
        CheckIntegerSums(table, gemm, w, x, pools);
        // An odd sum: above 2^24 the conversion to float then has to round.
        w.q[0] = static_cast<int8_t>(weight / 127 * 125);
        x.codes[static_cast<size_t>(cols) - 1] = static_cast<int8_t>(input / 127 * 126);
        CheckIntegerSums(table, gemm, w, x, pools);
      }
    }
  }
}

// Large sums with random low bits, so that rounding float(sum) in two steps, or
// converting parts of the sum before adding them, gives another float.
void CheckLargeSums(const KernelTable& table, bool gemm, Pools pools) {
  Random random(202);
  constexpr int kRows = 37;
  constexpr int kN = 19;
  constexpr int kCols = 4871;
  std::vector<int8_t> weights(Count(kRows, kCols));
  std::vector<int8_t> inputs(Count(kN, kCols));
  for (int8_t& code : weights) {
    code = static_cast<int8_t>(random.Int(90, 127));
  }
  for (int8_t& code : inputs) {
    code = static_cast<int8_t>(-random.Int(90, 127));
  }
  CheckIntegerSums(table, gemm, UnitScaleMatrix(std::move(weights), kRows, kCols),
                   UnitScaleInput(std::move(inputs), kN, kCols), pools);
}

// A zero x_scale leaves the bias, or a zero of either sign, whatever the codes
// are; the comparison is by value for that reason.
void CheckZeroScale(const KernelTable& table, bool gemm, ThreadPool& pool) {
  Random random(203);
  constexpr int kRows = 19;
  constexpr int kCols = 70;
  constexpr int kN = 5;
  const Q8Data w = MakeQ8(kRows, kCols, 0, random);
  CodeInput x = CodeInput::Dense(kN, kCols, random);
  x.scales[0] = 0.0f;
  x.scales[3] = 0.0f;
  const std::vector<float> bias = random.Floats(kRows, 1.0f, 2.0f);
  for (const float* b : {bias.data(), static_cast<const float*>(nullptr)}) {
    std::vector<float> y(Count(kN, kRows), kFill);
    if (gemm) {
      Q8Dot::Gemm(table, w.view(), x, kN, b, y.data(), pool);
    } else {
      for (int i = 0; i < kN; ++i) {
        Q8Dot::Gemv(table, w.view(), x, i, b, y.data() + Count(i, kRows), pool);
      }
    }
    for (const int token : {0, 3}) {
      for (int r = 0; r < kRows; ++r) {
        const size_t row = static_cast<size_t>(r);
        EXPECT_EQ(y[Count(token, kRows) + row], b == nullptr ? 0.0f : bias[row])
            << "token " << token << " row " << r;
      }
    }
  }
}

void CheckDotErrors(const KernelTable& table, bool gemm, ThreadPool& pool) {
  constexpr int kTooManyCols = 133145;
  Random random(204);
  Q8Data w = MakeQ8(1, kTooManyCols, 0, random);
  const CodeInput x = CodeInput::Dense(1, kTooManyCols, random);
  ExpectRejected<Q8Dot>(table, w.view(), x, gemm, pool);

  w.cols = 768;
  w.scale.resize(768, 1.0f);
  for (const int group : {1, 8, 32, 64, 128, 768, -1}) {
    w.group = group;
    ExpectRejected<Q8Dot>(table, w.view(), x, gemm, pool);
  }
}

TEST_P(QuantKernels, GemvQ8DotShapes) {
  REQUIRE_ENTRY(gemv_q8_dot);
  CheckGemvShapes<Q8Dot>(table(), UngroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ8DotEveryWeight) {
  REQUIRE_ENTRY(gemv_q8_dot);
  CheckEveryWeight<Q8Dot>(table(), {5, 83}, /*gemm=*/false, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ8DotExactSums) {
  REQUIRE_ENTRY(gemv_q8_dot);
  CheckExactSums(table(), /*gemm=*/false, {pool_one_, pool_four_});
  CheckLargeSums(table(), /*gemm=*/false, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ8DotExtremeCodes) {
  REQUIRE_ENTRY(gemv_q8_dot);
  CheckExtremeCodes(table(), /*gemm=*/false, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ8DotEdgesAndErrors) {
  REQUIRE_ENTRY(gemv_q8_dot);
  CheckZeroScale(table(), /*gemm=*/false, pool_four_);
  CheckNothingToCompute<Q8Dot>(table(), 0, /*gemm=*/false, pool_four_);
  CheckDotErrors(table(), /*gemm=*/false, pool_four_);
}

TEST_P(QuantKernels, GemmQ8DotShapes) {
  REQUIRE_ENTRY(gemm_q8_dot);
  CheckGemmShapes<Q8Dot>(table(), UngroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ8DotEveryWeight) {
  REQUIRE_ENTRY(gemm_q8_dot);
  CheckEveryWeight<Q8Dot>(table(), {5, 83}, /*gemm=*/true, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ8DotExactSums) {
  REQUIRE_ENTRY(gemm_q8_dot);
  CheckExactSums(table(), /*gemm=*/true, {pool_one_, pool_four_});
  CheckLargeSums(table(), /*gemm=*/true, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ8DotExtremeCodes) {
  REQUIRE_ENTRY(gemm_q8_dot);
  CheckExtremeCodes(table(), /*gemm=*/true, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ8DotEdgesAndErrors) {
  REQUIRE_ENTRY(gemm_q8_dot);
  CheckZeroScale(table(), /*gemm=*/true, pool_four_);
  CheckNothingToCompute<Q8Dot>(table(), 0, /*gemm=*/true, pool_four_);
  CheckDotErrors(table(), /*gemm=*/true, pool_four_);
}

// ---------------------------------------------------------------------------
// gemv_q8g and gemm_q8g
// ---------------------------------------------------------------------------

const std::vector<Shape>& UnitShapes() {
  static const std::vector<Shape> shapes = {{5, 96, 32}, {3, 128, 64}, {7, 256, 128}};
  return shapes;
}

TEST_P(QuantKernels, GemvQ8GroupedShapes) {
  REQUIRE_ENTRY(gemv_q8g);
  CheckGemvShapes<Q8Grouped>(table(), GroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ8GroupedEveryWeight) {
  REQUIRE_ENTRY(gemv_q8g);
  for (const Shape& shape : UnitShapes()) {
    CheckEveryWeight<Q8Grouped>(table(), shape, /*gemm=*/false, {pool_one_, pool_four_});
  }
}

TEST_P(QuantKernels, GemvQ8GroupedEdgesAndErrors) {
  REQUIRE_ENTRY(gemv_q8g);
  CheckNothingToCompute<Q8Grouped>(table(), 32, /*gemm=*/false, pool_four_);
  CheckGroupErrors<Q8Grouped>(table(), /*gemm=*/false, pool_four_);
}

TEST_P(QuantKernels, GemmQ8GroupedShapes) {
  REQUIRE_ENTRY(gemm_q8g);
  CheckGemmShapes<Q8Grouped>(table(), GroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ8GroupedEveryWeight) {
  REQUIRE_ENTRY(gemm_q8g);
  for (const Shape& shape : UnitShapes()) {
    CheckEveryWeight<Q8Grouped>(table(), shape, /*gemm=*/true, {pool_one_, pool_four_});
  }
}

TEST_P(QuantKernels, GemmQ8GroupedEdgesAndErrors) {
  REQUIRE_ENTRY(gemm_q8g);
  CheckNothingToCompute<Q8Grouped>(table(), 32, /*gemm=*/true, pool_four_);
  CheckGroupErrors<Q8Grouped>(table(), /*gemm=*/true, pool_four_);
}

// ---------------------------------------------------------------------------
// gemv_bf16 and gemm_bf16
// ---------------------------------------------------------------------------

// One weight of every finite bf16 pattern, each in a row of its own. Weights
// below 1 get an input close to the largest one allowed (1e34), which brings all
// but the smallest above the limit for `ref`.
void CheckEveryBf16Pattern(const KernelTable& table, bool gemm, Pools pools) {
  constexpr int kCols = 19;
  constexpr size_t kColumn = 17;
  for (const bool small : {false, true}) {
    SCOPED_TRACE(small ? "weights below 1" : "weights from 1 up");
    std::vector<uint16_t> patterns;
    for (uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
      const uint32_t magnitude = bits & 0x7FFFu;
      if (magnitude < 0x7F80u && (magnitude < 0x3F80u) == small) {
        patterns.push_back(static_cast<uint16_t>(bits));
      }
    }
    const int rows = static_cast<int>(patterns.size());
    Bf16::Matrix w{std::vector<uint16_t>(Count(rows, kCols), 0), rows, kCols};
    for (size_t r = 0; r < patterns.size(); ++r) {
      w.w[r * kCols + kColumn] = patterns[r];
    }
    const FloatInput x{std::vector<float>(kCols, small ? 0x1p112f : 1.0f), kCols};
    if (gemm) {
      CheckGemm<Bf16>(table, w, x, 1, {}, pools);
    } else {
      CheckGemv<Bf16>(table, w, x, {}, pools);
    }
  }
}

TEST_P(QuantKernels, GemvBf16Shapes) {
  REQUIRE_ENTRY(gemv_bf16);
  CheckGemvShapes<Bf16>(table(), UngroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvBf16EveryWeight) {
  REQUIRE_ENTRY(gemv_bf16);
  CheckEveryWeight<Bf16>(table(), {5, 83}, /*gemm=*/false, {pool_one_, pool_four_});
  CheckEveryBf16Pattern(table(), /*gemm=*/false, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvBf16NothingToCompute) {
  REQUIRE_ENTRY(gemv_bf16);
  CheckNothingToCompute<Bf16>(table(), 0, /*gemm=*/false, pool_four_);
}

TEST_P(QuantKernels, GemmBf16Shapes) {
  REQUIRE_ENTRY(gemm_bf16);
  CheckGemmShapes<Bf16>(table(), UngroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmBf16EveryWeight) {
  REQUIRE_ENTRY(gemm_bf16);
  CheckEveryWeight<Bf16>(table(), {5, 83}, /*gemm=*/true, {pool_one_, pool_four_});
  CheckEveryBf16Pattern(table(), /*gemm=*/true, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmBf16NothingToCompute) {
  REQUIRE_ENTRY(gemm_bf16);
  CheckNothingToCompute<Bf16>(table(), 0, /*gemm=*/true, pool_four_);
}

// ---------------------------------------------------------------------------
// gemv_q4 and gemm_q4
// ---------------------------------------------------------------------------

// One row for every f16 scale that is allowed: zero, all subnormals and all
// normal values. The input is large enough to make the smallest one visible.
void CheckEveryQ4Scale(const KernelTable& table, bool gemm, Pools pools) {
  constexpr int kRows = 0x7C00;
  constexpr int kCols = 32;
  Q4::Matrix w{std::vector<uint8_t>(Count(kRows, kCols / 2), 0xF9), std::vector<uint16_t>(kRows),
               kRows, kCols, 32};
  for (size_t r = 0; r < w.scale.size(); ++r) {
    w.scale[r] = static_cast<uint16_t>(r);
  }
  const FloatInput x{std::vector<float>(kCols, 0x1p24f), kCols};
  if (gemm) {
    CheckGemm<Q4>(table, w, x, 1, {}, pools);
  } else {
    CheckGemv<Q4>(table, w, x, {}, pools);
  }
}

TEST_P(QuantKernels, GemvQ4Shapes) {
  REQUIRE_ENTRY(gemv_q4);
  CheckGemvShapes<Q4>(table(), GroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ4EveryWeight) {
  REQUIRE_ENTRY(gemv_q4);
  for (const Shape& shape : UnitShapes()) {
    CheckEveryWeight<Q4>(table(), shape, /*gemm=*/false, {pool_one_, pool_four_});
  }
  CheckEveryQ4Scale(table(), /*gemm=*/false, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemvQ4EdgesAndErrors) {
  REQUIRE_ENTRY(gemv_q4);
  CheckNothingToCompute<Q4>(table(), 32, /*gemm=*/false, pool_four_);
  CheckGroupErrors<Q4>(table(), /*gemm=*/false, pool_four_);
}

TEST_P(QuantKernels, GemmQ4Shapes) {
  REQUIRE_ENTRY(gemm_q4);
  CheckGemmShapes<Q4>(table(), GroupedShapes(), {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ4EveryWeight) {
  REQUIRE_ENTRY(gemm_q4);
  for (const Shape& shape : UnitShapes()) {
    CheckEveryWeight<Q4>(table(), shape, /*gemm=*/true, {pool_one_, pool_four_});
  }
  CheckEveryQ4Scale(table(), /*gemm=*/true, {pool_one_, pool_four_});
}

TEST_P(QuantKernels, GemmQ4EdgesAndErrors) {
  REQUIRE_ENTRY(gemm_q4);
  CheckNothingToCompute<Q4>(table(), 32, /*gemm=*/true, pool_four_);
  CheckGroupErrors<Q4>(table(), /*gemm=*/true, pool_four_);
}

// ---------------------------------------------------------------------------
// rmsnorm_quant_q8
// ---------------------------------------------------------------------------

// Compares with rmsnorm and quantize_act_q8 of `ref`, one after the other: the
// same bits for `ref`, the documented limits for the other backends.
void CheckRmsNormQuant(const KernelTable& table, const std::vector<float>& x,
                       const std::vector<float>& w, float eps) {
  const KernelTable& ref = uinfer::ref_kernels();
  const int n = static_cast<int>(x.size());
  std::vector<float> normed(x.size());
  Quantized want{std::vector<int8_t>(x.size(), 99), kFill};
  ref.rmsnorm(x.data(), w.data(), normed.data(), n, eps);
  ref.quantize_act_q8(normed.data(), n, want.q.data(), &want.scale);

  Guarded<int8_t> q(x.size(), 99);
  Guarded<float> scale(1, kFill);
  table.rmsnorm_quant_q8(x.data(), w.data(), eps, n, q.data(), scale.data());
  q.ExpectGuardsIntact();
  scale.ExpectGuardsIntact();
  if (&table == &ref) {
    EXPECT_EQ(std::bit_cast<uint32_t>(*scale.data()), std::bit_cast<uint32_t>(want.scale));
    ExpectSameCodes(q.values(), want.q, 0, x);
  } else {
    EXPECT_NEAR(*scale.data(), want.scale, KERNEL_REL_TOL * static_cast<double>(want.scale));
    ExpectSameCodes(q.values(), want.q, 1, x);
  }
}

TEST_P(QuantKernels, RmsNormQuantMatchesTheTwoSteps) {
  REQUIRE_ENTRY(rmsnorm_quant_q8);
  REQUIRE_ENTRY(rmsnorm);
  ASSERT_NE(ref().quantize_act_q8, nullptr) << "quantize_act_q8 is null for backend ref";
  Random random(301);
  for (const int n : {1, 2, 3, 7, 8, 15, 16, 17, 31, 33, 64, 67, 100, 896, 4864}) {
    // At 1e-3 the mean of squares is below eps = 1e-6, so eps in the wrong place
    // changes the scale.
    for (const float size : {1.0f, 1e-3f, 1e4f}) {
      for (const float eps : {1e-6f, 1e-5f}) {
        SCOPED_TRACE("n=" + std::to_string(n) + " size=" + std::to_string(size) +
                     " eps=" + std::to_string(eps));
        const std::vector<float> x = random.Floats(static_cast<size_t>(n), -size, size);
        const std::vector<float> w = random.Floats(static_cast<size_t>(n), -1.5f, 1.5f);
        CheckRmsNormQuant(table(), x, w, eps);
      }
    }
  }
}

TEST_P(QuantKernels, RmsNormQuantEdgesAndErrors) {
  REQUIRE_ENTRY(rmsnorm_quant_q8);
  Random random(302);
  for (const int n : {1, 16, 37}) {
    SCOPED_TRACE("n=" + std::to_string(n));
    const size_t count = static_cast<size_t>(n);
    const std::vector<float> zeros(count, 0.0f);
    const std::vector<float> w = random.Floats(count, 0.5f, 1.5f);
    for (const float eps : {1e-6f, 0.0f}) {
      SCOPED_TRACE(eps);
      Guarded<int8_t> q(count, 99);
      float scale = kFill;
      table().rmsnorm_quant_q8(zeros.data(), w.data(), eps, n, q.data(), &scale);
      q.ExpectGuardsIntact();
      EXPECT_EQ(scale, 0.0f);
      EXPECT_EQ(q.values(), std::vector<int8_t>(count, 0));
    }
  }

  const std::vector<float> ones(4, 1.0f);
  std::vector<int8_t> q(4);
  float scale = 0.0f;
  for (const int n : {0, -1}) {
    EXPECT_THROW(table().rmsnorm_quant_q8(ones.data(), ones.data(), 1e-6f, n, q.data(), &scale),
                 uinfer::Error)
        << "n=" << n;
  }
}

INSTANTIATE_TEST_SUITE_P(CompiledBackends, QuantKernels, testing::ValuesIn(CompiledBackends()),
                         [](const testing::TestParamInfo<BackendCase>& info) {
                           return std::string(info.param.name);
                         });

}  // namespace
