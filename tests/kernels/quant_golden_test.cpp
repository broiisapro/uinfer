// The scalar reference entries for int8 activations, grouped int8, bf16 and
// int4 against NumPy goldens (python/uinfer_validate/ref_kernel_golden.py).
// Integers are stored in the fixtures as f32 values; see the generator.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/kernels.h>
#include <uinfer/npy.h>
#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

#include "../thresholds.h"

namespace {

using uinfer::NpyF32;
using uinfer::thresholds::INT8_KERNEL_REL_TOL;
using uinfer::thresholds::KERNEL_REL_TOL;

NpyF32 Load(const std::string& name) {
  return uinfer::read_npy_f32(std::filesystem::path(UINFER_FIXTURES_DIR) / "kernels" /
                              (name + ".npy"));
}

template <class Integer>
std::vector<Integer> LoadIntegers(const std::string& name) {
  const NpyF32 stored = Load(name);
  std::vector<Integer> values(stored.data.size());
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<Integer>(stored.data[i]);
    EXPECT_EQ(static_cast<float>(values[i]), stored.data[i]) << name << " element " << i;
  }
  return values;
}

// The number of columns of a fixture that is a vector or a matrix.
int Cols(const NpyF32& array) { return static_cast<int>(array.shape.back()); }

// The weights as exact doubles, decoded here and not with the library helpers.
double F16Value(uint16_t bits) {
  const int exponent = bits >> 10;
  const int fraction = bits & 0x3FF;
  return exponent == 0 ? std::ldexp(fraction, -24) : std::ldexp(1024 + fraction, exponent - 25);
}

double Bf16Value(uint16_t bits) {
  return static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(bits) << 16));
}

// Compares y[N, rows] with the golden: bit for bit, or within
// tol * max(1, sum_j |w_j * x_j|).
void ExpectSums(const std::vector<float>& got, const NpyF32& golden,
                const std::vector<double>& weights, const std::vector<double>& x, int cols,
                double tolerance, bool exact) {
  ASSERT_EQ(got.size(), golden.data.size());
  const size_t k = static_cast<size_t>(cols);
  const size_t rows = weights.size() / k;
  ASSERT_EQ(got.size(), rows * (x.size() / k));
  for (size_t out = 0; out < got.size(); ++out) {
    const std::string where =
        "token " + std::to_string(out / rows) + " row " + std::to_string(out % rows);
    if (exact) {
      EXPECT_EQ(got[out], golden.data[out]) << where;
      continue;
    }
    double size = 0.0;
    for (size_t j = 0; j < k; ++j) {
      size += std::abs(weights[out % rows * k + j] * x[out / rows * k + j]);
    }
    EXPECT_NEAR(got[out], golden.data[out], tolerance * std::max(1.0, size)) << where;
  }
}

std::vector<double> Widen(const std::vector<float>& values) {
  return std::vector<double>(values.begin(), values.end());
}

class QuantGolden : public testing::Test {
 protected:
  const uinfer::KernelTable& ref() const { return *uinfer::kernels_for(uinfer::Backend::Ref); }
  uinfer::ThreadPool pool_{1};
};

TEST_F(QuantGolden, QuantizeAct) {
  ASSERT_NE(ref().quantize_act_q8, nullptr) << "quantize_act_q8 is null for ref";
  for (const char* label :
       {"normal_n37", "ties_n54", "division_n25", "zero_n18", "clamp_n7", "underflow_n5"}) {
    SCOPED_TRACE(label);
    const std::string prefix = std::string("quantact_") + label;
    const NpyF32 x = Load(prefix + "_x");
    const std::vector<int8_t> golden = LoadIntegers<int8_t>(prefix + "_q");
    const float golden_scale = Load(prefix + "_scale").data.at(0);

    std::vector<int8_t> q(x.data.size(), 99);
    float scale = -1.0f;
    ref().quantize_act_q8(x.data.data(), static_cast<int>(x.data.size()), q.data(), &scale);
    EXPECT_EQ(std::bit_cast<uint32_t>(scale), std::bit_cast<uint32_t>(golden_scale));
    for (size_t i = 0; i < q.size(); ++i) {
      EXPECT_EQ(int{q[i]}, int{golden[i]}) << "element " << i << ", x=" << x.data[i];
    }
  }
}

TEST_F(QuantGolden, Q8Dot) {
  ASSERT_NE(ref().gemv_q8_dot, nullptr) << "gemv_q8_dot is null for ref";
  ASSERT_NE(ref().gemm_q8_dot, nullptr) << "gemm_q8_dot is null for ref";
  for (const char* prefix : {"q8dot_m1_k1", "q8dot_m5_k37", "q8dot_m3_k64", "q8dot_large_m2_k1100",
                             "q8dotgemm_n3_m5_k37", "q8dotgemm_n2_m3_k64"}) {
    SCOPED_TRACE(prefix);
    const std::string name(prefix);
    const std::vector<int8_t> q = LoadIntegers<int8_t>(name + "_q");
    const std::vector<int8_t> xq = LoadIntegers<int8_t>(name + "_xq");
    const NpyF32 scale = Load(name + "_scale");
    const NpyF32 x_scale = Load(name + "_xscale");
    const NpyF32 bias = Load(name + "_bias");
    const NpyF32 golden = Load(name + "_y");
    const int rows = static_cast<int>(scale.data.size());
    const int cols = static_cast<int>(q.size()) / rows;
    const int n = static_cast<int>(x_scale.data.size());
    ASSERT_EQ(xq.size(), static_cast<size_t>(n) * cols);

    const uinfer::QMatrix8 w{q.data(), scale.data.data(), rows, cols, 0};
    std::vector<float> y(golden.data.size(), 0.0f);
    if (name.find("gemm") == std::string::npos) {
      ref().gemv_q8_dot(w, xq.data(), x_scale.data[0], bias.data.data(), y.data(), pool_);
    } else {
      ref().gemm_q8_dot(xq.data(), x_scale.data.data(), w, bias.data.data(), y.data(), n, pool_);
    }

    std::vector<double> weights(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
      weights[i] = static_cast<double>(q[i]) * scale.data[i / static_cast<size_t>(cols)];
    }
    std::vector<double> x(xq.size());
    for (size_t i = 0; i < xq.size(); ++i) {
      x[i] = static_cast<double>(xq[i]) * x_scale.data[i / static_cast<size_t>(cols)];
    }
    // In the large case y is float(sum) itself: scales of 1 and a bias of 0.
    const bool exact = name.find("large") != std::string::npos;
    ExpectSums(y, golden, weights, x, cols, INT8_KERNEL_REL_TOL, exact);
  }
}

struct SumCase {
  const char* name;
  int group;
  // The products are exact and the sums are not, so the documented order of
  // accumulation has one result, with or without fused multiply-adds.
  bool exact;
};

TEST_F(QuantGolden, Q8Grouped) {
  ASSERT_NE(ref().gemv_q8g, nullptr) << "gemv_q8g is null for ref";
  ASSERT_NE(ref().gemm_q8g, nullptr) << "gemm_q8g is null for ref";
  for (const SumCase& c : {SumCase{"q8g_g32_m3_k96", 32, false},
                           {"q8g_g64_m5_k128", 64, false},
                           {"q8g_g128_m1_k256", 128, false},
                           {"q8ggemm_g32_n3_m5_k64", 32, false},
                           {"q8ggemm_g128_n2_m3_k256", 128, false},
                           {"q8g_order", 32, true},
                           {"q8ggemm_order", 32, true}}) {
    SCOPED_TRACE(c.name);
    const std::string name(c.name);
    const std::vector<int8_t> q = LoadIntegers<int8_t>(name + "_q");
    const NpyF32 scale = Load(name + "_scale");
    const NpyF32 x = Load(name + "_x");
    const NpyF32 bias = Load(name + "_bias");
    const NpyF32 golden = Load(name + "_y");
    const int rows = static_cast<int>(bias.data.size());
    const int cols = Cols(x);
    ASSERT_EQ(q.size(), static_cast<size_t>(rows) * cols);
    ASSERT_EQ(scale.data.size(), static_cast<size_t>(rows) * (cols / c.group));

    const uinfer::QMatrix8 w{q.data(), scale.data.data(), rows, cols, c.group};
    std::vector<float> y(golden.data.size(), 0.0f);
    if (name.find("gemm") == std::string::npos) {
      ref().gemv_q8g(w, x.data.data(), bias.data.data(), y.data(), pool_);
    } else {
      ref().gemm_q8g(x.data.data(), w, bias.data.data(), y.data(), static_cast<int>(x.shape[0]),
                     pool_);
    }

    std::vector<double> weights(q.size());
    for (size_t i = 0; i < q.size(); ++i) {
      weights[i] = static_cast<double>(q[i]) * scale.data[i / static_cast<size_t>(c.group)];
    }
    ExpectSums(y, golden, weights, Widen(x.data), cols, INT8_KERNEL_REL_TOL, c.exact);
  }
}

TEST_F(QuantGolden, Bf16) {
  ASSERT_NE(ref().gemv_bf16, nullptr) << "gemv_bf16 is null for ref";
  ASSERT_NE(ref().gemm_bf16, nullptr) << "gemm_bf16 is null for ref";
  for (const SumCase& c : {SumCase{"bf16_m1_k1", 0, false},
                           {"bf16_m5_k37", 0, false},
                           {"bf16_m3_k64", 0, false},
                           {"bf16gemm_n3_m5_k37", 0, false},
                           {"bf16gemm_n2_m1_k17", 0, false},
                           {"bf16_order", 0, true},
                           {"bf16gemm_order", 0, true}}) {
    SCOPED_TRACE(c.name);
    const std::string name(c.name);
    const std::vector<uint16_t> bits = LoadIntegers<uint16_t>(name + "_w");
    const NpyF32 x = Load(name + "_x");
    const NpyF32 bias = Load(name + "_bias");
    const NpyF32 golden = Load(name + "_y");
    const int rows = static_cast<int>(bias.data.size());
    const int cols = Cols(x);
    ASSERT_EQ(bits.size(), static_cast<size_t>(rows) * cols);

    const uinfer::QMatrixBF16 w{bits.data(), rows, cols};
    std::vector<float> y(golden.data.size(), 0.0f);
    if (name.find("gemm") == std::string::npos) {
      ref().gemv_bf16(w, x.data.data(), bias.data.data(), y.data(), pool_);
    } else {
      ref().gemm_bf16(x.data.data(), w, bias.data.data(), y.data(), static_cast<int>(x.shape[0]),
                      pool_);
    }

    std::vector<double> weights(bits.size());
    std::transform(bits.begin(), bits.end(), weights.begin(), Bf16Value);
    // Only other backends may round the activations to bf16; ref widens the
    // weights exactly and is held to the f32 limit.
    ExpectSums(y, golden, weights, Widen(x.data), cols, KERNEL_REL_TOL, c.exact);
  }
}

TEST_F(QuantGolden, Q4) {
  ASSERT_NE(ref().gemv_q4, nullptr) << "gemv_q4 is null for ref";
  ASSERT_NE(ref().gemm_q4, nullptr) << "gemm_q4 is null for ref";
  for (const SumCase& c : {SumCase{"q4_g32_m3_k96", 32, false},
                           {"q4_g64_m5_k128", 64, false},
                           {"q4_g128_m1_k256", 128, false},
                           {"q4gemm_g32_n3_m5_k64", 32, false},
                           {"q4gemm_g128_n2_m3_k256", 128, false},
                           {"q4_order", 32, true},
                           {"q4gemm_order", 32, true}}) {
    SCOPED_TRACE(c.name);
    const std::string name(c.name);
    const std::vector<uint8_t> packed = LoadIntegers<uint8_t>(name + "_q");
    const std::vector<uint16_t> scale = LoadIntegers<uint16_t>(name + "_scale");
    const NpyF32 x = Load(name + "_x");
    const NpyF32 bias = Load(name + "_bias");
    const NpyF32 golden = Load(name + "_y");
    const int rows = static_cast<int>(bias.data.size());
    const int cols = Cols(x);
    ASSERT_EQ(packed.size(), static_cast<size_t>(rows) * (cols / 2));
    ASSERT_EQ(scale.size(), static_cast<size_t>(rows) * (cols / c.group));

    const uinfer::QMatrix4 w{packed.data(), scale.data(), rows, cols, c.group};
    std::vector<float> y(golden.data.size(), 0.0f);
    if (name.find("gemm") == std::string::npos) {
      ref().gemv_q4(w, x.data.data(), bias.data.data(), y.data(), pool_);
    } else {
      ref().gemm_q4(x.data.data(), w, bias.data.data(), y.data(), static_cast<int>(x.shape[0]),
                    pool_);
    }

    std::vector<double> weights(packed.size() * 2);
    for (size_t i = 0; i < weights.size(); ++i) {
      const int stored = i % 2 == 0 ? packed[i / 2] % 16 : packed[i / 2] / 16;
      weights[i] = (stored - 8) * F16Value(scale[i / static_cast<size_t>(c.group)]);
    }
    ExpectSums(y, golden, weights, Widen(x.data), cols, KERNEL_REL_TOL, c.exact);
  }
}

TEST_F(QuantGolden, RmsNormQuant) {
  ASSERT_NE(ref().rmsnorm_quant_q8, nullptr) << "rmsnorm_quant_q8 is null for ref";
  for (const char* label : {"normal_n37", "smallx_n16", "large_n50", "zero_n17", "ties_n54"}) {
    SCOPED_TRACE(label);
    const std::string prefix = std::string("rmsquant_") + label;
    const NpyF32 x = Load(prefix + "_x");
    const NpyF32 w = Load(prefix + "_w");
    const float eps = Load(prefix + "_eps").data.at(0);
    const std::vector<int8_t> golden = LoadIntegers<int8_t>(prefix + "_q");
    const double golden_scale = Load(prefix + "_scale").data.at(0);

    std::vector<int8_t> q(x.data.size(), 99);
    float scale = -1.0f;
    ref().rmsnorm_quant_q8(x.data.data(), w.data.data(), eps, static_cast<int>(x.data.size()),
                           q.data(), &scale);
    EXPECT_NEAR(scale, golden_scale, KERNEL_REL_TOL * golden_scale);
    for (size_t i = 0; i < q.size(); ++i) {
      EXPECT_EQ(int{q[i]}, int{golden[i]}) << "element " << i;
    }
  }
}

}  // namespace
