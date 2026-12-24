// Int4 packing and round-to-nearest quantization, against files written by
// python/uinfer_validate/int4_fixtures.py.

#include <uinfer/quant.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/npy.h>
#include <uinfer/tensor.h>

namespace {

std::filesystem::path Fixture(const std::string& name) {
  return std::filesystem::path(UINFER_FIXTURES_DIR) / "int4" / name;
}

std::vector<uint8_t> ReadBytes(const std::string& name) {
  std::ifstream stream(Fixture(name), std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open " + Fixture(name).string());
  }
  return std::vector<uint8_t>{std::istreambuf_iterator<char>(stream),
                              std::istreambuf_iterator<char>()};
}

std::vector<uint16_t> ReadU16(const std::string& name) {
  const std::vector<uint8_t> bytes = ReadBytes(name);
  std::vector<uint16_t> values(bytes.size() / 2);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8));
  }
  return values;
}

template <typename Function>
void ExpectError(const Function& function, const std::string& needle) {
  try {
    function();
    FAIL() << "expected uinfer::Error with '" << needle << "'";
  } catch (const uinfer::Error& error) {
    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos) << error.what();
  }
}

struct Case {
  const char* name;
  int group;
};

class Int4Rtn : public ::testing::TestWithParam<Case> {};

}  // namespace

TEST(Int4, NibbleOrder) {
  const uinfer::NpyF32 expected = uinfer::read_npy_f32(Fixture("nibbles_g32.values.npy"));
  ASSERT_EQ(expected.shape, (std::vector<int64_t>{3, 32}));
  uinfer::Q4Matrix matrix;
  matrix.q = ReadBytes("nibbles_g32.q4.bin");
  matrix.scale_f16 = ReadU16("nibbles_g32.f16.bin");
  matrix.rows = 3;
  matrix.cols = 32;
  matrix.group = 32;
  ASSERT_EQ(matrix.q.size(), 48u);
  ASSERT_EQ(matrix.scale_f16.size(), 3u);

  const auto unpack = [&matrix] {
    std::vector<float> values(static_cast<size_t>(matrix.rows) * matrix.cols);
    for (int r = 0; r < matrix.rows; ++r) {
      uinfer::dequantize_row_q4(matrix.view(), r,
                                values.data() + static_cast<size_t>(r) * matrix.cols);
    }
    return values;
  };
  EXPECT_EQ(unpack(), expected.data);

  // The pattern must be able to tell the two halves apart.
  for (uint8_t& byte : matrix.q) {
    byte = static_cast<uint8_t>((byte << 4) | (byte >> 4));
  }
  EXPECT_NE(unpack(), expected.data);
}

TEST_P(Int4Rtn, MatchesNumpyReference) {
  const std::string name = GetParam().name;
  const int group = GetParam().group;
  const uinfer::NpyF32 w = uinfer::read_npy_f32(Fixture(name + ".w.npy"));
  ASSERT_EQ(w.shape.size(), 2u);
  const int rows = static_cast<int>(w.shape[0]);
  const int cols = static_cast<int>(w.shape[1]);

  const uinfer::Q4Matrix matrix = uinfer::quantize_rows_q4_rtn(w.data.data(), rows, cols, group);
  EXPECT_EQ(matrix.rows, rows);
  EXPECT_EQ(matrix.cols, cols);
  EXPECT_EQ(matrix.group, group);
  EXPECT_EQ(matrix.scale_f16, ReadU16(name + ".f16.bin"));
  EXPECT_EQ(matrix.q, ReadBytes(name + ".q4.bin"));

  // Every element is within half a step of its own group's scale. The f16
  // rounding of the scale can add up to 7 * 2^-12 of a step at the ends, and a
  // scale that rounds to zero loses at most 7 times half the smallest f16.
  std::vector<float> row(static_cast<size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    uinfer::dequantize_row_q4(matrix.view(), r, row.data());
    for (int j = 0; j < cols; ++j) {
      const size_t index = static_cast<size_t>(r) * cols + j;
      const float scale =
          uinfer::f16_to_f32(matrix.scale_f16[static_cast<size_t>(r * (cols / group) + j / group)]);
      EXPECT_LE(std::fabs(row[static_cast<size_t>(j)] - w.data[index]),
                0.502f * scale + 7.0f * 0x1p-25f)
          << "row " << r << " col " << j;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, Int4Rtn,
                         ::testing::Values(Case{"mixed_g32", 32}, Case{"random_g64", 64},
                                           Case{"random_g128", 128}),
                         [](const ::testing::TestParamInfo<Case>& param_info) {
                           return std::string(param_info.param.name);
                         });

TEST(Int4, ViewPointsAtTheMatrix) {
  const std::vector<float> w(64, 1.0f);
  const uinfer::Q4Matrix matrix = uinfer::quantize_rows_q4_rtn(w.data(), 2, 32, 32);
  const uinfer::QMatrix4 view = matrix.view();
  EXPECT_EQ(view.q, matrix.q.data());
  EXPECT_EQ(view.scale_f16, matrix.scale_f16.data());
  EXPECT_EQ(view.rows, 2);
  EXPECT_EQ(view.cols, 32);
  EXPECT_EQ(view.group, 32);
}

TEST(Int4, ZeroMatrixStoresZeroCodes) {
  const std::vector<float> w(64, 0.0f);
  const uinfer::Q4Matrix matrix = uinfer::quantize_rows_q4_rtn(w.data(), 1, 64, 32);
  EXPECT_EQ(matrix.scale_f16, (std::vector<uint16_t>{0, 0}));
  EXPECT_EQ(matrix.q, std::vector<uint8_t>(32, 0x88));
}

TEST(Int4, RejectsBadShapes) {
  const std::vector<float> w(256, 1.0f);
  for (const int group : {0, -32, 8, 31, 256}) {
    ExpectError([&] { uinfer::quantize_rows_q4_rtn(w.data(), 1, 256, group); },
                "group " + std::to_string(group));
  }
  ExpectError([&] { uinfer::quantize_rows_q4_rtn(w.data(), 1, 48, 32); }, "not a multiple");
  ExpectError([&] { uinfer::quantize_rows_q4_rtn(w.data(), -1, 32, 32); }, "non-negative");
  ExpectError([&] { uinfer::quantize_rows_q4_rtn(w.data(), 1, -32, 32); }, "non-negative");
  EXPECT_TRUE(uinfer::quantize_rows_q4_rtn(nullptr, 0, 32, 32).q.empty());

  const std::vector<uint8_t> q(128, 0x88);
  const std::vector<uint16_t> scale(8, 0x3C00);
  std::vector<float> out(256);
  const auto dequantize = [&](int cols, int group, int row) {
    uinfer::dequantize_row_q4({q.data(), scale.data(), 1, cols, group}, row, out.data());
  };
  ExpectError([&] { dequantize(64, 0, 0); }, "group 0");
  ExpectError([&] { dequantize(96, 64, 0); }, "not a multiple");
  ExpectError([&] { dequantize(64, 32, 1); }, "out of range");
  ExpectError([&] { dequantize(64, 32, -1); }, "out of range");
}

TEST(Int4, RejectsAScaleThatF16CannotHold) {
  std::vector<float> w(64, 1.0f);
  w[40] = -65504.0f * 7.0f;
  EXPECT_EQ(uinfer::quantize_rows_q4_rtn(w.data(), 1, 64, 32).scale_f16[1], 0x7BFF);
  w[40] = -65520.0f * 7.0f;
  ExpectError([&] { uinfer::quantize_rows_q4_rtn(w.data(), 1, 64, 32); }, "row 0");
  w[40] = std::numeric_limits<float>::infinity();
  ExpectError([&] { uinfer::quantize_rows_q4_rtn(w.data(), 1, 64, 32); }, "too large");
}
