// Grouped int8 quantization: one scale per row and per group of columns.

#include <uinfer/quant.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <uinfer/error.h>

#include "../thresholds.h"

namespace {

// A value in [0.5, 1] with a varying sign, so every group has a magnitude close
// to its own maximum and its relative error is easy to bound.
float Pattern(int row, int col) {
  const int mixed = (row * 31 + col * 17) % 101;
  const float magnitude = 0.5f + 0.5f * static_cast<float>(mixed) / 100.0f;
  return mixed % 2 == 0 ? magnitude : -magnitude;
}

// Neighbouring groups, and the same group in neighbouring rows, differ 10,000
// times in size: one scale shared by either pair wipes out the smaller one.
float GroupSize(int row, int group_index) { return (row + group_index) % 2 == 0 ? 10000.0f : 1.0f; }

void ExpectError(const uinfer::QMatrix8& matrix, int row, const std::string& needle) {
  std::vector<float> out(static_cast<size_t>(std::max(matrix.cols, 1)));
  try {
    uinfer::dequantize_row_q8(matrix, row, out.data());
    FAIL() << "expected uinfer::Error";
  } catch (const uinfer::Error& error) {
    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos) << error.what();
  }
}

class Int8Group : public ::testing::TestWithParam<int> {};

}  // namespace

TEST_P(Int8Group, KeepsEveryGroupAccurate) {
  const int group = GetParam();
  constexpr int kRows = 5;
  constexpr int kGroups = 4;
  const int cols = kGroups * group;
  std::vector<float> w(static_cast<size_t>(kRows) * cols);
  for (int r = 0; r < kRows; ++r) {
    for (int j = 0; j < cols; ++j) {
      w[static_cast<size_t>(r) * cols + j] = GroupSize(r, j / group) * Pattern(r, j);
    }
  }

  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data(), kRows, cols, group);
  EXPECT_EQ(matrix.rows, kRows);
  EXPECT_EQ(matrix.cols, cols);
  EXPECT_EQ(matrix.group, group);
  EXPECT_EQ(matrix.view().group, group);
  ASSERT_EQ(matrix.q.size(), w.size());
  ASSERT_EQ(matrix.scale.size(), static_cast<size_t>(kRows) * kGroups);

  std::vector<float> row(static_cast<size_t>(cols));
  for (int r = 0; r < kRows; ++r) {
    uinfer::dequantize_row_q8(matrix.view(), r, row.data());
    for (int g = 0; g < kGroups; ++g) {
      SCOPED_TRACE("row " + std::to_string(r) + " group " + std::to_string(g));
      // The documented index, written out here so that a quantizer and a
      // dequantizer that agree on a wrong order still fail.
      const float scale = matrix.scale[static_cast<size_t>(r * (cols / group) + g)];
      float largest = 0.0f;
      float worst = 0.0f;
      for (int j = g * group; j < (g + 1) * group; ++j) {
        const size_t index = static_cast<size_t>(r) * cols + j;
        largest = std::max(largest, std::fabs(w[index]));
        worst = std::max(worst, std::fabs(static_cast<float>(matrix.q[index]) * scale - w[index]));
        worst = std::max(worst, std::fabs(row[static_cast<size_t>(j)] - w[index]));
      }
      EXPECT_FLOAT_EQ(scale, largest / 127.0f);
      EXPECT_LT(worst / largest, uinfer::thresholds::INT8_ROW_REL_ERR);
    }
  }
}

TEST_P(Int8Group, OneGroupPerRowEqualsPerRowScales) {
  const int group = GetParam();
  constexpr int kRows = 3;
  std::vector<float> w(static_cast<size_t>(kRows) * group);
  for (int r = 0; r < kRows; ++r) {
    for (int j = 0; j < group; ++j) {
      w[static_cast<size_t>(r) * group + j] = static_cast<float>(r + 1) * Pattern(r, j);
    }
  }
  const uinfer::Q8Matrix grouped = uinfer::quantize_rows_q8(w.data(), kRows, group, group);
  const uinfer::Q8Matrix per_row = uinfer::quantize_rows_q8(w.data(), kRows, group);
  EXPECT_EQ(grouped.q, per_row.q);
  EXPECT_EQ(grouped.scale, per_row.scale);
}

TEST_P(Int8Group, ZeroGroupStaysZero) {
  const int group = GetParam();
  const int cols = 2 * group;
  std::vector<float> w(static_cast<size_t>(cols), 0.0f);
  std::fill(w.begin() + group, w.end(), -2.0f);
  const uinfer::Q8Matrix matrix = uinfer::quantize_rows_q8(w.data(), 1, cols, group);
  ASSERT_EQ(matrix.scale.size(), 2u);
  EXPECT_EQ(matrix.scale[0], 0.0f);
  std::vector<float> row(static_cast<size_t>(cols), 1.0f);
  uinfer::dequantize_row_q8(matrix.view(), 0, row.data());
  for (int j = 0; j < group; ++j) {
    EXPECT_EQ(matrix.q[static_cast<size_t>(j)], 0);
    EXPECT_EQ(row[static_cast<size_t>(j)], 0.0f);
    EXPECT_EQ(matrix.q[static_cast<size_t>(group + j)], -127);
  }
}

INSTANTIATE_TEST_SUITE_P(Sizes, Int8Group, ::testing::Values(32, 64, 128),
                         ::testing::PrintToStringParamName());

TEST(Int8, DequantizeRejectsBadGroups) {
  const std::vector<int8_t> q(96, 1);
  const std::vector<float> scale(96, 1.0f);
  ExpectError({q.data(), scale.data(), 1, 96, 8}, 0, "group 8");
  ExpectError({q.data(), scale.data(), 1, 96, -32}, 0, "group -32");
  ExpectError({q.data(), scale.data(), 1, 96, 64}, 0, "not a multiple");
  ExpectError({q.data(), scale.data(), 1, 96, 32}, 1, "out of range");
}
