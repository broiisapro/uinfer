#include <uinfer/quant.h>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

namespace {

using uinfer::BF16Matrix;
using uinfer::Q4Matrix;
using uinfer::QMatrix4;
using uinfer::QMatrixBF16;

static_assert(std::is_same_v<decltype(&uinfer::quantize_rows_q4_rtn),
                             Q4Matrix (*)(const float*, int, int, int)>);
static_assert(
    std::is_same_v<decltype(&uinfer::dequantize_row_q4), void (*)(const QMatrix4&, int, float*)>);
static_assert(
    std::is_same_v<decltype(&uinfer::to_bf16_matrix), BF16Matrix (*)(const float*, int, int)>);
static_assert(std::is_same_v<decltype(std::declval<const Q4Matrix&>().view()), QMatrix4>);
static_assert(std::is_same_v<decltype(std::declval<const BF16Matrix&>().view()), QMatrixBF16>);

}  // namespace

TEST(Contract, QuantMatricesStartEmpty) {
  const Q4Matrix int4;
  EXPECT_TRUE(int4.q.empty());
  EXPECT_TRUE(int4.scale_f16.empty());
  EXPECT_EQ(int4.rows, 0);
  EXPECT_EQ(int4.cols, 0);
  EXPECT_EQ(int4.group, 0);

  const BF16Matrix bf16;
  EXPECT_TRUE(bf16.w.empty());
  EXPECT_EQ(bf16.rows, 0);
  EXPECT_EQ(bf16.cols, 0);
}

TEST(Contract, Quant) {
  uinfer::Q8Matrix matrix;
  matrix.q = {static_cast<int8_t>(1), static_cast<int8_t>(-2), static_cast<int8_t>(3),
              static_cast<int8_t>(-4)};
  matrix.scale = {0.5f, 0.25f};
  matrix.rows = 2;
  matrix.cols = 2;
  EXPECT_EQ(matrix.group, 0);

  const uinfer::QMatrix8 view = matrix.view();
  EXPECT_EQ(view.q, matrix.q.data());
  EXPECT_EQ(view.scale, matrix.scale.data());
  EXPECT_EQ(view.rows, 2);
  EXPECT_EQ(view.cols, 2);
  EXPECT_EQ(view.group, 0);

  // dequantize_row_q8 is implemented: out[j] = q[row*cols + j] * scale[row].
  std::vector<float> out(2, 0.0f);
  uinfer::dequantize_row_q8(view, 1, out.data());
  EXPECT_FLOAT_EQ(out[0], 3 * 0.25f);
  EXPECT_FLOAT_EQ(out[1], -4 * 0.25f);

  EXPECT_THROW(uinfer::dequantize_row_q8(view, 2, out.data()), uinfer::Error);
}
