#include <uinfer/quant.h>

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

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
