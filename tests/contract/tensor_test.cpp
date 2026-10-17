#include <uinfer/tensor.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

static_assert(std::is_same_v<decltype(std::declval<const uinfer::TensorView&>().numel()), int64_t>);
static_assert(std::is_standard_layout_v<uinfer::QMatrix8>);

TEST(Contract, Tensor) {
  EXPECT_EQ(uinfer::dtype_size(uinfer::DType::F32), 4u);
  EXPECT_EQ(uinfer::dtype_size(uinfer::DType::F16), 2u);
  EXPECT_EQ(uinfer::dtype_size(uinfer::DType::BF16), 2u);
  EXPECT_EQ(uinfer::dtype_size(uinfer::DType::I8), 1u);

  uinfer::TensorView view;
  view.name = "model.layers.0.wq";
  view.dtype = uinfer::DType::BF16;
  view.shape = {3, 4, 5};
  view.nbytes = 3 * 4 * 5 * 2;
  EXPECT_EQ(view.numel(), 60);
  EXPECT_EQ(view.nbytes, static_cast<size_t>(view.numel()) * uinfer::dtype_size(view.dtype));

  const uinfer::TensorView scalar;
  EXPECT_EQ(scalar.numel(), 1);

  const uinfer::QMatrix8 matrix;
  EXPECT_EQ(matrix.q, nullptr);
  EXPECT_EQ(matrix.scale, nullptr);
  EXPECT_EQ(matrix.rows, 0);
  EXPECT_EQ(matrix.cols, 0);
  EXPECT_EQ(matrix.group, 0);
}
