#include <uinfer/tensor.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

static_assert(std::is_same_v<decltype(std::declval<const uinfer::TensorView&>().numel()), int64_t>);
static_assert(std::is_standard_layout_v<uinfer::QMatrix8>);
static_assert(std::is_standard_layout_v<uinfer::QMatrix4>);
static_assert(std::is_standard_layout_v<uinfer::QMatrixBF16>);
static_assert(std::is_same_v<decltype(uinfer::QMatrix4::q), const uint8_t*>);
static_assert(std::is_same_v<decltype(uinfer::QMatrix4::scale_f16), const uint16_t*>);
static_assert(std::is_same_v<decltype(uinfer::QMatrixBF16::w), const uint16_t*>);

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

  const uinfer::QMatrix4 int4;
  EXPECT_EQ(int4.q, nullptr);
  EXPECT_EQ(int4.scale_f16, nullptr);
  EXPECT_EQ(int4.rows, 0);
  EXPECT_EQ(int4.cols, 0);
  EXPECT_EQ(int4.group, 0);

  const uinfer::QMatrixBF16 bf16;
  EXPECT_EQ(bf16.w, nullptr);
  EXPECT_EQ(bf16.rows, 0);
  EXPECT_EQ(bf16.cols, 0);
}

TEST(Contract, F16ToF32KnownValues) {
  EXPECT_EQ(uinfer::f16_to_f32(0x3C00), 1.0f);
  EXPECT_EQ(uinfer::f16_to_f32(0xC000), -2.0f);
  EXPECT_EQ(uinfer::f16_to_f32(0x3555), 0.333251953125f);
  EXPECT_EQ(uinfer::f16_to_f32(0x7BFF), 65504.0f);
  EXPECT_EQ(uinfer::f16_to_f32(0x0400), 0x1p-14f);
  EXPECT_EQ(uinfer::f16_to_f32(0x03FF), 1023 * 0x1p-24f);
  EXPECT_EQ(uinfer::f16_to_f32(0x0001), 0x1p-24f);
  EXPECT_EQ(std::bit_cast<uint32_t>(uinfer::f16_to_f32(0x0000)), 0x00000000u);
  EXPECT_EQ(std::bit_cast<uint32_t>(uinfer::f16_to_f32(0x8000)), 0x80000000u);
  EXPECT_EQ(uinfer::f16_to_f32(0x7C00), std::numeric_limits<float>::infinity());
  EXPECT_EQ(uinfer::f16_to_f32(0xFC00), -std::numeric_limits<float>::infinity());
  EXPECT_TRUE(std::isnan(uinfer::f16_to_f32(0x7E00)));
}

TEST(Contract, F16RoundTripsEveryPattern) {
  for (uint32_t bits = 0; bits <= 0xFFFFu; ++bits) {
    const uint16_t pattern = static_cast<uint16_t>(bits);
    const float value = uinfer::f16_to_f32(pattern);
    if (std::isnan(value)) {
      ASSERT_EQ(uinfer::f32_to_f16(value), (bits & 0x8000u) | 0x7E00u) << bits;
    } else {
      ASSERT_EQ(uinfer::f32_to_f16(value), pattern) << bits;
    }
  }
}

// Between every two neighbouring finite values: the midpoint goes to the even
// pattern, and the f32 values right next to it go to the nearer side.
TEST(Contract, F32ToF16RoundsToNearestTiesToEven) {
  for (uint32_t bits = 0; bits < 0x7BFFu; ++bits) {
    const float low = uinfer::f16_to_f32(static_cast<uint16_t>(bits));
    const float high = uinfer::f16_to_f32(static_cast<uint16_t>(bits + 1));
    const float middle = low + (high - low) / 2;
    const uint32_t even = (bits & 1u) == 0 ? bits : bits + 1;
    ASSERT_EQ(uinfer::f32_to_f16(middle), even) << bits;
    ASSERT_EQ(uinfer::f32_to_f16(std::nextafter(middle, 0.0f)), bits) << bits;
    ASSERT_EQ(uinfer::f32_to_f16(std::nextafter(middle, high)), bits + 1) << bits;
    ASSERT_EQ(uinfer::f32_to_f16(-middle), even | 0x8000u) << bits;
  }
  EXPECT_EQ(uinfer::f32_to_f16(65504.0f), 0x7BFF);
  EXPECT_EQ(uinfer::f32_to_f16(std::nextafter(65520.0f, 0.0f)), 0x7BFF);
  EXPECT_EQ(uinfer::f32_to_f16(65520.0f), 0x7C00);
  EXPECT_EQ(uinfer::f32_to_f16(std::numeric_limits<float>::max()), 0x7C00);
  EXPECT_EQ(uinfer::f32_to_f16(-std::numeric_limits<float>::infinity()), 0xFC00);
  EXPECT_EQ(uinfer::f32_to_f16(std::numeric_limits<float>::denorm_min()), 0x0000);
}
