// Rounding f32 weights to bf16: to nearest, ties to even.

#include <uinfer/quant.h>

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/safetensors.h>

namespace {

uint16_t Round(uint32_t f32_bits) {
  const float value = std::bit_cast<float>(f32_bits);
  return uinfer::to_bf16_matrix(&value, 1, 1).w.at(0);
}

}  // namespace

TEST(ToBf16, TiesGoToEven) {
  // The low 16 bits are exactly half of the last kept bit.
  EXPECT_EQ(Round(0x3F808000u), 0x3F80);  // even stays
  EXPECT_EQ(Round(0x3F818000u), 0x3F82);  // odd goes up
  EXPECT_EQ(Round(0xBF808000u), 0xBF80);  // the sign changes nothing
  EXPECT_EQ(Round(0xBF818000u), 0xBF82);
  EXPECT_EQ(Round(0x3FFF8000u), 0x4000);  // carry into the exponent
}

TEST(ToBf16, NearestOnBothSidesOfATie) {
  EXPECT_EQ(Round(0x3F807FFFu), 0x3F80);
  EXPECT_EQ(Round(0x3F808001u), 0x3F81);
  EXPECT_EQ(Round(0x3F817FFFu), 0x3F81);
  EXPECT_EQ(Round(0x3F818001u), 0x3F82);
}

TEST(ToBf16, EdgeCases) {
  EXPECT_EQ(Round(0x00000000u), 0x0000);
  EXPECT_EQ(Round(0x80000000u), 0x8000);
  EXPECT_EQ(Round(0x7F800000u), 0x7F80);  // infinities
  EXPECT_EQ(Round(0xFF800000u), 0xFF80);
  EXPECT_EQ(Round(0x7F7F7FFFu), 0x7F7F);  // rounds down to the largest finite value
  EXPECT_EQ(Round(0x7F7F8000u), 0x7F80);  // rounds past it
  EXPECT_EQ(Round(0xFF7FFFFFu), 0xFF80);
  EXPECT_EQ(Round(0x00018001u), 0x0002);  // subnormals are not flushed
  EXPECT_EQ(Round(0x00008000u), 0x0000);
  EXPECT_EQ(Round(0x7F800001u), 0x7FC0);  // NaNs, also where rounding would give infinity
  EXPECT_EQ(Round(0x7FFFFFFFu), 0x7FC0);
  EXPECT_EQ(Round(0xFFC12345u), 0xFFC0);
}

TEST(ToBf16, EveryBf16ValueSurvives) {
  std::vector<uint16_t> patterns;
  for (uint32_t bits = 0; bits < 0x10000u; ++bits) {
    if ((bits & 0x7FFFu) <= 0x7F80u) {  // everything but NaN
      patterns.push_back(static_cast<uint16_t>(bits));
    }
  }
  std::vector<float> values(patterns.size());
  uinfer::bf16_to_f32(patterns.data(), values.data(), patterns.size());
  const uinfer::BF16Matrix matrix =
      uinfer::to_bf16_matrix(values.data(), 2, static_cast<int>(patterns.size() / 2));
  EXPECT_TRUE(matrix.w == patterns);
  EXPECT_EQ(matrix.view().w, matrix.w.data());
  EXPECT_EQ(matrix.view().rows, 2);
  EXPECT_EQ(matrix.view().cols, matrix.cols);
}

TEST(ToBf16, RejectsNegativeShapes) {
  EXPECT_THROW(uinfer::to_bf16_matrix(nullptr, -1, 4), uinfer::Error);
  EXPECT_THROW(uinfer::to_bf16_matrix(nullptr, 4, -1), uinfer::Error);
  EXPECT_TRUE(uinfer::to_bf16_matrix(nullptr, 0, 4).w.empty());
}
