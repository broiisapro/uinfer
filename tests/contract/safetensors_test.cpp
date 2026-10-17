#include <uinfer/safetensors.h>

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

static_assert(!std::is_copy_constructible_v<uinfer::SafetensorsFile>);
static_assert(!std::is_copy_assignable_v<uinfer::SafetensorsFile>);
static_assert(std::is_move_constructible_v<uinfer::SafetensorsFile>);
static_assert(std::is_move_assignable_v<uinfer::SafetensorsFile>);

TEST(Contract, Safetensors) {
  // bf16_to_f32 is the exact bit shift: 0x0000 -> 0, 0x3F80 -> 1, 0xC000 -> -2,
  // 0x7FC0 -> NaN.
  const std::vector<uint16_t> bf16 = {0x0000, 0x3F80, 0xC000, 0x7FC0};
  std::vector<float> f32(bf16.size(), 0.0f);
  uinfer::bf16_to_f32(bf16.data(), f32.data(), bf16.size());
  EXPECT_EQ(f32[0], 0.0f);
  EXPECT_EQ(f32[1], 1.0f);
  EXPECT_EQ(f32[2], -2.0f);
  EXPECT_TRUE(std::isnan(f32[3]));

  // open() must fail loudly for a file that does not exist.
  EXPECT_THROW(uinfer::SafetensorsFile::open("contract-missing.safetensors"), uinfer::Error);
}
