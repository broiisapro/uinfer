#include <uinfer/rng.h>

#include <cstdint>

#include <gtest/gtest.h>

TEST(Contract, Rng) {
  // xoshiro256** seeded through SplitMix64, reference values for seed 12345.
  uinfer::Rng rng(12345);
  EXPECT_EQ(rng.next_u64(), 13720838825685603483ull);
  EXPECT_EQ(rng.next_u64(), 2398916695208396998ull);
  EXPECT_EQ(rng.next_u64(), 17770384849984869256ull);
  EXPECT_EQ(rng.next_u64(), 891717726879801395ull);

  uinfer::Rng first(7);
  uinfer::Rng second(7);
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(first.next_u64(), second.next_u64());
  }

  uinfer::Rng doubles(99);
  for (int i = 0; i < 32; ++i) {
    const double value = doubles.next_double();
    EXPECT_GE(value, 0.0);
    EXPECT_LT(value, 1.0);
  }
}
