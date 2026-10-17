#include <uinfer/npy.h>

#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

TEST(Contract, Npy) {
  uinfer::NpyF32 array;
  array.shape = {2, 3};
  array.data.assign(6, 0.5f);
  EXPECT_EQ(array.data.size(), static_cast<size_t>(array.shape[0] * array.shape[1]));

  EXPECT_THROW(uinfer::read_npy_f32("contract-missing.npy"), uinfer::Error);
}
