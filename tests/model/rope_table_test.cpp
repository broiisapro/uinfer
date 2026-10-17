#include "../../src/model/rope_table.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include <uinfer/error.h>

#include "npy_reader.h"

namespace {

namespace fs = std::filesystem;

constexpr int kHeadDim = 64;
constexpr double kTheta = 1e6;
constexpr int kMaxPos = 32768;

std::string FixturePath(const std::string& name) {
  return (fs::path(UINFER_FIXTURES_DIR) / "kernels" / (name + ".npy")).string();
}

}  // namespace

TEST(RopeTable, MatchesNumpy) {
  const uinfer::test::NpyF32 positions = uinfer::test::ReadNpyF32(FixturePath("rope_table_pos"));
  const uinfer::test::NpyF32 cos = uinfer::test::ReadNpyF32(FixturePath("rope_table_cos"));
  const uinfer::test::NpyF32 sin = uinfer::test::ReadNpyF32(FixturePath("rope_table_sin"));
  ASSERT_EQ(cos.shape.size(), 2u);
  ASSERT_EQ(cos.shape[1], kHeadDim / 2);
  ASSERT_EQ(sin.shape, cos.shape);
  ASSERT_EQ(positions.shape.size(), 1u);
  ASSERT_EQ(positions.shape[0], cos.shape[0]);

  const uinfer::RopeTable table(kMaxPos, kHeadDim, kTheta);
  EXPECT_EQ(table.max_pos(), kMaxPos);
  EXPECT_EQ(table.head_dim(), kHeadDim);
  EXPECT_EQ(table.half_dim(), kHeadDim / 2);

  for (int64_t row = 0; row < cos.shape[0]; ++row) {
    const int pos = static_cast<int>(positions.data[static_cast<size_t>(row)]);
    const float* table_cos = table.cos(pos);
    const float* table_sin = table.sin(pos);
    for (int i = 0; i < kHeadDim / 2; ++i) {
      const size_t index = static_cast<size_t>(row) * (kHeadDim / 2) + i;
      EXPECT_NEAR(table_cos[i], cos.data[index], 1e-7)
          << "cos row " << row << " (pos " << pos << ") element " << i;
      EXPECT_NEAR(table_sin[i], sin.data[index], 1e-7)
          << "sin row " << row << " (pos " << pos << ") element " << i;
    }
  }
}

TEST(RopeTable, RejectsInvalidGeometryAndPositions) {
  EXPECT_THROW(uinfer::RopeTable(0, kHeadDim, kTheta), uinfer::Error);
  EXPECT_THROW(uinfer::RopeTable(kMaxPos, 63, kTheta), uinfer::Error);
  EXPECT_THROW(uinfer::RopeTable(kMaxPos, 0, kTheta), uinfer::Error);
  EXPECT_THROW(uinfer::RopeTable(kMaxPos, kHeadDim, 0.0), uinfer::Error);
  EXPECT_THROW(uinfer::RopeTable(kMaxPos, kHeadDim, -1.0), uinfer::Error);

  const uinfer::RopeTable table(kMaxPos, kHeadDim, kTheta);
  EXPECT_THROW(table.cos(-1), uinfer::Error);
  EXPECT_THROW(table.cos(kMaxPos), uinfer::Error);
  EXPECT_THROW(table.sin(-1), uinfer::Error);
  EXPECT_THROW(table.sin(kMaxPos), uinfer::Error);
  EXPECT_NO_THROW(table.cos(0));
  EXPECT_NO_THROW(table.sin(kMaxPos - 1));
}
