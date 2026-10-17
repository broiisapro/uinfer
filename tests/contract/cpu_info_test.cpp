#include <uinfer/cpu_info.h>

#include <string>
#include <type_traits>

#include <gtest/gtest.h>

static_assert(std::is_same_v<decltype(uinfer::CpuInfo::get()), const uinfer::CpuInfo&>);

TEST(Contract, CpuInfo) {
  const uinfer::CpuInfo info;
  EXPECT_TRUE(info.brand.empty());
  EXPECT_FALSE(info.neon);
  EXPECT_FALSE(info.avx2);
  EXPECT_EQ(info.p_cores, 0);
  EXPECT_EQ(info.e_cores, 0);
}
