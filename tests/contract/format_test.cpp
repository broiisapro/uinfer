#include <uinfer/format.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

static_assert(std::is_same_v<decltype(&uinfer::write_uinfer),
                             void (*)(const std::filesystem::path&, const uinfer::Weights&,
                                      uinfer::LoadOptions::Quant)>);
static_assert(std::is_same_v<decltype(&uinfer::read_uinfer),
                             uinfer::Weights (*)(const std::filesystem::path&)>);

// These values are in every file already written, so they can never change.
TEST(Contract, UinferFileConstants) {
  static_assert(sizeof(uinfer::kUinferMagic) == 4);
  EXPECT_EQ(std::string(uinfer::kUinferMagic, sizeof(uinfer::kUinferMagic)), "UINF");
  EXPECT_EQ(uinfer::kUinferVersion, 1u);
  EXPECT_EQ(uinfer::kUinferAlignment, 64u);
}
