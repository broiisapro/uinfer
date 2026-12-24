// The .uinfer functions are declared before they are written. Until then both
// must say so and leave the disk alone.

#include <uinfer/format.h>

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include <uinfer/error.h>

#include "test_temp_dir.h"

TEST(FormatStubs, SayTheyAreNotImplemented) {
  const uinfer_test::TempDir dir;
  const std::filesystem::path path = dir.path() / "model.uinfer";
  try {
    uinfer::write_uinfer(path, uinfer::Weights{}, uinfer::LoadOptions::Quant::F32);
    FAIL() << "expected uinfer::Error from write_uinfer";
  } catch (const uinfer::Error& error) {
    EXPECT_EQ(std::string(error.what()), "not implemented: uinfer::write_uinfer");
  }
  EXPECT_FALSE(std::filesystem::exists(path));
  try {
    uinfer::read_uinfer(path);
    FAIL() << "expected uinfer::Error from read_uinfer";
  } catch (const uinfer::Error& error) {
    EXPECT_EQ(std::string(error.what()), "not implemented: uinfer::read_uinfer");
  }
}
