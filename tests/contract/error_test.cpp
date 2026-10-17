#include <uinfer/error.h>

#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

TEST(Contract, Error) {
  const uinfer::Error error("boom");
  EXPECT_STREQ(error.what(), "boom");
  EXPECT_NE(dynamic_cast<const std::runtime_error*>(&error), nullptr);

  bool caught_as_runtime_error = false;
  try {
    throw uinfer::Error("second");
  } catch (const std::runtime_error& error_ref) {
    caught_as_runtime_error = std::string(error_ref.what()) == "second";
  }
  EXPECT_TRUE(caught_as_runtime_error);
}
