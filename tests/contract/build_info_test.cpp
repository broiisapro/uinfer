#include <gtest/gtest.h>

#include <cstdio>
#include <string>

namespace {

std::string CompilerName() {
#if defined(__clang__)
  return std::string("clang-") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("gcc-") + __VERSION__;
#else
  return "unknown";
#endif
}

std::string TargetArch() {
#if defined(__aarch64__) || defined(__arm64__)
  return "arm64";
#elif defined(__x86_64__)
  return "x86_64";
#else
  return "unknown";
#endif
}

}  // namespace

TEST(Smoke, BuildInfo) {
  static_assert(__cplusplus >= 202002L, "uinfer requires C++20");
  const std::string compiler = CompilerName();
  const std::string arch = TargetArch();
  std::printf("uinfer smoke: compiler=%s target=%s\n", compiler.c_str(), arch.c_str());
#ifdef UINFER_FIXTURES_DIR
  std::printf("uinfer smoke: fixtures=%s\n", UINFER_FIXTURES_DIR);
#endif
  EXPECT_FALSE(compiler.empty());
  EXPECT_NE(arch, "unknown");
}
