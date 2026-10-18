#include <array>
#include <cstdio>
#include <string>

#include <gtest/gtest.h>

namespace {

// Runs the microbenchmark binary with --benchmark_list_tests only: it lists the
// registered benchmarks without running any of them, so this stays a cheap
// smoke test that keeps the benchmark binary from rotting (benchmarks are
// never executed in CI).
std::string ListBenchmarks() {
  const std::string command =
      std::string("\"") + UINFER_BIN_DIR + "/uinfer_micro_bench\" --benchmark_list_tests";
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    return {};
  }
  std::string output;
  std::array<char, 4096> buffer{};
  while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
    output += buffer.data();
  }
  if (pclose(pipe) != 0) {
    return {};
  }
  return output;
}

}  // namespace

TEST(MicroBench, ListsBenchmarks) {
  const std::string listing = ListBenchmarks();
  ASSERT_FALSE(listing.empty());
  EXPECT_NE(listing.find("gemv_f32/"), std::string::npos) << listing;
  EXPECT_NE(listing.find("gemv_int8/"), std::string::npos) << listing;
  EXPECT_NE(listing.find("gemm_f32/"), std::string::npos) << listing;
  EXPECT_NE(listing.find("gemm_int8/"), std::string::npos) << listing;
  EXPECT_NE(listing.find("896x896"), std::string::npos) << listing;
  EXPECT_NE(listing.find("151936x896"), std::string::npos) << listing;
  EXPECT_NE(listing.find("t4"), std::string::npos) << listing;
}
