// Runs every fuzz target once over its starting files, in every normal build, so
// that the targets keep working. Each of these files is valid. Making damaged ones
// is the nightly job's part, and an input that broke a reader becomes a test of
// that reader.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "targets.h"

namespace {

struct Target {
  const char* name;
  bool (*run)(uinfer_fuzz::Input);
};

class FuzzCorpus : public testing::TestWithParam<Target> {};

TEST_P(FuzzCorpus, AcceptsEveryStartingFile) {
  size_t inputs = 0;
  for (const auto& entry : std::filesystem::directory_iterator(
           std::filesystem::path(UINFER_FUZZ_CORPUS_DIR) / GetParam().name)) {
    SCOPED_TRACE(entry.path().string());
    std::ifstream stream(entry.path(), std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(stream),
                                  std::istreambuf_iterator<char>()};
    ASSERT_FALSE(bytes.empty());
    EXPECT_TRUE(GetParam().run({reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()}));
    ++inputs;
  }
  EXPECT_GT(inputs, 0u);
}

INSTANTIATE_TEST_SUITE_P(Targets, FuzzCorpus,
                         testing::Values(Target{"safetensors", uinfer_fuzz::fuzz_safetensors},
                                         Target{"config", uinfer_fuzz::fuzz_config},
                                         Target{"tokenizer", uinfer_fuzz::fuzz_tokenizer},
                                         Target{"uinfer", uinfer_fuzz::fuzz_uinfer},
                                         Target{"npy", uinfer_fuzz::fuzz_npy},
                                         Target{"server", uinfer_fuzz::fuzz_server}),
                         [](const auto& info) { return std::string(info.param.name); });

}  // namespace
