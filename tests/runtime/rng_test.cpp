#include <uinfer/rng.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

namespace {

// First 1,000 u64 outputs and doubles for seeds 0, 1, 42 and 2^63+5, produced
// by python/uinfer_validate/rng_reference.py. Doubles come from a fresh
// generator so they follow the u64 stream element by element.
const nlohmann::json& ReferenceFixture() {
  static const nlohmann::json fixture = [] {
    const std::string path = std::string(UINFER_FIXTURES_DIR) + "/runtime/rng_reference.json";
    std::ifstream stream(path);
    if (!stream) {
      throw std::runtime_error("cannot open " + path);
    }
    return nlohmann::json::parse(stream);
  }();
  return fixture;
}

}  // namespace

TEST(Rng, MatchesReferenceSequence) {
  const nlohmann::json& fixture = ReferenceFixture();
  ASSERT_EQ(fixture.at("count"), 1000);
  const nlohmann::json& sequences = fixture.at("sequences");
  ASSERT_EQ(sequences.size(), 4u);

  for (const nlohmann::json& sequence : sequences) {
    const uint64_t seed = std::stoull(sequence.at("seed").get<std::string>());
    const nlohmann::json& words = sequence.at("u64");
    const nlohmann::json& doubles = sequence.at("doubles");
    ASSERT_EQ(words.size(), 1000u);
    ASSERT_EQ(doubles.size(), 1000u);

    uinfer::Rng u64_stream(seed);
    uinfer::Rng double_stream(seed);
    for (size_t i = 0; i < words.size(); ++i) {
      ASSERT_EQ(u64_stream.next_u64(), words[i].get<uint64_t>())
          << "seed " << seed << ", u64 index " << i;
      ASSERT_EQ(double_stream.next_double(), doubles[i].get<double>())
          << "seed " << seed << ", double index " << i;
    }
  }
}
