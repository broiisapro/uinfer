#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/tokenizer.h>

#include "test_util.h"

namespace {

using tokenizer_test::FixturePath;
using tokenizer_test::SharedTokenizer;

const nlohmann::json& NamedCases() {
  static const nlohmann::json cases = [] {
    std::ifstream input(FixturePath("tokenizer/named_cases.json"));
    if (!input) throw std::runtime_error("cannot open named_cases.json");
    return nlohmann::json::parse(input);
  }();
  return cases;
}

std::vector<std::int32_t> Ids(const nlohmann::json& entry, const char* key) {
  return entry.at(key).get<std::vector<std::int32_t>>();
}

void CheckSimpleSection(const char* section) {
  const auto& tokenizer = SharedTokenizer();
  for (const auto& entry : NamedCases().at(section)) {
    const auto text = entry.at("text").get<std::string>();
    EXPECT_EQ(tokenizer.encode(text), Ids(entry, "ids")) << nlohmann::json(text).dump();
  }
}

}  // namespace

TEST(Tokenizer, CaseInsensitiveContractions) {
  const auto& tokenizer = SharedTokenizer();
  CheckSimpleSection("contractions");
  // The named spellings from the issue, in the exact forms used there.
  EXPECT_EQ(tokenizer.encode("DON'T"), (std::vector<std::int32_t>{84641, 17323}));
  EXPECT_EQ(tokenizer.encode("We'Ll"), (std::vector<std::int32_t>{1654, 91426, 75}));
  EXPECT_EQ(tokenizer.encode("I'M"), (std::vector<std::int32_t>{40, 27603}));
}

TEST(Tokenizer, DigitsSplitIndividually) {
  const auto& tokenizer = SharedTokenizer();
  CheckSimpleSection("digits");
  EXPECT_EQ(tokenizer.encode("2026"), (std::vector<std::int32_t>{17, 15, 17, 21}));
  EXPECT_EQ(tokenizer.encode("2026").size(), 4u);
  EXPECT_EQ(tokenizer.encode("3.14159"), (std::vector<std::int32_t>{18, 13, 16, 19, 16, 20, 24}));
  EXPECT_EQ(tokenizer.encode("3.14159").size(), 7u);
}

TEST(Tokenizer, TrailingWhitespaceLookahead) {
  const auto& tokenizer = SharedTokenizer();
  CheckSimpleSection("trailing_whitespace");
  EXPECT_EQ(tokenizer.encode("a   b"), (std::vector<std::int32_t>{64, 256, 293}));
  EXPECT_EQ(tokenizer.encode("x  \n"), (std::vector<std::int32_t>{87, 2303}));
  // Trailing spaces at end of text stay in one pre-token.
  EXPECT_EQ(tokenizer.encode("trailing   "), (std::vector<std::int32_t>{376, 14277, 262}));
}

TEST(Tokenizer, SpecialTokensNotSplit) {
  const auto& tokenizer = SharedTokenizer();
  for (const auto& entry : NamedCases().at("special_tokens")) {
    const auto text = entry.at("text").get<std::string>();
    const auto special = Ids(entry, "ids_special");
    const auto plain = Ids(entry, "ids_plain");
    EXPECT_EQ(tokenizer.encode(text, true), special) << nlohmann::json(text).dump();
    EXPECT_EQ(tokenizer.encode(text, false), plain) << nlohmann::json(text).dump();
    EXPECT_NE(special, plain) << nlohmann::json(text).dump();
  }
}

TEST(Tokenizer, NfcBeforeSplit) {
  const auto& tokenizer = SharedTokenizer();
  for (const auto& entry : NamedCases().at("nfc_before_split")) {
    const auto text = entry.at("text").get<std::string>();
    const auto nfc = entry.at("nfc").get<std::string>();
    const auto ids = Ids(entry, "ids");
    EXPECT_EQ(tokenizer.encode(text), ids) << nlohmann::json(text).dump();
    EXPECT_EQ(tokenizer.encode(nfc), ids) << nlohmann::json(nfc).dump();
  }
}

TEST(Tokenizer, EncodesWikitextExcerpt) {
  const auto& tokenizer = SharedTokenizer();
  std::ifstream manifest_input(FixturePath("wikitext2_test_excerpt.manifest.json"));
  ASSERT_TRUE(manifest_input.good());
  const auto manifest = nlohmann::json::parse(manifest_input);
  const auto total_tokens = manifest.at("total_tokens").get<std::int64_t>();

  std::ifstream text_input(FixturePath("wikitext2_test_excerpt.txt"), std::ios::binary);
  ASSERT_TRUE(text_input.good());
  const std::string text((std::istreambuf_iterator<char>(text_input)),
                         std::istreambuf_iterator<char>());

  const auto start = std::chrono::steady_clock::now();
  const auto ids = tokenizer.encode(text);
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::cout << "[  timing  ] wikitext2_test_excerpt.txt: " << ids.size() << " tokens in "
            << elapsed_ms << " ms"
            << (elapsed_ms < 200.0 ? " (within the 200 ms release target)"
                                   : " (over the 200 ms release target)")
            << std::endl;

  EXPECT_EQ(static_cast<std::int64_t>(ids.size()), total_tokens);
}
