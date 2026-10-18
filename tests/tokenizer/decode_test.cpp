#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include <uinfer/error.h>

#include "../../src/tokenizer/internal.h"
#include "test_util.h"

namespace {

using tokenizer_test::LoadCorpus;
using tokenizer_test::SharedTokenizer;

std::string Decode(const uinfer::Tokenizer& tokenizer, std::vector<std::int32_t> ids) {
  return tokenizer.decode(ids);
}

}  // namespace

// decode(encode(s)) must equal the NFC-normalized input for every committed
// golden and fuzz string (special tokens decode to their literal text).
TEST(Tokenizer, DecodeRoundTripNfc) {
  const auto& tokenizer = SharedTokenizer();
  std::size_t mismatches = 0;
  std::string report;
  for (const char* name : {"tokenizer/golden.jsonl", "tokenizer/fuzz.jsonl"}) {
    for (const auto& record : LoadCorpus(name)) {
      const std::string expected = uinfer::tokenizer_detail::nfc_normalize(record.text);
      const std::string actual = tokenizer.decode(tokenizer.encode(record.text));
      if (actual == expected) continue;
      if (mismatches < 5) {
        report += "\n  text     = " + nlohmann::json(record.text).dump();
        report += "\n  expected = " + nlohmann::json(expected).dump();
        report += "\n  actual   = " + nlohmann::json(actual).dump();
      }
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0u) << "round-trip mismatches:" << report;
}

TEST(Tokenizer, DecodeInvertsByteLevelEncoding) {
  const auto& tokenizer = SharedTokenizer();
  EXPECT_EQ(Decode(tokenizer, {}), "");
  EXPECT_EQ(Decode(tokenizer, {9707, 11, 220, 99489, 0}), "Hello, \u4e16\u754c!");
  EXPECT_EQ(Decode(tokenizer, {15007, 944}), "don't");
  // A single character whose bytes span two tokens.
  EXPECT_EQ(Decode(tokenizer, {128229, 222}), "\u2e80");
  EXPECT_EQ(Decode(tokenizer, {150824, 238}), "\ua4d0");
}

TEST(Tokenizer, DecodeSpecialTokensToLiteralText) {
  const auto& tokenizer = SharedTokenizer();
  EXPECT_EQ(Decode(tokenizer, {151643}), "<|endoftext|>");
  EXPECT_EQ(Decode(tokenizer, {151644, 872, 151645}), "<|im_start|>user<|im_end|>");
  EXPECT_EQ(Decode(tokenizer, {151643, 151644, 151645, 151664}),
            "<|endoftext|><|im_start|><|im_end|><|file_sep|>");
}

TEST(Tokenizer, DecodeRejectsUnknownIds) {
  const auto& tokenizer = SharedTokenizer();
  EXPECT_THROW(Decode(tokenizer, {-1}), uinfer::Error);
  EXPECT_THROW(Decode(tokenizer, {151936}), uinfer::Error);
  EXPECT_THROW(Decode(tokenizer, {9707, 200000}), uinfer::Error);
}

TEST(Tokenizer, DecodeReplacesInvalidBytes) {
  const auto tokenizer =
      tokenizer_test::LoadTokenizerJson(tokenizer_test::MinimalTokenizerJson("{\"\u00c3\":0}"));
  // The token's raw byte 0xC3 alone is an incomplete sequence.
  EXPECT_EQ(Decode(tokenizer, {0}), "\uFFFD");
}
