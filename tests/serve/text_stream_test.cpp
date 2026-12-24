#include "../../src/serve/text_stream.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <uinfer/error.h>

#include "support.h"

namespace {

using uinfer::serving::TextStream;

struct Result {
  std::vector<std::string> pieces;  // One for each token, and the rest.
  bool stopped = false;
};

// One token for each byte, so that every text is cut at every place.
Result RunBytes(const std::string& text, const std::vector<std::string>& stops) {
  static const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer();
  TextStream stream(tokenizer, stops);
  Result result;
  for (const char byte : text) {
    // Any byte is a token of its own, but alone it may not be valid UTF-8.
    std::vector<int32_t> ids = tokenizer.encode(std::string(1, byte));
    if (static_cast<unsigned char>(byte) >= 0x80) {
      const bool lead = static_cast<unsigned char>(byte) >= 0xc0;
      const std::string pair = lead ? std::string{byte, '\xa9'} : std::string{'\xc3', byte};
      ids = {tokenizer.encode(pair)[lead ? 0 : 1]};
    }
    EXPECT_EQ(ids.size(), 1u);
    result.pieces.push_back(stream.push(ids[0]));
  }
  result.pieces.push_back(stream.finish());
  result.stopped = stream.stopped();
  return result;
}

}  // namespace

TEST(TextStream, SendsEachCharacterWhenItIsComplete) {
  const Result result = RunBytes("a\u00e9b", {});
  EXPECT_EQ(result.pieces, (std::vector<std::string>{"a", "", "\u00e9", "b", ""}));
  EXPECT_FALSE(result.stopped);
  // A character that never ends is shown as a replacement, as uinfer chat does.
  EXPECT_EQ(RunBytes("a\xc3", {}).pieces, (std::vector<std::string>{"a", "", "\ufffd"}));
}

TEST(TextStream, StopTextIsNeverSent) {
  const Result result = RunBytes("one END two", {"END"});
  EXPECT_EQ(result.pieces,
            (std::vector<std::string>{"o", "n", "e", " ", "", "", "", "", "", "", "", ""}));
  EXPECT_TRUE(result.stopped);
}

TEST(TextStream, TextThatOnlyLooksLikeAStopIsSentLater) {
  const Result result = RunBytes("aENENDb", {"ENDE"});
  EXPECT_EQ(result.pieces, (std::vector<std::string>{"a", "", "", "EN", "", "", "ENDb", ""}));
  EXPECT_FALSE(result.stopped);
  // The answer ends before the stop text is complete.
  EXPECT_EQ(RunBytes("aEN", {"END"}).pieces, (std::vector<std::string>{"a", "", "", "EN"}));
}

TEST(TextStream, TheFirstOfSeveralStopsCounts) {
  EXPECT_EQ(RunBytes("abcd", {"xyz", "cd", "bc"}).pieces,
            (std::vector<std::string>{"a", "", "", "", ""}));
  EXPECT_EQ(RunBytes("a\u00e9b", {"\u00e9"}).pieces,
            (std::vector<std::string>{"a", "", "", "", ""}));
}

TEST(TextStream, AnIdWithoutTextIsAnError) {
  const uinfer::Tokenizer tokenizer = uinfer::test::TinyTokenizer(256);
  TextStream stream(tokenizer, {});
  EXPECT_THROW(stream.push(300), uinfer::Error);
}
