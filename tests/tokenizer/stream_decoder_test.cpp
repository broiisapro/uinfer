#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include <utf8proc.h>

#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include "test_util.h"

namespace {

using tokenizer_test::LoadTokenizerJson;
using tokenizer_test::MinimalTokenizerJson;
using tokenizer_test::SharedTokenizer;

bool IsValidUtf8(const std::string& text) {
  const auto* cursor = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
  utf8proc_ssize_t remaining = static_cast<utf8proc_ssize_t>(text.size());
  while (remaining > 0) {
    utf8proc_int32_t codepoint = 0;
    const auto consumed = utf8proc_iterate(cursor, remaining, &codepoint);
    if (consumed < 0) return false;
    cursor += consumed;
    remaining -= consumed;
  }
  return true;
}

}  // namespace

// Feeds emoji (incl. ZWJ), CJK, mixed text and strings whose characters span
// several tokens one id at a time; every returned chunk must be valid UTF-8
// and the concatenation must equal decode() of all ids.
TEST(StreamDecoder, SplitsMultibyteUtf8) {
  const auto& tokenizer = SharedTokenizer();
  const std::vector<std::string> texts = {
      "\U0001f600",
      "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
      "\U0001f3f3\ufe0f\u200d\U0001f308",
      "\U0001f44d\U0001f3fd",
      "\u4e16\u754c",
      "\u65e5\u672c\u8a9e",
      "\ud55c\uad6d\uc5b4",
      "\u0645\u0631\u062d\u0628\u0627",
      "\u0928\u092e\u0938\u094d\u0924\u0947",
      "mixed \U0001f600 \u4e2d\u6587 ABC",
      "Hello, \u4e16\u754c!",
      "\u2e80",
      "\ua4d0",
      "\u0f70",
      "caf\u00e9 e\u0301",
      "don't <|endoftext|>\n\n",
      "\r\n\t  ",
      "",
  };
  for (const auto& text : texts) {
    const auto ids = tokenizer.encode(text);
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    std::string streamed;
    std::size_t empty_chunks = 0;
    for (const auto id : ids) {
      const std::string chunk = decoder.push(id);
      EXPECT_TRUE(IsValidUtf8(chunk)) << "invalid chunk for " << nlohmann::json(text).dump();
      if (chunk.empty()) ++empty_chunks;
      streamed += chunk;
    }
    const std::string tail = decoder.flush();
    EXPECT_TRUE(IsValidUtf8(tail)) << "invalid flush for " << nlohmann::json(text).dump();
    streamed += tail;
    EXPECT_EQ(streamed, tokenizer.decode(ids)) << nlohmann::json(text).dump();
    // U+2E80 needs two tokens; the first must be held back.
    if (text == "\u2e80") EXPECT_GE(empty_chunks, 1u);
  }
}

TEST(StreamDecoder, FlushReturnsPartialTail) {
  // Vocab: 0 = byte 0xC3, 1 = byte 0xA9, 2 = their merge (C3 A9 = "é"),
  // 3 = byte 0xE4, 4 = byte 0xB8, 5 = their merge (E4 B8), 6 = byte 0x80.
  const auto tokenizer = LoadTokenizerJson(MinimalTokenizerJson(
      "{\"\u00c3\":0,\"\u00a9\":1,\"\u00c3\u00a9\":2,\"\u00e4\":3,\"\u00b8\":4,"
      "\"\u00e4\u00b8\":5,\"\u0122\":6}",
      "[[\"\u00c3\",\"\u00a9\"],[\"\u00e4\",\"\u00b8\"]]"));

  // A lone lead byte is held back and comes out as U+FFFD on flush.
  {
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    EXPECT_EQ(decoder.push(0), "");
    EXPECT_EQ(decoder.flush(), "\uFFFD");
    EXPECT_EQ(decoder.flush(), "");
    // The decoder is usable again after flush.
    EXPECT_EQ(decoder.push(0), "");
    EXPECT_EQ(decoder.flush(), "\uFFFD");
  }

  // A complete character split across two tokens is held until the last byte.
  {
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    EXPECT_EQ(decoder.push(0), "");
    EXPECT_EQ(decoder.push(1), "\u00e9");
    EXPECT_EQ(decoder.flush(), "");
  }

  // The merged token decodes the same character in one push.
  {
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    EXPECT_EQ(decoder.push(2), "\u00e9");
    EXPECT_EQ(decoder.flush(), "");
  }

  // A three-byte character (E4 B8 80 = U+4E00) across three tokens.
  {
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    EXPECT_EQ(decoder.push(3), "");
    EXPECT_EQ(decoder.push(4), "");
    EXPECT_EQ(decoder.push(6), "\u4e00");
    EXPECT_EQ(decoder.flush(), "");
  }

  // An invalid continuation flushes the invalid unit and keeps the new partial.
  {
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    EXPECT_EQ(decoder.push(0), "");
    EXPECT_EQ(decoder.push(5), "\uFFFD");
    EXPECT_EQ(decoder.flush(), "\uFFFD");
  }
}

TEST(StreamDecoder, MatchesDecodeForSplitCharacters) {
  const auto& tokenizer = SharedTokenizer();
  const std::vector<std::vector<std::int32_t>> streams = {
      {128229, 222},
      {150824, 238},
      {151643, 128229, 222, 151644},
      {9707, 128229, 222, 0},
  };
  for (const auto& ids : streams) {
    uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
    std::string streamed;
    for (const auto id : ids) streamed += decoder.push(id);
    streamed += decoder.flush();
    EXPECT_EQ(streamed, tokenizer.decode(ids)) << nlohmann::json(ids).dump();
  }
}

TEST(StreamDecoder, PushRejectsUnknownIds) {
  const auto& tokenizer = SharedTokenizer();
  uinfer::Tokenizer::StreamDecoder decoder(tokenizer);
  EXPECT_THROW(decoder.push(-1), uinfer::Error);
  EXPECT_THROW(decoder.push(151999), uinfer::Error);
  EXPECT_EQ(decoder.flush(), "");
}
