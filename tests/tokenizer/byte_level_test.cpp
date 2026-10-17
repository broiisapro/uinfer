#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "../../src/tokenizer/internal.h"

namespace {

using uinfer::tokenizer_detail::append_byte_level;
using uinfer::tokenizer_detail::append_inverse_byte_level;
using uinfer::tokenizer_detail::byte_to_unicode;
using uinfer::tokenizer_detail::unicode_to_byte;

}  // namespace

// The byte-to-unicode mapping is the fixed GPT-2 table: bytes 33..126,
// 161..172 and 174..255 map to themselves; the other 68 bytes map to
// U+0100..U+0143 in byte order. This test checks all 256 bytes against an
// independently written rule, not against the table itself.
TEST(Tokenizer, ByteLevelTableExact) {
  std::array<std::uint32_t, 256> expected{};
  std::uint32_t next = 256;
  for (std::uint32_t byte = 0; byte < 256; ++byte) {
    if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
        (byte >= 174 && byte <= 255)) {
      expected[byte] = byte;
    } else {
      expected[byte] = next++;
    }
  }
  ASSERT_EQ(next, 324u);
  for (std::uint32_t byte = 0; byte < 256; ++byte) {
    EXPECT_EQ(byte_to_unicode(static_cast<unsigned char>(byte)), expected[byte])
        << "byte 0x" << std::hex << byte;
    const auto round_trip = unicode_to_byte(expected[byte]);
    ASSERT_TRUE(round_trip.has_value()) << "byte 0x" << std::hex << byte;
    EXPECT_EQ(static_cast<std::uint32_t>(*round_trip), byte);
  }
  EXPECT_EQ(byte_to_unicode(0x00), 0x100u);
  EXPECT_EQ(byte_to_unicode(0x0A), 0x10Au);
  EXPECT_EQ(byte_to_unicode(0x20), 0x120u);
  EXPECT_EQ(byte_to_unicode(0xA0), 0x142u);
  EXPECT_EQ(byte_to_unicode(0xFF), 0xFFu);
  EXPECT_FALSE(unicode_to_byte(0).has_value());
  EXPECT_FALSE(unicode_to_byte(0x1F).has_value());
  EXPECT_FALSE(unicode_to_byte(0xA0).has_value());
  EXPECT_FALSE(unicode_to_byte(0x144).has_value());
}

TEST(Tokenizer, ByteLevelMappingRoundTripsEveryByte) {
  std::string raw;
  for (int byte = 0; byte < 256; ++byte) raw.push_back(static_cast<char>(byte));
  std::string mapped;
  append_byte_level(mapped, raw);
  ASSERT_FALSE(mapped.empty());
  std::string decoded;
  append_inverse_byte_level(decoded, mapped);
  EXPECT_EQ(decoded, raw);
}

TEST(Tokenizer, ByteLevelKnownSpellings) {
  std::string mapped;
  append_byte_level(mapped, " ");
  EXPECT_EQ(mapped, "\u0120");
  mapped.clear();
  append_byte_level(mapped, "\n");
  EXPECT_EQ(mapped, "\u010A");
  mapped.clear();
  append_byte_level(mapped, "\t");
  EXPECT_EQ(mapped, "\u0109");
  mapped.clear();
  append_byte_level(mapped, "\r\n");
  EXPECT_EQ(mapped, "\u010D\u010A");
  mapped.clear();
  append_byte_level(mapped, "hello");
  EXPECT_EQ(mapped, "hello");
}
