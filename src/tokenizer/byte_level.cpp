#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "internal.h"

namespace uinfer::tokenizer_detail {
namespace {

struct ByteLevelTables {
  std::array<std::uint32_t, 256> byte_to_unicode{};
  std::array<std::int32_t, kByteLevelTableSize> unicode_to_byte{};

  constexpr ByteLevelTables() {
    unicode_to_byte.fill(-1);
    std::uint32_t next = 256;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
      std::uint32_t mapped;
      if ((byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
          (byte >= 174 && byte <= 255)) {
        mapped = byte;
      } else {
        mapped = next++;
      }
      byte_to_unicode[byte] = mapped;
      unicode_to_byte[mapped] = static_cast<std::int32_t>(byte);
    }
  }
};

constexpr ByteLevelTables kTables{};

void append_utf8(std::string& out, std::uint32_t codepoint) {
  if (codepoint < 0x80) {
    out.push_back(static_cast<char>(codepoint));
  } else if (codepoint < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
    out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
  } else if (codepoint < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
    out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
    out.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
  }
}

// Decodes the next UTF-8 code point; returns its length (1..4) and sets
// `codepoint`. Invalid bytes decode as kInvalidCodepoint with length 1.
std::size_t next_codepoint(std::string_view text, std::size_t pos, std::uint32_t& codepoint) {
  const auto lead = static_cast<unsigned char>(text[pos]);
  if (lead < 0x80) {
    codepoint = lead;
    return 1;
  }
  std::size_t length = 0;
  std::uint32_t value = 0;
  if ((lead & 0xE0) == 0xC0) {
    length = 2;
    value = lead & 0x1F;
  } else if ((lead & 0xF0) == 0xE0) {
    length = 3;
    value = lead & 0x0F;
  } else if ((lead & 0xF8) == 0xF0) {
    length = 4;
    value = lead & 0x07;
  } else {
    codepoint = kInvalidCodepoint;
    return 1;
  }
  if (pos + length > text.size()) {
    codepoint = kInvalidCodepoint;
    return 1;
  }
  for (std::size_t index = 1; index < length; ++index) {
    const auto continuation = static_cast<unsigned char>(text[pos + index]);
    if ((continuation & 0xC0) != 0x80) {
      codepoint = kInvalidCodepoint;
      return 1;
    }
    value = (value << 6) | (continuation & 0x3F);
  }
  codepoint = value;
  return length;
}

}  // namespace

std::size_t decode_codepoint(std::string_view text, std::size_t pos, std::uint32_t& codepoint) {
  return next_codepoint(text, pos, codepoint);
}

std::uint32_t byte_to_unicode(unsigned char byte) { return kTables.byte_to_unicode[byte]; }

std::optional<unsigned char> unicode_to_byte(std::uint32_t codepoint) {
  if (codepoint >= kByteLevelTableSize) return std::nullopt;
  const auto byte = kTables.unicode_to_byte[codepoint];
  if (byte < 0) return std::nullopt;
  return static_cast<unsigned char>(byte);
}

void append_byte_level(std::string& out, std::string_view raw) {
  out.reserve(out.size() + 2 * raw.size());
  for (const char byte : raw) {
    append_utf8(out, byte_to_unicode(static_cast<unsigned char>(byte)));
  }
}

void append_inverse_byte_level(std::string& out, std::string_view token_text) {
  out.reserve(out.size() + token_text.size());
  std::size_t pos = 0;
  while (pos < token_text.size()) {
    std::uint32_t codepoint = 0;
    pos += next_codepoint(token_text, pos, codepoint);
    const auto byte = unicode_to_byte(codepoint);
    if (byte.has_value()) {
      out.push_back(static_cast<char>(*byte));
    } else {
      // U+FFFD replacement character keeps decode total without inventing
      // bytes for a malformed vocabulary entry.
      append_utf8(out, 0xFFFD);
    }
  }
}

}  // namespace uinfer::tokenizer_detail

namespace uinfer {

std::string Tokenizer::decode(std::span<const int32_t>) const {
  throw Error("not implemented: uinfer::Tokenizer::decode");
}

}  // namespace uinfer
