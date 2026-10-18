#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include <array>
#include <cstdint>
#include <optional>
#include <span>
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

// Continuation byte checks for a lead with `needed` following bytes, with the
// first continuation restricted to [first_low, first_high].
Utf8Step CheckSequence(std::string_view bytes, std::size_t pos, std::size_t needed,
                       unsigned char first_low, unsigned char first_high) {
  if (pos + 1 >= bytes.size()) return {Utf8Kind::kIncomplete, bytes.size() - pos};
  const auto first = static_cast<unsigned char>(bytes[pos + 1]);
  if (first < first_low || first > first_high) return {Utf8Kind::kInvalid, 1};
  for (std::size_t offset = 2; offset <= needed; ++offset) {
    if (pos + offset >= bytes.size()) return {Utf8Kind::kIncomplete, bytes.size() - pos};
    const auto continuation = static_cast<unsigned char>(bytes[pos + offset]);
    if ((continuation & 0xC0) != 0x80) return {Utf8Kind::kInvalid, offset};
  }
  return {Utf8Kind::kComplete, needed + 1};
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

void append_codepoint(std::string& out, std::uint32_t codepoint) {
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

void append_byte_level(std::string& out, std::string_view raw) {
  out.reserve(out.size() + 2 * raw.size());
  for (const char byte : raw) {
    append_codepoint(out, byte_to_unicode(static_cast<unsigned char>(byte)));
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
      append_codepoint(out, 0xFFFD);
    }
  }
}

Utf8Step classify_utf8(std::string_view bytes, std::size_t pos) {
  const auto lead = static_cast<unsigned char>(bytes[pos]);
  if (lead < 0x80) return {Utf8Kind::kComplete, 1};
  if (lead < 0xC2) return {Utf8Kind::kInvalid, 1};  // stray continuation or overlong lead
  if (lead <= 0xDF) return CheckSequence(bytes, pos, 1, 0x80, 0xBF);
  if (lead <= 0xEF) {
    const auto low = lead == 0xE0 ? 0xA0 : 0x80;
    const auto high = lead == 0xED ? 0x9F : 0xBF;
    return CheckSequence(bytes, pos, 2, low, high);
  }
  if (lead <= 0xF4) {
    const auto low = lead == 0xF0 ? 0x90 : 0x80;
    const auto high = lead == 0xF4 ? 0x8F : 0xBF;
    return CheckSequence(bytes, pos, 3, low, high);
  }
  return {Utf8Kind::kInvalid, 1};  // 0xF5..0xFF can never start a sequence
}

void append_utf8_lossy(std::string& out, std::string_view bytes) {
  std::size_t pos = 0;
  while (pos < bytes.size()) {
    const auto step = classify_utf8(bytes, pos);
    if (step.kind == Utf8Kind::kComplete) {
      out.append(bytes.substr(pos, step.length));
    } else {
      // Invalid and incomplete units both become one replacement character
      // (substitution of maximal subparts).
      append_codepoint(out, 0xFFFD);
    }
    pos += step.length;
  }
}

std::string_view token_text(const VocabIndex& vocab, std::int32_t id) {
  if (id < 0 || static_cast<std::size_t>(id) >= vocab.id_to_token.size() ||
      vocab.id_to_token[static_cast<std::size_t>(id)].empty()) {
    throw Error("uinfer::Tokenizer: unknown token id " + std::to_string(id));
  }
  return vocab.id_to_token[static_cast<std::size_t>(id)];
}

}  // namespace uinfer::tokenizer_detail

namespace uinfer {

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
  std::string bytes;
  for (const auto id : ids) {
    tokenizer_detail::append_inverse_byte_level(bytes,
                                                tokenizer_detail::token_text(impl_->vocab, id));
  }
  std::string text;
  tokenizer_detail::append_utf8_lossy(text, bytes);
  return text;
}

}  // namespace uinfer
