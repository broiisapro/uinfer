#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <utf8proc.h>

#include "internal.h"

namespace uinfer::tokenizer_detail {

namespace {

bool IsWhiteSpace(std::uint32_t codepoint) {
  switch (codepoint) {
    case 0x09:
    case 0x0A:
    case 0x0B:
    case 0x0C:
    case 0x0D:
    case 0x20:
    case 0x85:
    case 0xA0:
    case 0x1680:
    case 0x2028:
    case 0x2029:
    case 0x202F:
    case 0x205F:
    case 0x3000:
      return true;
    default:
      return codepoint >= 0x2000 && codepoint <= 0x200A;
  }
}

bool IsLetter(std::uint32_t codepoint) {
  if (codepoint == kInvalidCodepoint) return false;
  switch (utf8proc_category(static_cast<utf8proc_int32_t>(codepoint))) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
      return true;
    default:
      return false;
  }
}

bool IsNumber(std::uint32_t codepoint) {
  if (codepoint == kInvalidCodepoint) return false;
  switch (utf8proc_category(static_cast<utf8proc_int32_t>(codepoint))) {
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
      return true;
    default:
      return false;
  }
}

bool IsCarriageReturnOrLineFeed(std::uint32_t codepoint) {
  return codepoint == '\r' || codepoint == '\n';
}

// `[^\s\p{L}\p{N}]`: everything that is not whitespace, a letter or a number.
// Invalid bytes count as "other" so they still tile the text.
bool IsOtherClass(std::uint32_t codepoint) {
  return !IsWhiteSpace(codepoint) && !IsLetter(codepoint) && !IsNumber(codepoint);
}

// ASCII letter case folding, plus the one multi-script simple case fold the
// Rust regex crate applies here: U+017F (long s) folds to 's'.
char FoldLetter(std::uint32_t codepoint) {
  if (codepoint >= 'A' && codepoint <= 'Z') return static_cast<char>(codepoint - 'A' + 'a');
  if (codepoint >= 'a' && codepoint <= 'z') return static_cast<char>(codepoint);
  if (codepoint == 0x017F) return 's';
  return '\0';
}

// Matches alternative 1, `(?i:'s|'t|'re|'ve|'m|'ll|'d)`, at `pos`; returns the
// match length in bytes or 0. Sub-alternatives are tried in pattern order.
std::size_t MatchContraction(std::string_view text, std::size_t pos) {
  static constexpr std::string_view kSuffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
  if (pos >= text.size()) return 0;
  std::uint32_t codepoint = 0;
  const std::size_t apostrophe_length = decode_codepoint(text, pos, codepoint);
  if (codepoint != '\'') return 0;
  for (const auto suffix : kSuffixes) {
    std::size_t cursor = pos + apostrophe_length;
    std::size_t matched = 0;
    bool ok = true;
    while (matched < suffix.size()) {
      if (cursor >= text.size()) {
        ok = false;
        break;
      }
      std::uint32_t letter = 0;
      const std::size_t length = decode_codepoint(text, cursor, letter);
      if (FoldLetter(letter) != suffix[matched]) {
        ok = false;
        break;
      }
      cursor += length;
      ++matched;
    }
    if (ok) return cursor - pos;
  }
  return 0;
}

// End of the maximal whitespace run starting at `pos`.
std::size_t WhitespaceRunEnd(std::string_view text, std::size_t pos) {
  std::size_t cursor = pos;
  while (cursor < text.size()) {
    std::uint32_t codepoint = 0;
    const std::size_t length = decode_codepoint(text, cursor, codepoint);
    if (!IsWhiteSpace(codepoint)) break;
    cursor += length;
  }
  return cursor;
}

utf8proc_propval_t CombiningClass(utf8proc_int32_t codepoint) {
  return utf8proc_get_property(codepoint)->combining_class;
}

// Canonical ordering: each run of marks with a combining class other than 0 goes
// in the order of the classes, and marks of the same class keep their order.
void SortCombiningMarks(std::vector<utf8proc_int32_t>& codepoints) {
  const auto by_class = [](utf8proc_int32_t a, utf8proc_int32_t b) {
    return CombiningClass(a) < CombiningClass(b);
  };
  const auto is_mark = [](utf8proc_int32_t codepoint) { return CombiningClass(codepoint) != 0; };
  auto begin = std::find_if(codepoints.begin(), codepoints.end(), is_mark);
  while (begin != codepoints.end()) {
    const auto end = std::find_if_not(begin, codepoints.end(), is_mark);
    if (!std::is_sorted(begin, end, by_class)) {
      std::stable_sort(begin, end, by_class);
    }
    begin = std::find_if(end, codepoints.end(), is_mark);
  }
}

}  // namespace

std::vector<std::pair<std::size_t, std::size_t>> split_pretokens(std::string_view text) {
  std::vector<std::pair<std::size_t, std::size_t>> pieces;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::uint32_t codepoint = 0;
    const std::size_t length = decode_codepoint(text, pos, codepoint);

    // Alternative 1: case-insensitive contractions.
    if (codepoint == '\'') {
      const std::size_t contraction = MatchContraction(text, pos);
      if (contraction > 0) {
        pieces.emplace_back(pos, pos + contraction);
        pos += contraction;
        continue;
      }
    }

    // Alternative 2: `[^\r\n\p{L}\p{N}]?\p{L}+`.
    {
      std::size_t letters_start = SIZE_MAX;
      if (IsLetter(codepoint)) {
        letters_start = pos;
      } else if (!IsCarriageReturnOrLineFeed(codepoint) && !IsNumber(codepoint) &&
                 pos + length < text.size()) {
        std::uint32_t next = 0;
        decode_codepoint(text, pos + length, next);
        if (IsLetter(next)) letters_start = pos + length;
      }
      if (letters_start != SIZE_MAX) {
        std::size_t end = letters_start;
        while (end < text.size()) {
          std::uint32_t letter = 0;
          const std::size_t letter_length = decode_codepoint(text, end, letter);
          if (!IsLetter(letter)) break;
          end += letter_length;
        }
        pieces.emplace_back(pos, end);
        pos = end;
        continue;
      }
    }

    // Alternative 3: `\p{N}` (exactly one digit).
    if (IsNumber(codepoint)) {
      pieces.emplace_back(pos, pos + length);
      pos += length;
      continue;
    }

    // Alternative 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`.
    {
      std::size_t run_start = 0;
      bool has_class = false;
      if (IsOtherClass(codepoint)) {
        run_start = pos;
        has_class = true;
      } else if (codepoint == ' ' && pos + length < text.size()) {
        std::uint32_t next = 0;
        decode_codepoint(text, pos + length, next);
        if (IsOtherClass(next)) {
          run_start = pos;
          has_class = true;
        }
      }
      if (has_class) {
        std::size_t end = pos;
        if (codepoint == ' ') end += length;
        while (end < text.size()) {
          std::uint32_t other = 0;
          const std::size_t other_length = decode_codepoint(text, end, other);
          if (!IsOtherClass(other)) break;
          end += other_length;
        }
        while (end < text.size()) {
          std::uint32_t newline = 0;
          const std::size_t newline_length = decode_codepoint(text, end, newline);
          if (!IsCarriageReturnOrLineFeed(newline)) break;
          end += newline_length;
        }
        pieces.emplace_back(run_start, end);
        pos = end;
        continue;
      }
    }

    // Alternative 5: `\s*[\r\n]+`; the match ends after the last CR/LF.
    if (IsWhiteSpace(codepoint)) {
      const std::size_t run_end = WhitespaceRunEnd(text, pos);
      std::size_t last_newline_end = 0;
      std::size_t cursor = pos;
      while (cursor < run_end) {
        std::uint32_t whitespace = 0;
        const std::size_t whitespace_length = decode_codepoint(text, cursor, whitespace);
        if (IsCarriageReturnOrLineFeed(whitespace)) last_newline_end = cursor + whitespace_length;
        cursor += whitespace_length;
      }
      if (last_newline_end > pos) {
        pieces.emplace_back(pos, last_newline_end);
        pos = last_newline_end;
        continue;
      }

      // Alternative 6: `\s+(?!\S)`; leave the last whitespace for the next
      // word, unless the run reaches the end of the text.
      std::size_t match_end = run_end;
      if (run_end < text.size()) {
        std::size_t last_start = pos;
        std::size_t cursor2 = pos;
        while (cursor2 < run_end) {
          std::uint32_t whitespace = 0;
          const std::size_t whitespace_length = decode_codepoint(text, cursor2, whitespace);
          (void)whitespace;
          last_start = cursor2;
          cursor2 += whitespace_length;
        }
        match_end = last_start;
      }
      if (match_end > pos) {
        pieces.emplace_back(pos, match_end);
        pos = match_end;
        continue;
      }
    }

    // Alternative 7: `\s+`.
    if (IsWhiteSpace(codepoint)) {
      const std::size_t run_end = WhitespaceRunEnd(text, pos);
      pieces.emplace_back(pos, run_end);
      pos = run_end;
      continue;
    }

    // Defensive: every code point is a letter, a number, whitespace or
    // "other", so this is unreachable for valid input.
    pieces.emplace_back(pos, pos + length);
    pos += length;
  }
  return pieces;
}

std::string nfc_normalize(std::string_view text) {
  if (text.empty()) return {};
  // The steps of utf8proc_map, except for the order of the combining marks: it
  // swaps neighbours, which takes minutes for a long run of marks in a bad order.
  constexpr auto kOptions = static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE);
  constexpr int kMaxDecomposed = 32;  // Of one code point; NFC needs 4.
  std::vector<utf8proc_int32_t> codepoints;
  codepoints.reserve(text.size() + 1);
  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(text.data());
  const auto size = static_cast<utf8proc_ssize_t>(text.size());
  int boundary_class = 0;
  for (utf8proc_ssize_t pos = 0; pos < size;) {
    utf8proc_int32_t codepoint = 0;
    const utf8proc_ssize_t length = utf8proc_iterate(bytes + pos, size - pos, &codepoint);
    if (length <= 0 || codepoint < 0) return std::string(text);  // Not UTF-8.
    pos += length;
    utf8proc_int32_t parts[kMaxDecomposed];
    const utf8proc_ssize_t count =
        utf8proc_decompose_char(codepoint, parts, kMaxDecomposed, kOptions, &boundary_class);
    if (count < 0 || count > kMaxDecomposed) return std::string(text);
    codepoints.insert(codepoints.end(), parts, parts + count);
  }
  SortCombiningMarks(codepoints);

  // Composes in place and writes UTF-8 over the code points, with a zero behind it.
  const auto count = static_cast<utf8proc_ssize_t>(codepoints.size());
  codepoints.push_back(0);
  const utf8proc_ssize_t written = utf8proc_reencode(codepoints.data(), count, kOptions);
  if (written < 0) return std::string(text);
  return {reinterpret_cast<const char*>(codepoints.data()), static_cast<std::size_t>(written)};
}

}  // namespace uinfer::tokenizer_detail

namespace uinfer {

std::vector<int32_t> Tokenizer::encode(std::string_view utf8, bool parse_special) const {
  const std::string normalized = tokenizer_detail::nfc_normalize(utf8);
  std::vector<int32_t> ids;

  const auto encode_segment = [this, &ids](std::string_view segment) {
    for (const auto& [begin, end] : tokenizer_detail::split_pretokens(segment)) {
      std::string mapped;
      tokenizer_detail::append_byte_level(mapped, segment.substr(begin, end - begin));
      std::vector<int32_t> word_ids;
      {
        const std::lock_guard<std::mutex> lock(impl_->word_cache_mutex);
        const auto it = impl_->word_cache.find(mapped);
        if (it != impl_->word_cache.end()) {
          word_ids = it->second;
        }
      }
      if (word_ids.empty()) {
        word_ids = tokenizer_detail::bpe_tokenize(impl_->vocab, impl_->merges, mapped);
        if (mapped.size() <= tokenizer_detail::kMaxCachedWordBytes) {
          const std::lock_guard<std::mutex> lock(impl_->word_cache_mutex);
          if (impl_->word_cache.size() < tokenizer_detail::kMaxCachedWords) {
            impl_->word_cache.emplace(std::move(mapped), word_ids);
          }
        }
      }
      ids.insert(ids.end(), word_ids.begin(), word_ids.end());
    }
  };

  if (!parse_special || impl_->added.empty()) {
    encode_segment(normalized);
    return ids;
  }

  std::size_t segment_start = 0;
  std::size_t pos = 0;
  const std::string_view view(normalized);
  while (pos < view.size()) {
    const tokenizer_detail::AddedToken* match = nullptr;
    for (const auto& token : impl_->added) {
      if (token.content.size() <= view.size() - pos &&
          view.compare(pos, token.content.size(), token.content) == 0) {
        match = &token;
        break;
      }
    }
    if (match != nullptr) {
      encode_segment(view.substr(segment_start, pos - segment_start));
      ids.push_back(match->id);
      pos += match->content.size();
      segment_start = pos;
    } else {
      ++pos;
    }
  }
  encode_segment(view.substr(segment_start));
  return ids;
}

}  // namespace uinfer
