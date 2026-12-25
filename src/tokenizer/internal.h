#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <uinfer/tokenizer.h>

// Internal interfaces of the tokenizer module. Not installed; tests include
// this header directly to unit-test the pieces.
namespace uinfer::tokenizer_detail {

// Fixed GPT-2 byte-to-unicode table. Bytes 33..126, 161..172 and 174..255 map
// to themselves; the remaining 68 bytes map to U+0100..U+0143 in byte order.
// The mapping exists so every raw byte becomes a printable code point that can
// live in a BPE vocabulary.
constexpr std::uint32_t kByteLevelTableSize = 324;
std::uint32_t byte_to_unicode(unsigned char byte);
std::optional<unsigned char> unicode_to_byte(std::uint32_t codepoint);

// Sentinel for a byte that is not a valid UTF-8 sequence start.
constexpr std::uint32_t kInvalidCodepoint = 0xFFFFFFFFu;

// Decodes the next UTF-8 code point at `pos`; returns its byte length (1..4).
// A byte that cannot start/continue a valid sequence yields kInvalidCodepoint
// and length 1, so callers can pass invalid UTF-8 through byte-wise.
std::size_t decode_codepoint(std::string_view text, std::size_t pos, std::uint32_t& codepoint);

// Appends `raw` bytes, each mapped through the table, UTF-8 encoded.
void append_byte_level(std::string& out, std::string_view raw);

// Appends the raw bytes for a token's byte-level text. Code points outside the
// table are replaced by U+FFFD so malformed vocabularies cannot crash decode.
void append_inverse_byte_level(std::string& out, std::string_view token_text);

// Appends one Unicode code point as UTF-8 (used for U+FFFD replacement).
void append_codepoint(std::string& out, std::uint32_t codepoint);

// Classification of the UTF-8 unit starting at `bytes[pos]`.
enum class Utf8Kind {
  kComplete,    // a valid sequence of `length` bytes
  kInvalid,     // a maximal invalid subpart of `length` bytes (>= 1)
  kIncomplete,  // a valid prefix of a sequence cut off by the end of `bytes`
};
struct Utf8Step {
  Utf8Kind kind;
  std::size_t length;
};
Utf8Step classify_utf8(std::string_view bytes, std::size_t pos);

// Appends `bytes` decoded as UTF-8, replacing each invalid or incomplete unit
// with U+FFFD (the substitution-of-maximal-subparts rule, as in Rust's
// String::from_utf8_lossy).
void append_utf8_lossy(std::string& out, std::string_view bytes);

// Base BPE vocabulary (HF `model.vocab`), plus added tokens in `id_to_token`
// when the loader fills it for decoding.
struct VocabIndex {
  std::vector<std::string> id_to_token;
  std::unordered_map<std::string, std::int32_t> token_to_id;
};

// The token text for `id`; throws Error when the id has no token entry.
std::string_view token_text(const VocabIndex& vocab, std::int32_t id);

// Merge ranks, keyed by the pair. Keys are joined with U+001F, which cannot
// occur in byte-level mapped text (all mapped code points are >= U+0021).
struct MergeRanks {
  std::unordered_map<std::string, std::int32_t> pair_rank;

  std::optional<std::int32_t> find(std::string_view left, std::string_view right) const;
  void add(std::string_view left, std::string_view right, std::int32_t rank);
};

// Limits of the word cache, so that a process that reads text for a long time
// does not grow without end.
constexpr std::size_t kMaxCachedWords = 50'000;
constexpr std::size_t kMaxCachedWordBytes = 256;

// An added token from `added_tokens` (Qwen2.5: ids 151643..151664).
struct AddedToken {
  std::string content;
  std::int32_t id = 0;
  bool special = false;
};

// BPE-encodes one byte-level-mapped pre-token. Throws Error on a symbol that
// is not in the base vocabulary.
std::vector<std::int32_t> bpe_tokenize(const VocabIndex& vocab, const MergeRanks& merges,
                                       std::string_view mapped_word);

// Splits normalized UTF-8 text into pre-tokens per the Qwen2 pattern; returns
// byte ranges into `text`, in order. Invalid UTF-8 bytes are treated as
// "other" (neither letter, digit nor whitespace), so they still tile.
std::vector<std::pair<std::size_t, std::size_t>> split_pretokens(std::string_view text);

// NFC-normalizes UTF-8 text with utf8proc. Invalid UTF-8 is returned
// unchanged (the header's byte-wise pass-through contract).
std::string nfc_normalize(std::string_view text);

}  // namespace uinfer::tokenizer_detail

namespace uinfer {

struct Tokenizer::Impl {
  tokenizer_detail::VocabIndex vocab;
  tokenizer_detail::MergeRanks merges;
  std::vector<tokenizer_detail::AddedToken> added;  // sorted longest-first
  std::unordered_map<std::string, std::int32_t> added_to_id;

  mutable std::mutex word_cache_mutex;
  mutable std::unordered_map<std::string, std::vector<std::int32_t>> word_cache;
};

}  // namespace uinfer
