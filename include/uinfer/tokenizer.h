#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace uinfer {

/// Qwen2 byte-level BPE tokenizer, driven entirely by a Hugging Face
/// `tokenizer.json` (model.vocab, model.merges, added_tokens, normalizer,
/// pre_tokenizer and decoder sections).
///
/// Encoding pipeline (encode): NFC normalization; splitting out added/special
/// tokens when `parse_special` is true (ids 151643..151664 for Qwen2.5, e.g.
/// `<|endoftext|>`=151643, `<|im_start|>`=151644, `<|im_end|>`=151645);
/// pre-tokenization with the Qwen2 pattern (case-insensitive contractions,
/// `\p{L}+`/`\p{N}` runs, " ?" prefixed punctuation runs, newline runs, and
/// trailing-whitespace lookahead) implemented as a hand-written matcher; the
/// fixed GPT-2 byte-to-unicode table (bytes 33..126, 161..172 and 174..255 map
/// to themselves; the other 68 map to U+0100..U+0143 in byte order); then
/// BPE merges by rank. Token ids must equal HF `tokenizers` output exactly.
///
/// Ids are int32 because the Qwen2.5 vocabulary (151,936) exceeds int16.
/// Text arguments are UTF-8; invalid UTF-8 is passed through byte-wise.
///
/// Ownership/lifetime: the tokenizer owns its tables. `encode`, `decode` and
/// `special_id` are const and safe to call concurrently; one instance per
/// process is the normal pattern. Copying is deleted; moving is allowed.
class Tokenizer {
 public:
  /// Loads and parses `tokenizer_json`. Throws Error when the file is
  /// unreadable, malformed, or does not describe a byte-level BPE model with
  /// the Qwen2 pre-tokenizer/normalizer combination.
  static Tokenizer from_file(const std::filesystem::path& tokenizer_json);

  /// Encodes UTF-8 text to token ids. With `parse_special` the added/special
  /// tokens in the input are recognized verbatim instead of being split as
  /// ordinary text; with false they go through the normal BPE path.
  /// Deterministic and thread-safe.
  std::vector<int32_t> encode(std::string_view utf8, bool parse_special = true) const;

  /// Inverts encode: byte-level decoding to UTF-8 text. The result equals the
  /// NFC-normalized input for text produced by encode (encode/decode is not
  /// an exact byte inverse for non-normalized input). Throws Error when an id
  /// has no vocabulary entry; invalid UTF-8 byte units become U+FFFD.
  std::string decode(std::span<const int32_t> ids) const;

  /// Token id of a special/added token given its exact spelling (for example
  /// "<|im_end|>"), or std::nullopt when the vocabulary has no such entry.
  std::optional<int32_t> special_id(std::string_view token) const;

  /// Streaming UTF-8 decoder: turns a token-id stream into text without ever
  /// emitting a partial UTF-8 sequence.
  ///
  /// push(id) returns the text that is fully decodable after this id; a
  /// multi-byte character whose bytes span several tokens is held back until
  /// its last byte arrives. flush() returns whatever remains (for example an
  /// unterminated sequence) and resets the pending state. Holds a reference
  /// to the tokenizer; the tokenizer must outlive the StreamDecoder.
  /// Not thread-safe; one StreamDecoder per stream.
  class StreamDecoder {
   public:
    explicit StreamDecoder(const Tokenizer& tokenizer);
    std::string push(int32_t id);
    std::string flush();

   private:
    const Tokenizer* tokenizer_;
    std::string pending_;
  };

  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  ~Tokenizer();

  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

 private:
  struct Impl;
  explicit Tokenizer(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace uinfer
