#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <uinfer/tokenizer.h>

namespace uinfer::serving {

/// Turns the tokens of one answer into the text to send, and ends the answer in
/// front of the first stop text. Text that may be the beginning of a stop text
/// is held back until that is decided, so nothing sent has to be taken back.
class TextStream {
 public:
  /// The tokenizer must outlive the stream. No stop text may be empty.
  TextStream(const Tokenizer& tokenizer, std::vector<std::string> stops);

  /// The text that is certain after this token; often none. Throws Error for an
  /// id without a vocabulary entry.
  std::string push(int32_t token);

  /// The rest of the text after the last token.
  std::string finish();

  /// True once a stop text was found. Later tokens are ignored.
  bool stopped() const { return stopped_; }

 private:
  std::string take(bool last);

  Tokenizer::StreamDecoder decoder_;
  std::vector<std::string> stops_;
  std::string held_;
  bool stopped_ = false;
};

}  // namespace uinfer::serving
