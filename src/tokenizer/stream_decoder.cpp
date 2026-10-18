#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include <cstdint>
#include <string>

#include "internal.h"

namespace uinfer {
namespace {

// Returns every complete UTF-8 unit at the front of `pending` and drops the
// consumed bytes. Invalid units become U+FFFD; a trailing partial sequence is
// held back unless this is the final drain (then it becomes U+FFFD too, so the
// concatenated output equals decode() of all ids).
std::string DrainPending(std::string& pending, bool final) {
  std::string out;
  std::size_t pos = 0;
  while (pos < pending.size()) {
    const auto step = tokenizer_detail::classify_utf8(pending, pos);
    if (step.kind == tokenizer_detail::Utf8Kind::kIncomplete && !final) break;
    if (step.kind == tokenizer_detail::Utf8Kind::kComplete) {
      out.append(pending, pos, step.length);
    } else {
      tokenizer_detail::append_codepoint(out, 0xFFFD);
    }
    pos += step.length;
  }
  pending.erase(0, pos);
  return out;
}

}  // namespace

Tokenizer::StreamDecoder::StreamDecoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

std::string Tokenizer::StreamDecoder::push(int32_t id) {
  tokenizer_detail::append_inverse_byte_level(
      pending_, tokenizer_detail::token_text(tokenizer_->impl_->vocab, id));
  return DrainPending(pending_, false);
}

std::string Tokenizer::StreamDecoder::flush() {
  std::string out = DrainPending(pending_, true);
  pending_.clear();
  return out;
}

}  // namespace uinfer
