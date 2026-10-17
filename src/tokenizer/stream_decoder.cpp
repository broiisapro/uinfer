#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

namespace uinfer {

Tokenizer::StreamDecoder::StreamDecoder(const Tokenizer& tokenizer) {
  tokenizer_ = &tokenizer;
  pending_.clear();
}

std::string Tokenizer::StreamDecoder::push(int32_t) {
  throw Error("not implemented: uinfer::Tokenizer::StreamDecoder::push");
}

std::string Tokenizer::StreamDecoder::flush() {
  throw Error("not implemented: uinfer::Tokenizer::StreamDecoder::flush");
}

}  // namespace uinfer
