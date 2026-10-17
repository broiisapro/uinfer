#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

namespace uinfer {

std::string Tokenizer::decode(std::span<const int32_t>) const {
  throw Error("not implemented: uinfer::Tokenizer::decode");
}

}  // namespace uinfer
