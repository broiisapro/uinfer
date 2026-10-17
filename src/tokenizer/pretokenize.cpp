#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

namespace uinfer {

std::vector<int32_t> Tokenizer::encode(std::string_view, bool) const {
  throw Error("not implemented: uinfer::Tokenizer::encode");
}

}  // namespace uinfer
