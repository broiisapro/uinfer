#include <uinfer/error.h>
#include <uinfer/tokenizer.h>

#include <memory>
#include <utility>

namespace uinfer {

struct Tokenizer::Impl {};

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Tokenizer Tokenizer::from_file(const std::filesystem::path&) {
  throw Error("not implemented: uinfer::Tokenizer::from_file");
}

std::optional<int32_t> Tokenizer::special_id(std::string_view) const {
  throw Error("not implemented: uinfer::Tokenizer::special_id");
}

}  // namespace uinfer
