#include <uinfer/error.h>
#include <uinfer/safetensors.h>

#include <memory>
#include <utility>

namespace uinfer {

struct SafetensorsFile::Impl {};

SafetensorsFile::SafetensorsFile(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SafetensorsFile::SafetensorsFile(SafetensorsFile&&) noexcept = default;
SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&&) noexcept = default;
SafetensorsFile::~SafetensorsFile() = default;

SafetensorsFile SafetensorsFile::open(const std::filesystem::path&) {
  throw Error("not implemented: uinfer::SafetensorsFile::open");
}

const TensorView* SafetensorsFile::find(std::string_view) const {
  throw Error("not implemented: uinfer::SafetensorsFile::find");
}

std::vector<std::string> SafetensorsFile::names() const {
  throw Error("not implemented: uinfer::SafetensorsFile::names");
}

const std::map<std::string, std::string>& SafetensorsFile::metadata() const {
  throw Error("not implemented: uinfer::SafetensorsFile::metadata");
}

}  // namespace uinfer
