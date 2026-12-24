#include <uinfer/error.h>
#include <uinfer/format.h>

namespace uinfer {

void write_uinfer(const std::filesystem::path& /*out*/, const Weights& /*weights*/,
                  LoadOptions::Quant /*quant*/) {
  throw Error("not implemented: uinfer::write_uinfer");
}

Weights read_uinfer(const std::filesystem::path& /*file*/) {
  throw Error("not implemented: uinfer::read_uinfer");
}

}  // namespace uinfer
