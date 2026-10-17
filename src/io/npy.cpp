#include <uinfer/error.h>
#include <uinfer/npy.h>

namespace uinfer {

void write_npy_f32(const std::filesystem::path&, std::span<const float>, std::vector<int64_t>) {
  throw Error("not implemented: uinfer::write_npy_f32");
}

NpyF32 read_npy_f32(const std::filesystem::path&) {
  throw Error("not implemented: uinfer::read_npy_f32");
}

}  // namespace uinfer
