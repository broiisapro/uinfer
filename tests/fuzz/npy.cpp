#include <uinfer/npy.h>

#include <algorithm>
#include <cstring>

#include "targets.h"

namespace uinfer_fuzz {

bool fuzz_npy(Input input) {
  const std::filesystem::path path = write_input(input);
  const auto array = Accepted([&] { return ::uinfer::read_npy_f32(path); });
  if (!array) {
    return false;
  }
  uint64_t elements = 1;
  for (const int64_t dim : array->shape) {
    Check(dim >= 0, "no dimension is negative");
    elements *= static_cast<uint64_t>(dim);
  }
  Check(elements == array->data.size(), "the shape and the data have the same size");
  if (elements == 0) {
    return true;  // write_npy_f32 takes no empty arrays.
  }

  ::uinfer::write_npy_f32(output_path(), array->data, array->shape);
  const ::uinfer::NpyF32 again = ::uinfer::read_npy_f32(output_path());
  Check(again.shape == array->shape &&
            std::memcmp(again.data.data(), array->data.data(), elements * sizeof(float)) == 0,
        "an array survives writing and reading");
  return true;
}

}  // namespace uinfer_fuzz
