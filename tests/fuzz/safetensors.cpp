#include <uinfer/safetensors.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "targets.h"

namespace uinfer_fuzz {

bool fuzz_safetensors(Input input) {
  const std::filesystem::path path = write_input(input);
  const auto file = Accepted([&] { return ::uinfer::SafetensorsFile::open(path); });
  if (!file) {
    return false;
  }

  const std::vector<std::string> names = file->names();
  Check(std::is_sorted(names.begin(), names.end()), "names() is sorted");
  for (const std::string& name : names) {
    const ::uinfer::TensorView* view = file->find(name);
    Check(view != nullptr, "find() knows every name");

    uint64_t bytes = ::uinfer::dtype_size(view->dtype);
    for (const int64_t dim : view->shape) {
      Check(dim >= 0, "no dimension is negative");
      bytes *= static_cast<uint64_t>(dim);
    }
    Check(bytes == view->nbytes, "a tensor's size fits its shape and type");

    // The mapping reads as zeros between the end of the file and the end of its
    // last page, so a view that is too long only shows in a comparison with the
    // bytes of the file.
    Check(view->nbytes <= input.size(), "a tensor is not larger than the file");
    std::vector<uint8_t> copy(view->nbytes);
    file->read_tensor_into(name, copy.data());
    if (!copy.empty()) {
      const auto* mapped = reinterpret_cast<const uint8_t*>(view->data);
      Check(std::memcmp(copy.data(), mapped, copy.size()) == 0,
            "the mapped and the copied bytes are equal");

      const size_t half = copy.size() / 2;
      std::vector<uint8_t> tail(copy.size() - half);
      file->read_tensor_range(name, half, tail.data(), tail.size());
      Check(std::equal(tail.begin(), tail.end(), copy.begin() + static_cast<ptrdiff_t>(half)),
            "a range holds the same bytes as the whole tensor");
    }
    uint8_t byte = 0;
    Check(!Accepted([&] {
      file->read_tensor_range(name, view->nbytes, &byte, 1);
      return true;
    }),
          "a range past the end of the tensor is refused");
  }
  (void)file->metadata().size();
  return true;
}

}  // namespace uinfer_fuzz
