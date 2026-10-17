#include <uinfer/error.h>
#include <uinfer/tensor.h>

#include <string>

namespace uinfer {

size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::F32:
      return 4;
    case DType::F16:
      return 2;
    case DType::BF16:
      return 2;
    case DType::I8:
      return 1;
  }
  throw Error("dtype_size: unknown DType value " + std::to_string(static_cast<int>(dtype)));
}

}  // namespace uinfer
