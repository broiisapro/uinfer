#include <uinfer/error.h>
#include <uinfer/quant.h>

namespace uinfer {

QMatrixBF16 BF16Matrix::view() const { return QMatrixBF16{w.data(), rows, cols}; }

BF16Matrix to_bf16_matrix(const float* /*w*/, int /*rows*/, int /*cols*/) {
  throw Error("not implemented: uinfer::to_bf16_matrix");
}

}  // namespace uinfer
