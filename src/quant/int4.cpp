#include <uinfer/error.h>
#include <uinfer/quant.h>

namespace uinfer {

QMatrix4 Q4Matrix::view() const { return QMatrix4{q.data(), scale_f16.data(), rows, cols, group}; }

Q4Matrix quantize_rows_q4_rtn(const float* /*w*/, int /*rows*/, int /*cols*/, int /*group*/) {
  throw Error("not implemented: uinfer::quantize_rows_q4_rtn");
}

void dequantize_row_q4(const QMatrix4& /*matrix*/, int /*row*/, float* /*out*/) {
  throw Error("not implemented: uinfer::dequantize_row_q4");
}

}  // namespace uinfer
