#include <uinfer/error.h>
#include <uinfer/quant.h>

namespace uinfer {

QMatrix8 Q8Matrix::view() const { return QMatrix8{q.data(), scale.data(), rows, cols, group}; }

Q8Matrix quantize_rows_q8(const float* /*w*/, int /*rows*/, int /*cols*/, int /*group*/) {
  throw Error("not implemented: uinfer::quantize_rows_q8");
}

void dequantize_row_q8(const QMatrix8& matrix, int row, float* out) {
  if (matrix.group != 0) {
    throw Error("not implemented: uinfer::dequantize_row_q8 with group != 0 (Phase 2)");
  }
  if (row < 0 || row >= matrix.rows) {
    throw Error("dequantize_row_q8: row " + std::to_string(row) + " out of range [0, " +
                std::to_string(matrix.rows) + ")");
  }
  const int8_t* q = matrix.q + static_cast<int64_t>(row) * matrix.cols;
  const float scale = matrix.scale[row];
  for (int j = 0; j < matrix.cols; ++j) {
    out[j] = static_cast<float>(q[j]) * scale;
  }
}

}  // namespace uinfer
