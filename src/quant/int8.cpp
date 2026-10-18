#include <uinfer/error.h>
#include <uinfer/quant.h>

#include <cmath>
#include <cstdint>
#include <string>

namespace uinfer {

QMatrix8 Q8Matrix::view() const { return QMatrix8{q.data(), scale.data(), rows, cols, group}; }

Q8Matrix quantize_rows_q8(const float* w, int rows, int cols, int group) {
  if (group != 0) {
    throw Error("quantize_rows_q8: group " + std::to_string(group) +
                " is not supported; grouped quantization is Phase 2 (only group 0 in Phase 1)");
  }
  if (rows < 0 || cols < 0) {
    throw Error("quantize_rows_q8: rows and cols must be non-negative, got rows=" +
                std::to_string(rows) + " cols=" + std::to_string(cols));
  }

  Q8Matrix matrix;
  matrix.rows = rows;
  matrix.cols = cols;
  matrix.group = 0;
  matrix.scale.assign(static_cast<size_t>(rows), 0.0f);
  matrix.q.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0);

  for (int r = 0; r < rows; ++r) {
    const float* row = w + static_cast<int64_t>(r) * cols;
    float max_abs = 0.0f;
    for (int j = 0; j < cols; ++j) {
      const float magnitude = std::fabs(row[j]);
      if (magnitude > max_abs) {
        max_abs = magnitude;
      }
    }
    if (max_abs == 0.0f) {
      // All-zero row: scale stays 0 and every code stays 0.
      continue;
    }
    // The division form matters: the NumPy reference divides exactly the same
    // way, so the quantized codes match bit-for-bit.
    const float scale = max_abs / 127.0f;
    matrix.scale[static_cast<size_t>(r)] = scale;
    int8_t* out = matrix.q.data() + static_cast<int64_t>(r) * cols;
    for (int j = 0; j < cols; ++j) {
      float rounded = std::round(row[j] / scale);
      if (rounded > 127.0f) {
        rounded = 127.0f;
      } else if (rounded < -127.0f) {
        rounded = -127.0f;
      }
      out[j] = static_cast<int8_t>(rounded);
    }
  }
  return matrix;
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
