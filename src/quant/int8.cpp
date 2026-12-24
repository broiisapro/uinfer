#include <uinfer/error.h>
#include <uinfer/quant.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace uinfer {

namespace {

// Scales per row: one for group 0, otherwise one per `group` columns. The scale
// of column c in row r is at `r * ScalesPerRow(cols, group) + c / group`.
int ScalesPerRow(const char* function, int cols, int group) {
  if (group == 0) {
    return 1;
  }
  if (group != 32 && group != 64 && group != 128) {
    throw Error(std::string(function) + ": group " + std::to_string(group) +
                " is not supported (use 0, 32, 64 or 128)");
  }
  if (cols % group != 0) {
    throw Error(std::string(function) + ": cols " + std::to_string(cols) +
                " is not a multiple of group " + std::to_string(group));
  }
  return cols / group;
}

// Quantizes `count` values that share one scale into `q` and returns the scale.
// `q` must hold zeros: it is left alone when every value is zero (scale 0).
float QuantizeRun(const float* w, int count, int8_t* q) {
  float max_abs = 0.0f;
  for (int j = 0; j < count; ++j) {
    const float magnitude = std::fabs(w[j]);
    if (magnitude > max_abs) {
      max_abs = magnitude;
    }
  }
  if (max_abs == 0.0f) {
    return 0.0f;
  }
  // The division form matters: the NumPy reference divides exactly the same
  // way, so the quantized codes match bit-for-bit.
  const float scale = max_abs / 127.0f;
  for (int j = 0; j < count; ++j) {
    const float rounded = std::round(w[j] / scale);
    q[j] = static_cast<int8_t>(std::clamp(rounded, -127.0f, 127.0f));
  }
  return scale;
}

}  // namespace

QMatrix8 Q8Matrix::view() const { return QMatrix8{q.data(), scale.data(), rows, cols, group}; }

Q8Matrix quantize_rows_q8(const float* w, int rows, int cols, int group) {
  if (rows < 0 || cols < 0) {
    throw Error("quantize_rows_q8: rows and cols must be non-negative, got rows=" +
                std::to_string(rows) + " cols=" + std::to_string(cols));
  }
  const int scales_per_row = ScalesPerRow("quantize_rows_q8", cols, group);
  const int run = group == 0 ? cols : group;

  Q8Matrix matrix;
  matrix.rows = rows;
  matrix.cols = cols;
  matrix.group = group;
  matrix.scale.assign(static_cast<size_t>(rows) * static_cast<size_t>(scales_per_row), 0.0f);
  matrix.q.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0);

  for (int r = 0; r < rows; ++r) {
    const float* row = w + static_cast<int64_t>(r) * cols;
    int8_t* out = matrix.q.data() + static_cast<int64_t>(r) * cols;
    float* scale = matrix.scale.data() + static_cast<int64_t>(r) * scales_per_row;
    for (int g = 0; g < scales_per_row; ++g) {
      const int64_t first = static_cast<int64_t>(g) * run;
      scale[g] = QuantizeRun(row + first, run, out + first);
    }
  }
  return matrix;
}

void dequantize_row_q8(const QMatrix8& matrix, int row, float* out) {
  const int scales_per_row = ScalesPerRow("dequantize_row_q8", matrix.cols, matrix.group);
  if (row < 0 || row >= matrix.rows) {
    throw Error("dequantize_row_q8: row " + std::to_string(row) + " out of range [0, " +
                std::to_string(matrix.rows) + ")");
  }
  const int run = matrix.group == 0 ? matrix.cols : matrix.group;
  const int8_t* q = matrix.q + static_cast<int64_t>(row) * matrix.cols;
  const float* scales = matrix.scale + static_cast<int64_t>(row) * scales_per_row;
  for (int g = 0; g < scales_per_row; ++g) {
    const float scale = scales[g];
    for (int j = g * run; j < (g + 1) * run; ++j) {
      out[j] = static_cast<float>(q[j]) * scale;
    }
  }
}

}  // namespace uinfer
