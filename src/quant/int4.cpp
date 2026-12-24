#include <uinfer/error.h>
#include <uinfer/quant.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace uinfer {

namespace {

void CheckGroup(const char* function, int cols, int group) {
  if (group != 32 && group != 64 && group != 128) {
    throw Error(std::string(function) + ": group " + std::to_string(group) +
                " is not supported (use 32, 64 or 128)");
  }
  if (cols % group != 0) {
    throw Error(std::string(function) + ": cols " + std::to_string(cols) +
                " is not a multiple of group " + std::to_string(group));
  }
}

// Stored half (code + 8) of the code nearest to `value / scale`.
uint8_t NearestHalf(float value, float scale) {
  const float code = std::clamp(std::round(value / scale), -8.0f, 7.0f);
  return static_cast<uint8_t>(static_cast<int>(code) + 8);
}

}  // namespace

QMatrix4 Q4Matrix::view() const { return QMatrix4{q.data(), scale_f16.data(), rows, cols, group}; }

Q4Matrix quantize_rows_q4_rtn(const float* w, int rows, int cols, int group) {
  if (rows < 0 || cols < 0) {
    throw Error("quantize_rows_q4_rtn: rows and cols must be non-negative, got rows=" +
                std::to_string(rows) + " cols=" + std::to_string(cols));
  }
  CheckGroup("quantize_rows_q4_rtn", cols, group);
  const int groups = cols / group;

  Q4Matrix matrix;
  matrix.rows = rows;
  matrix.cols = cols;
  matrix.group = group;
  matrix.q.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols / 2), 0x88);
  matrix.scale_f16.assign(static_cast<size_t>(rows) * static_cast<size_t>(groups), 0);

  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < groups; ++g) {
      const float* values = w + static_cast<int64_t>(r) * cols + static_cast<int64_t>(g) * group;
      float max_abs = 0.0f;
      for (int j = 0; j < group; ++j) {
        max_abs = std::max(max_abs, std::fabs(values[j]));
      }
      const float wide = max_abs / 7.0f;
      if (wide >= 65520.0f) {
        throw Error("quantize_rows_q4_rtn: the weights of row " + std::to_string(r) + " group " +
                    std::to_string(g) + " are too large for an f16 scale");
      }
      const uint16_t stored = f32_to_f16(wide);
      const float scale = f16_to_f32(stored);
      if (scale == 0.0f) {
        continue;  // The matrix starts out with zero scales and zero codes.
      }
      matrix.scale_f16[static_cast<size_t>(r) * groups + g] = stored;
      uint8_t* out =
          matrix.q.data() + (static_cast<int64_t>(r) * cols + static_cast<int64_t>(g) * group) / 2;
      for (int j = 0; j < group; j += 2) {
        const uint8_t even = NearestHalf(values[j], scale);
        const uint8_t odd = NearestHalf(values[j + 1], scale);
        out[j / 2] = static_cast<uint8_t>(even | (odd << 4));
      }
    }
  }
  return matrix;
}

void dequantize_row_q4(const QMatrix4& matrix, int row, float* out) {
  CheckGroup("dequantize_row_q4", matrix.cols, matrix.group);
  if (row < 0 || row >= matrix.rows) {
    throw Error("dequantize_row_q4: row " + std::to_string(row) + " out of range [0, " +
                std::to_string(matrix.rows) + ")");
  }
  const int groups = matrix.cols / matrix.group;
  const uint8_t* q = matrix.q + static_cast<int64_t>(row) * (matrix.cols / 2);
  const uint16_t* scales = matrix.scale_f16 + static_cast<int64_t>(row) * groups;
  for (int j = 0; j < matrix.cols; j += 2) {
    const float scale = f16_to_f32(scales[j / matrix.group]);
    const int byte = q[j / 2];
    out[j] = static_cast<float>((byte & 0x0F) - 8) * scale;
    out[j + 1] = static_cast<float>((byte >> 4) - 8) * scale;
  }
}

}  // namespace uinfer
