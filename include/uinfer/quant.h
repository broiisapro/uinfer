#pragma once

#include <cstdint>
#include <vector>

#include "uinfer/tensor.h"

namespace uinfer {

/// Owning int8 weight matrix with per-output-row f32 scales.
///
/// Layout: `q` is row-major `[rows, cols]` int8 with values in [-127, 127];
/// `scale[r] = max_j |W[r, j]| / 127` for the float matrix it was quantized
/// from, with `q[r, j] = round_half_away_from_zero(W[r, j] / scale[r])`
/// clamped to [-127, 127] (a row that is all zeros keeps scale 0 and q 0).
/// `group == 0` means one scale per output row (the only mode in Phase 1);
/// see QMatrix8 for the grouped layout planned for Phase 2.
struct Q8Matrix {
  std::vector<int8_t> q;
  std::vector<float> scale;
  int rows = 0;
  int cols = 0;
  int group = 0;

  /// Non-owning view of this matrix for the kernel interface. The returned
  /// pointers are valid while this Q8Matrix is alive and unmoved.
  QMatrix8 view() const;
};

/// Quantizes a row-major f32 matrix `W [rows, cols]` to symmetric int8 with
/// per-output-row scales: `scale[r] = max_j |W[r, j]| / 127`, values rounded
/// half away from zero and clamped to [-127, 127]. `group` must be 0 in Phase
/// 1 (Error otherwise). Throws Error for rows/cols < 0. `W` must hold
/// rows*cols floats.
Q8Matrix quantize_rows_q8(const float* W, int rows, int cols, int group = 0);

/// Writes row `row` of `matrix` dequantized to f32 into `out[cols]`:
/// `out[j] = q[row*cols + j] * scale[row]`. Requires `matrix.group == 0` and
/// `0 <= row < matrix.rows`, else Error. If the row had scale 0 (all-zero
/// weight row) the output is all zeros.
void dequantize_row_q8(const QMatrix8& matrix, int row, float* out);

}  // namespace uinfer
