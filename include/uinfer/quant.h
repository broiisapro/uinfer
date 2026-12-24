#pragma once

#include <cstdint>
#include <vector>

#include "uinfer/tensor.h"

namespace uinfer {

/// Owning int8 weight matrix with f32 scales. QMatrix8 defines the layout of
/// `q` and `scale` and the meaning of `group` (0 for one scale per output row,
/// or 32, 64 or 128 columns per scale).
///
/// `q.size() == rows * cols`; `scale.size()` is `rows` when `group == 0` and
/// `rows * (cols / group)` otherwise.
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

/// Quantizes a row-major f32 matrix `W [rows, cols]` to symmetric int8.
///
/// `group` is 0, 32, 64 or 128. The elements that share a scale (a whole row
/// for group 0, otherwise `group` neighbouring columns of one row) get
///   scale = max |W| / 127, divided in f32;
///   q = round_half_away_from_zero(W / scale), divided in f32, then clamped to
///       [-127, 127].
/// When that scale is 0 (all elements are zero) every q is 0.
///
/// `W` must hold rows*cols finite floats. Throws Error for any other `group`,
/// for a negative `rows` or `cols`, and when `group != 0` and
/// `cols % group != 0`.
Q8Matrix quantize_rows_q8(const float* W, int rows, int cols, int group = 0);

/// Writes row `row` of `matrix` dequantized to f32 into `out[cols]`:
/// `out[j] = float(q[row*cols + j]) * s`, where `s` is the scale of that
/// element as QMatrix8 defines it (`scale[row]` for group 0,
/// `scale[row * (cols / group) + j / group]` otherwise). Elements whose scale
/// is 0 give 0. Throws Error unless `0 <= row < matrix.rows` and `matrix.group`
/// is 0, 32, 64 or 128 and divides `matrix.cols`.
void dequantize_row_q8(const QMatrix8& matrix, int row, float* out);

/// Owning int4 weight matrix. QMatrix4 defines the packing and the scales.
/// `q.size() == rows * (cols / 2)`, `scale_f16.size() == rows * (cols / group)`.
struct Q4Matrix {
  std::vector<uint8_t> q;
  std::vector<uint16_t> scale_f16;
  int rows = 0;
  int cols = 0;
  int group = 0;

  /// Non-owning view of this matrix for the kernel interface. The returned
  /// pointers are valid while this Q4Matrix is alive and unmoved.
  QMatrix4 view() const;
};

/// Quantizes a row-major f32 matrix `W [rows, cols]` to int4 by rounding each
/// element to the nearest code ("rtn"), without looking at any data.
///
/// For every group of `group` neighbouring columns of one row:
///   scale_f16 = f32_to_f16(max |W| / 7), divided in f32;
///   s = f16_to_f32(scale_f16), the scale the kernels will use;
///   code = round_half_away_from_zero(W / s), divided in f32, then clamped to
///          [-8, 7];
/// and `code + 8` is stored in the element's half of its byte. When `s` is 0
/// (all elements are zero, or so small that the f16 scale is zero) every code
/// is 0. The codes are computed from `s` and not from the unrounded scale, so
/// they are the best ones for the scale that is stored.
///
/// `W` must hold rows*cols finite floats. Throws Error when `group` is not 32,
/// 64 or 128, when `rows` or `cols` is negative, when `cols % group != 0`, and
/// when a scale is too large for f16 (`max |W| / 7 >= 65520`).
Q4Matrix quantize_rows_q4_rtn(const float* W, int rows, int cols, int group);

/// Writes row `row` of `matrix` dequantized to f32 into `out[cols]`:
/// `out[j] = float(n - 8) * f16_to_f32(scale)`, with the stored half `n` and
/// the scale of element (row, j) as QMatrix4 defines them. Exact in f32. Throws
/// Error unless `0 <= row < matrix.rows` and `matrix.group` is 32, 64 or 128
/// and divides `matrix.cols`.
void dequantize_row_q4(const QMatrix4& matrix, int row, float* out);

/// Owning bf16 weight matrix: `w` is row-major `[rows, cols]`, see QMatrixBF16.
struct BF16Matrix {
  std::vector<uint16_t> w;
  int rows = 0;
  int cols = 0;

  /// Non-owning view of this matrix for the kernel interface. The returned
  /// pointer is valid while this BF16Matrix is alive and unmoved.
  QMatrixBF16 view() const;
};

/// Rounds a row-major f32 matrix `W [rows, cols]` to bf16: the nearest value,
/// ties to the pattern whose last bit is 0 (round to nearest, ties to even).
/// A value that came from bf16 therefore converts back to the same bits.
///
/// Edge cases: signed zeros and infinities are kept; f32 subnormals round like
/// every other value and are not flushed to zero; a finite value that rounds
/// past the largest finite bf16 value becomes infinity; a NaN becomes the quiet
/// NaN 0x7FC0 with the sign of the input. Throws Error when `rows` or `cols` is
/// negative.
BF16Matrix to_bf16_matrix(const float* W, int rows, int cols);

}  // namespace uinfer
