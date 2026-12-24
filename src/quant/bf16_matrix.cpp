#include <uinfer/error.h>
#include <uinfer/quant.h>

#include <bit>
#include <cstdint>
#include <string>

namespace uinfer {

namespace {

uint16_t RoundToBf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>(((bits >> 16) & 0x8000u) | 0x7FC0u);
  }
  // Adding just under half of the last kept bit rounds to nearest with ties
  // down; one more when that bit is 1 sends those ties up, to even. A carry
  // moves into the exponent, and from the largest finite value to infinity.
  const uint32_t last_kept_bit = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7FFFu + last_kept_bit) >> 16);
}

}  // namespace

QMatrixBF16 BF16Matrix::view() const { return QMatrixBF16{w.data(), rows, cols}; }

BF16Matrix to_bf16_matrix(const float* w, int rows, int cols) {
  if (rows < 0 || cols < 0) {
    throw Error("to_bf16_matrix: rows and cols must be non-negative, got rows=" +
                std::to_string(rows) + " cols=" + std::to_string(cols));
  }
  BF16Matrix matrix;
  matrix.rows = rows;
  matrix.cols = cols;
  matrix.w.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (size_t i = 0; i < matrix.w.size(); ++i) {
    matrix.w[i] = RoundToBf16(w[i]);
  }
  return matrix;
}

}  // namespace uinfer
