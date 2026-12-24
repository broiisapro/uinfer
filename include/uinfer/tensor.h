#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace uinfer {

/// Element type of a tensor. F32 is the compute type;
/// weights may also be stored as BF16 (Hugging Face checkpoint format), F16 or
/// I8 (quantized). The enum values are stable. (A `.uinfer` file names its
/// storage kinds itself, see format.h.)
enum class DType : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  I8 = 3,
};

/// Size in bytes of one element of `dtype` (F32: 4, F16/BF16: 2, I8: 1).
/// Throws Error for a value outside the DType enumerators.
size_t dtype_size(DType dtype);

/// A zero-copy view of one tensor inside a SafetensorsFile memory map.
///
/// Layout: row-major (C order), shape from the safetensors header. `data` points
/// into the mapped file; `nbytes` equals `numel() * dtype_size(dtype)`. Both are
/// valid only while the SafetensorsFile that produced the view is alive and has
/// not been moved from. The view never owns memory and must never be freed.
///
/// Thread safety: read-only; concurrent reads of the same view are safe.
struct TensorView {
  /// Tensor name exactly as stored in the safetensors header.
  std::string name;
  DType dtype = DType::F32;
  /// Dimensions as stored in the header. An empty shape means a scalar.
  std::vector<int64_t> shape;
  /// First byte of the tensor data inside the mapping (aligned to at least
  /// dtype_size bytes).
  const std::byte* data = nullptr;
  /// Size of the tensor in bytes: product(shape) * dtype_size(dtype).
  size_t nbytes = 0;

  /// Number of elements: the product of `shape`, or 1 for an empty shape
  /// (scalar). Never negative for tensors produced by SafetensorsFile.
  int64_t numel() const {
    int64_t n = 1;
    for (int64_t dim : shape) {
      n *= dim;
    }
    return n;
  }
};

/// Converts one IEEE 754 binary16 bit pattern (1 sign, 5 exponent, 10 fraction
/// bits) to f32. Exact for every pattern: signed zeros, subnormals and
/// infinities keep their value, and a NaN stays a NaN with its sign and its
/// fraction bits shifted left by 13.
///
/// Portable integer code, because the AVX2 backend is built without F16C.
/// Backends may use hardware conversion where they have it; for every value
/// that is not a NaN the result is the same bits.
inline float f16_to_f32(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1Fu;
  const uint32_t fraction = bits & 0x3FFu;
  if (exponent == 0x1Fu) {
    return std::bit_cast<float>(sign | 0x7F800000u | (fraction << 13));
  }
  if (exponent == 0) {
    // Zero or subnormal: the value is fraction * 2^-24, exact in f32.
    const float magnitude = static_cast<float>(fraction) * 0x1p-24f;
    return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(magnitude));
  }
  return std::bit_cast<float>(sign | ((exponent + 112u) << 23) | (fraction << 13));
}

/// Converts one f32 to the nearest IEEE 754 binary16 bit pattern, ties to the
/// pattern whose last bit is 0 (round to nearest, ties to even).
///
/// Edge cases: the sign is always kept, also for a result of zero; magnitudes
/// up to and including 2^-25 become zero; magnitudes from 65520 up become
/// infinity (65504 is the largest finite value); results below 2^-14 are
/// subnormal and rounded once, from the f32 value; a NaN becomes the quiet NaN
/// 0x7E00 with the sign of the input.
inline uint16_t f32_to_f16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  if (magnitude > 0x7F800000u) {
    return static_cast<uint16_t>(sign | 0x7E00u);
  }
  if (magnitude >= 0x477FF000u) {  // 65520: halfway between 65504 and 2^16.
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  uint32_t kept = 0;               // Result before rounding.
  uint32_t dropped = 0;            // The bits rounding has to look at.
  uint32_t half_unit = 0;          // Half of the last kept bit, in units of `dropped`.
  if (magnitude >= 0x38800000u) {  // 2^-14: normal in binary16.
    kept = (magnitude - 0x38000000u) >> 13;
    dropped = magnitude & 0x1FFFu;
    half_unit = 0x1000u;
  } else {
    const uint32_t exponent = magnitude >> 23;
    if (exponent < 102u) {  // Below 2^-25, less than half the smallest subnormal.
      return static_cast<uint16_t>(sign);
    }
    const uint32_t significand = (magnitude & 0x7FFFFFu) | 0x800000u;
    const uint32_t shift = 126u - exponent;  // 14 to 24.
    kept = significand >> shift;
    dropped = significand & ((1u << shift) - 1u);
    half_unit = 1u << (shift - 1u);
  }
  if (dropped > half_unit || (dropped == half_unit && (kept & 1u) != 0)) {
    ++kept;  // A carry into the exponent gives the next power of two, as it should.
  }
  return static_cast<uint16_t>(sign | kept);
}

/// A non-owning int8 weight matrix with f32 scales, one per output row or one
/// per group of columns.
///
/// Layout: `q` is row-major `[rows, cols]` int8 with values in [-127, 127]
/// (never -128); row `r` starts at `q + r * cols`.
///
/// `group == 0`: `scale` holds one entry per output row. `scale[r]` is
/// `max_j |W[r, j]| / 127` of the float matrix this view was quantized from,
/// and `W[r, j] ~= q[r*cols + j] * scale[r]`.
///
/// `group` is 32, 64 or 128: every row is cut into `cols / group` groups of
/// `group` neighbouring columns, and `cols % group == 0` is required. `scale`
/// is row-major `[rows, cols / group]`; the scale of element (r, j) is
/// `scale[r * (cols / group) + j / group]`, the maximum of `|W|` over that
/// group divided by 127. No other value of `group` is valid.
///
/// Ownership: the pointers are borrowed from a Q8Matrix (or another owner) and
/// are valid only while that owner is alive. Read-only; concurrent reads are
/// safe.
struct QMatrix8 {
  const int8_t* q = nullptr;
  const float* scale = nullptr;
  int rows = 0;
  int cols = 0;
  int group = 0;
};

/// A non-owning int4 weight matrix with one f16 scale per group of columns.
///
/// Codes: two per byte, `cols / 2` bytes per row, rows one after the other
/// without padding. Element (r, j) is in byte `q[r * (cols / 2) + j / 2]`: an
/// even column in the low half (bits 0 to 3), an odd column in the high half
/// (bits 4 to 7). A stored half `n` (0 to 15) means the code `n - 8` (-8 to 7),
/// so a byte of two zero codes is 0x88, not 0x00.
///
/// Scales: `scale_f16` holds IEEE 754 binary16 bit patterns, row-major
/// `[rows, cols / group]`, finite and not negative. With f16_to_f32(),
/// `W[r, j] ~= (n - 8) * f16_to_f32(scale_f16[r * (cols / group) + j / group])`.
/// That product is exact in f32: 4 significant bits times 11.
///
/// `group` is 32, 64 or 128 and `cols % group == 0`, so `cols` is even. `rows`
/// may be odd.
///
/// Ownership: borrowed from a Q4Matrix (or another owner) and valid only while
/// that owner is alive. Read-only; concurrent reads are safe.
struct QMatrix4 {
  const uint8_t* q = nullptr;
  const uint16_t* scale_f16 = nullptr;
  int rows = 0;
  int cols = 0;
  int group = 0;
};

/// A non-owning bf16 weight matrix: `w` is row-major `[rows, cols]`, each entry
/// the upper 16 bits of an f32, so element (r, j) is exactly
/// `bit_cast<float>(uint32(w[r * cols + j]) << 16)` (see bf16_to_f32).
///
/// Ownership: borrowed from a BF16Matrix (or another owner) and valid only
/// while that owner is alive. Read-only; concurrent reads are safe.
struct QMatrixBF16 {
  const uint16_t* w = nullptr;
  int rows = 0;
  int cols = 0;
};

}  // namespace uinfer
