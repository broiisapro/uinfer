#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace uinfer {

/// Element type of a tensor. F32 is the compute type everywhere in Phase 1;
/// weights may also be stored as BF16 (Hugging Face checkpoint format), F16 or
/// I8 (quantized). The enum values are stable: they are part of the planned
/// .uinfer on-disk format.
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

/// A non-owning int8 weight matrix with per-output-row f32 scales.
///
/// Layout: `q` is row-major `[rows, cols]` int8 with values in [-127, 127];
/// row `r` starts at `q + r * cols`. `scale` holds one f32 entry per output
/// row when `group == 0` (the only supported mode in Phase 1): `scale[r]` is
/// `max_j |W[r, j]| / 127` of the float matrix this view was quantized from,
/// so `W[r, j] ~= q[r*cols + j] * scale[r]`.
///
/// When `group != 0` (Phase 2) scales are stored in blocks of `group` along
/// the columns: `scale[r * (cols / group) + c / group]`; Phase 1 consumers
/// must reject `group != 0`.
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

}  // namespace uinfer
