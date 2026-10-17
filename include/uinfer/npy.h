#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace uinfer {

/// Writes `data` as a NumPy `.npy` v1.0 file of float32, C order, little
/// endian. `shape` must be non-empty per dimension and its product must equal
/// `data.size()` (throws Error otherwise). The companion reader is
/// read_npy_f32(); `uinfer dump-logits` produces files consumed by numpy.load.
void write_npy_f32(const std::filesystem::path& path, std::span<const float> data,
                   std::vector<int64_t> shape);

/// Owning float32 array read from a `.npy` file. `data.size()` always equals
/// the product of `shape`.
struct NpyF32 {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

/// Reads a float32 `.npy` file in v1.0 or v2.0 format.
///
/// Supported: little-endian '<f4', C order (`fortran_order: False`), 1- to
/// 4-dimensional shapes (any non-empty shape). Throws Error for a missing or
/// malformed magic/version, any other dtype (`>f4`, f64, integers...),
/// `fortran_order: True`, or a truncated/short data section - the message
/// names the offending attribute.
NpyF32 read_npy_f32(const std::filesystem::path& path);

}  // namespace uinfer
