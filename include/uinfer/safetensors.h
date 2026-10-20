#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "uinfer/tensor.h"

namespace uinfer {

/// Read-only memory-mapped view of a `.safetensors` file.
///
/// Format contract: 8-byte little-endian u64 header length, then that many
/// bytes of JSON header ("dtype", "shape", "data_offsets" relative to the
/// first byte after the header, and an optional "__metadata__" object of
/// string values), then the tensor data. The implementation verifies that
/// offsets neither overlap nor leave holes and that
/// `END - BEGIN == prod(shape) * dtype_size(dtype)` for every tensor.
///
/// Error behaviour: `open()` throws Error when the file cannot be read or
/// mapped, the header exceeds 100 MB, the JSON is malformed, dtypes are not
/// one of F32/F16/BF16/I8, or any per-tensor size/offset check fails. The
/// offending tensor name (or the problematic header field) appears in the
/// message. Message shapes are stable enough for tests to match on the
/// tensor name.
///
/// Ownership and lifetime: move-only; the destructor unmaps the file. Tensor
/// views returned by `find()` borrow the mapping and are invalidated by
/// destruction or a move of this object. Copying is deleted.
///
/// Bulk data: `find()` exposes a view into the mapping, so reading a tensor
/// through it makes that tensor's pages resident. `read_tensor_range()` and
/// `read_tensor_into()` instead copy bytes with `pread(2)` into a caller
/// buffer and leave the mapping untouched, which lets a loader stream a large
/// checkpoint without its bytes accumulating in the process.
///
/// Thread safety: distinct SafetensorsFile objects can be used concurrently;
/// concurrent const calls on one object are safe. Reads use the file
/// descriptor's positional `pread` and do not move a shared file offset.
/// Moving or destroying the object concurrently with any other call is not.
class SafetensorsFile {
 public:
  /// Memory-maps `path` read-only and parses its header. Throws Error as
  /// described above.
  static SafetensorsFile open(const std::filesystem::path& path);

  /// Returns the view for `name`, or nullptr when the file has no such tensor.
  /// The pointer stays valid while this object is alive and unmoved.
  const TensorView* find(std::string_view name) const;

  /// All tensor names, sorted lexicographically (the order is stable so
  /// callers can diff listings).
  std::vector<std::string> names() const;

  /// The file's "__metadata__" object (empty when absent). Keys and values
  /// are exactly as stored; no interpretation is performed.
  const std::map<std::string, std::string>& metadata() const;

  /// Copies `nbytes` bytes of `name`'s data, starting `offset` bytes into that
  /// tensor, into `dst` with `pread(2)`. The copy does not touch the mapping,
  /// so the tensor's file pages never become resident in the process and a
  /// caller can stream a checkpoint in blocks whose source bytes stay bounded
  /// by `nbytes`. `dst` must have room for `nbytes` bytes and may have any
  /// alignment.
  ///
  /// Throws Error when the file has no tensor `name`, when `dst` is null and
  /// `nbytes` is not zero, when `offset + nbytes` exceeds the tensor's byte
  /// size, or when the read fails. `offset == tensor size` with `nbytes == 0`
  /// is a no-op; a read that ends before `nbytes` bytes were copied is an
  /// Error. The message names the tensor.
  void read_tensor_range(std::string_view name, uint64_t offset, void* dst, size_t nbytes) const;

  /// Reads every byte of `name`'s data into `dst`, which must have room for
  /// the tensor's `nbytes`. Shorthand for `read_tensor_range(name, 0, dst,
  /// size)`; the same errors apply.
  void read_tensor_into(std::string_view name, void* dst) const;

  SafetensorsFile(SafetensorsFile&&) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&&) noexcept;
  ~SafetensorsFile();

  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

 private:
  struct Impl;
  explicit SafetensorsFile(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// Converts `n` BF16 values (16-bit storage) to f32. Exact: each result is
/// `bit_cast<float>(uint32(src[i]) << 16)` - a bit shift, never rounding -
/// so every one of the 65,536 BF16 bit patterns (NaNs and subnormals
/// included) converts to the corresponding f32 pattern.
///
/// `src` and `dst` may alias. `dst` must have room for `n` floats.
void bf16_to_f32(const uint16_t* src, float* dst, size_t n);

}  // namespace uinfer
