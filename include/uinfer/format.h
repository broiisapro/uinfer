#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>

#include "uinfer/model.h"

namespace uinfer {

// The `.uinfer` file: one model's weights in the format the kernels use, so
// that loading needs no conversion. Version 1. All integers and floats are
// little-endian.
//
//   offset  size  content
//   0       4     magic, the ASCII bytes "UINF"
//   4       4     uint32 version = 1
//   8       4     uint32 H, the length of the header in bytes
//   12      H     header, one UTF-8 JSON object
//   12+H    P     zero bytes, 0 <= P < 64, so that D = 12 + H + P is a
//                 multiple of 64
//   D             data blocks
//
// Header:
//
//   {
//     "config": { ... },
//     "quant": "int8-g32",
//     "tensors": [
//       {"name": "model.layers.0.self_attn.q_proj.weight", "kind": "q8_group",
//        "shape": [896, 896], "group": 32,
//        "data_offset": 0, "data_bytes": 802816,
//        "scale_offset": 802816, "scale_bytes": 100352},
//       ...
//     ]
//   }
//
// "config" has the ten keys ModelConfig::from_json requires, with the names and
// meaning they have in a Hugging Face config.json. "quant" is a quant_name().
//
// "tensors" has one entry for every tensor the model needs, in any order, under
// its Hugging Face name (the names Weights::from_safetensors lists). The
// embedding is stored once: as "model.embed_tokens.weight" when
// tie_word_embeddings is true, as "lm_head.weight" when it is false. A file of
// the second kind can be written and read, but Qwen2Model does not run it. Every
// key shown above is present in every entry.
//
//   kind      data block, row-major          data_bytes      scale block, scale_bytes
//   f32       f32, any shape                 4 * elements    none, 0
//   bf16      uint16 bit patterns            2 * rows*cols   none, 0
//   q8_row    int8, as QMatrix8 group 0      rows * cols     f32, 4 * rows
//   q8_group  int8, as QMatrix8              rows * cols     f32, 4 * rows * (cols/group)
//   q4_group  two per byte, as QMatrix4      rows * (cols/2) f16, 2 * rows * (cols/group)
//
// "group" is 32, 64 or 128 for q8_group and q4_group and 0 for the other kinds.
// "scale_offset" is 0 when there is no scale block. Norm weights and biases are
// always f32. The linears and the embedding all have the kind that "quant" asks
// for: f32 for f32; q8_row for int8 and int8-dot; q8_group with that group for
// int8-g32, int8-g64 and int8-g128; bf16 for bf16; q4_group, with the same group
// everywhere, for int4 and int4-rtn.
//
// One exception: in an int4 or int4-rtn file the embedding is either q4_group,
// with the group of the linears, or q8_row, quantized like the embedding of an
// int8 file (quantize_rows_q8). Its "kind" says which, and a reader accepts
// both. The linears are q4_group either way.
//
// Offsets count from D and are multiples of 64. In the order of "tensors", each
// tensor's data block and then its scale block follow each other without
// overlap; the gap up to the next multiple of 64 is zero bytes. The file ends
// with the last byte of the last block. A reader ignores header keys it does not
// know; anything an older reader would misunderstand needs a new version.

/// First four bytes of every `.uinfer` file (no terminating zero).
inline constexpr char kUinferMagic[4] = {'U', 'I', 'N', 'F'};

/// The only version this header describes, and the only one read_uinfer accepts.
inline constexpr uint32_t kUinferVersion = 1;

/// Alignment in bytes of the data section and of every block in it.
inline constexpr size_t kUinferAlignment = 64;

/// Writes `weights` to `out` as a `.uinfer` file of version kUinferVersion whose
/// "quant" is quant_name(quant). Nothing is converted: `weights` must already be
/// stored the way `quant` needs (see LoadOptions::Quant), so Int8 weights can be
/// written as Int8 or Int8Dot, and Int4Rtn weights as Int4Rtn but not as Int4.
/// For Int4 and Int4Rtn the embedding is written from whichever of `q_embed`
/// (group 0) and `q4_embed` is filled; both or neither is an Error.
///
/// Throws Error when the storage does not match `quant`, when a matrix does not
/// have the shape that `weights.config` implies, or when writing fails. The file
/// is written under a temporary name in the same folder and then renamed, so
/// after an Error `out` is what it was before.
void write_uinfer(const std::filesystem::path& out, const Weights& weights,
                  LoadOptions::Quant quant);

/// Reads a `.uinfer` file and copies its blocks into the returned Weights, bit
/// for bit, with `config`, `quant` and `is_q8` set. For Int4 and Int4Rtn exactly
/// one of `q_embed` and `q4_embed` is filled, as the file says. The file is not
/// needed afterwards.
///
/// Throws Error, naming the file and the tensor or header field, when the file
/// cannot be opened or read, the magic is wrong, the version is not
/// kUinferVersion, the header is cut off or malformed, a tensor is missing,
/// unexpected or listed twice, a kind, group, shape or size does not fit the
/// rules above, an offset is not a multiple of 64, or a block overlaps another
/// one or ends past the end of the file. Offsets and sizes are checked before
/// any block is read, so a damaged file never causes an access outside the file
/// or a buffer.
Weights read_uinfer(const std::filesystem::path& file);

}  // namespace uinfer
