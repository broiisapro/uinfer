#pragma once

#include <vector>

namespace uinfer {

/// Precomputed RoPE cos/sin tables for one head dimension.
///
/// The table holds `max_pos` rows of `head_dim / 2` f32 entries each:
/// `cos[pos][i] = cos(pos * rope_theta^(-2i/head_dim))` and the matching sine,
/// with the angle computed in double precision from the 0-based position.
/// Positions cover `[0, max_pos)`; every accessor validates `pos`.
///
/// This class is internal to `src/model/` (it is not part of the public
/// interface): the model owns one instance and passes `cos(pos)`/`sin(pos)`
/// row pointers to the `rope` kernel, which expects exactly `head_dim / 2`
/// entries.
class RopeTable {
 public:
  /// Builds the whole table. Requires `max_pos >= 1`, `head_dim >= 2` and
  /// even, and a positive `theta`; throws Error otherwise.
  RopeTable(int max_pos, int head_dim, double theta);

  int max_pos() const;
  int head_dim() const;
  int half_dim() const;

  /// Row of `head_dim / 2` cosine values for `pos` (0-based); throws Error
  /// when `pos` is outside [0, max_pos()).
  const float* cos(int pos) const;

  /// Row of `head_dim / 2` sine values for `pos` (0-based); throws Error
  /// when `pos` is outside [0, max_pos()).
  const float* sin(int pos) const;

 private:
  int max_pos_ = 0;
  int head_dim_ = 0;
  std::vector<float> cos_;
  std::vector<float> sin_;
};

}  // namespace uinfer
