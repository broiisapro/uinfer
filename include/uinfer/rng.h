#pragma once

#include <cstdint>

namespace uinfer {

/// Project-owned PRNG: xoshiro256** seeded through SplitMix64.
///
/// The bit stream is fully specified by the algorithm and the seed: no
/// std::uniform_*_distribution (implementation-defined output) is ever used,
/// so sampling is bit-identical across platforms and compilers for the same
/// seed and call sequence. One instance belongs to one sampling stream; it is
/// not thread-safe.
class Rng {
 public:
  /// Seeds the state with SplitMix64: four successive outputs of
  /// `state64 += 0x9E3779B97F4A7C15; z = mix(state64)` fill the xoshiro256**
  /// state. Any seed (including 0) is valid.
  explicit Rng(uint64_t seed);

  /// Next 64-bit xoshiro256** output.
  uint64_t next_u64();

  /// Uniform double in [0, 1): `(next_u64() >> 11) * 0x1.0p-53`.
  double next_double();

 private:
  uint64_t state_[4];
};

}  // namespace uinfer
