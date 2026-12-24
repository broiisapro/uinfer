#pragma once

#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>

#include "uinfer/config.h"

namespace uinfer {

/// f32 key/value cache for one sequence, laid out as
/// `[layer][kv_head][pos][head_dim]` (pos-major inner: attention for one KV
/// head streams contiguous positions).
///
/// Allocation: both K and V for `max_seq` positions are allocated at
/// construction; there are no later reallocations. Positions are 0-based, and
/// `k(l, h, p)` / `v(l, h, p)` return the head_dim-float row for exactly one
/// (layer, kv_head, position) triple. Phase 1 always writes position
/// `pos0 + i` before attending over it (the model writes K/V and then
/// attends, so a mistake in the write offset is an off-by-one in the
/// attention window).
///
/// State: `size()` is the number of valid positions [0, size); a fresh cache
/// has size 0. `set_size(n)` moves that boundary and requires
/// 0 <= n <= max_seq(). `truncate(n)` keeps the first n positions and
/// requires 0 <= n <= size(), so it never grows the sequence. `clear()` is
/// truncate(0). Out-of-range values throw Error.
///
/// Error behaviour: any accessor with `pos >= max_seq()` throws Error; a
/// position >= size() is not an error at the pointer-accessor level (the
/// memory exists) but attention must only read [0, size).
///
/// Identity: `id()` tells a holder of data outside the cache, such as a graphics
/// device, whether that data still belongs to it. The address is not enough: a
/// cache can be replaced by an older copy or by a new cache at the same place.
///
/// Ownership/thread safety: the cache owns its buffers and is not safe for
/// concurrent mutation; a sequence's cache is used by one thread at a time.
class KVCache {
 public:
  /// Allocates capacity for `max_seq` positions (must be >= 1) for the given
  /// config (layers, kv heads, head_dim; max_pos is not consulted).
  KVCache(const ModelConfig& config, int max_seq);

  /// Pointer to the head_dim f32 values of key `layer`/`kv_head` at `pos`.
  /// Valid until the cache is destroyed; throws Error on out-of-range
  /// layer/kv_head/pos (callers normally pass positions they just wrote).
  float* k(int layer, int kv_head, int pos);
  float* v(int layer, int kv_head, int pos);

  /// Number of valid positions, in [0, max_seq()].
  int size() const;

  /// Sets the valid-position boundary; requires 0 <= n <= max_seq().
  void set_size(int n);

  /// Keeps positions [0, n) and drops the rest; requires
  /// 0 <= n <= size() (never grows the sequence).
  void truncate(int n);

  /// Equivalent to truncate(0).
  void clear();

  /// Fixed capacity given at construction.
  int max_seq() const;

  /// The model config this cache was constructed with.
  const ModelConfig& config() const;

  /// A number that no other cache of this process has or had. A cache gets a new
  /// one when it is constructed, when it is a copy, and when another cache is
  /// copied into it. A move takes the number along, and the source gets a new
  /// one. Reading, writing and changing `size()` keep it. Never 0.
  uint64_t id() const { return identity_.value; }

 private:
  struct Identity {
    Identity() = default;
    Identity(const Identity&) {}
    Identity(Identity&& other) noexcept : value(std::exchange(other.value, next())) {}
    Identity& operator=(const Identity& other) {
      if (this != &other) {
        value = next();
      }
      return *this;
    }
    Identity& operator=(Identity&& other) noexcept {
      if (this != &other) {
        value = std::exchange(other.value, next());
      }
      return *this;
    }

    static uint64_t next() noexcept {
      static std::atomic<uint64_t> last{0};
      return ++last;
    }

    uint64_t value = next();
  };

  Identity identity_;
  ModelConfig config_;
  int max_seq_ = 0;
  int size_ = 0;
  /// Row-major `[n_layers][n_kv_heads][max_seq][head_dim]` for keys and
  /// values; element (l, h, p, d) lives at index
  /// `((l * n_kv_heads + h) * max_seq + p) * head_dim + d`.
  std::vector<float> k_;
  std::vector<float> v_;
};

}  // namespace uinfer
