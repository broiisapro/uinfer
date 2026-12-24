#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "uinfer/model.h"
#include "uinfer/tensor.h"

namespace uinfer {

/// True when this binary contains the Metal backend and the system has a device
/// to run it on. Always false in builds without the CMake option UINFER_METAL.
/// The answer does not change while the process runs.
bool metal_available();

/// The forward pass of one Qwen2 model on the GPU, with its own KV cache.
///
/// This is a whole forward pass and not a KernelTable, because moving data to
/// the GPU and back for every kernel would cost more than the GPU saves. The
/// weights are uploaded once, and keys and values never leave the device, so one
/// MetalForward holds exactly one sequence.
///
/// Not thread-safe.
class MetalForward {
 public:
  /// Uploads `weights` and allocates a cache for `max_seq` positions (>= 1).
  /// `weights` is not needed afterwards. Throws Error when metal_available() is
  /// false, with a message that starts with "metal backend unavailable: ", when
  /// the backend cannot run `weights.quant`, or when the device runs out of
  /// memory.
  static std::unique_ptr<MetalForward> create(const Weights& weights, int max_seq);

  ~MetalForward();
  MetalForward(const MetalForward&) = delete;
  MetalForward& operator=(const MetalForward&) = delete;

  /// Same meaning as Qwen2Model::forward, with the cache in this object: runs
  /// `tokens` at positions [pos0, pos0 + n), writes the last token's `vocab`
  /// logits, or `[n, vocab]` when `all_logits` is true, and returns when they
  /// are in `logits`. `pos0` must equal size(). Throws Error on the same invalid
  /// arguments as Qwen2Model::forward; the cache is unchanged then.
  void forward(std::span<const int32_t> tokens, int pos0, std::span<float> logits,
               bool all_logits = false);

  /// Keeps the first n positions of the cache; requires 0 <= n <= size() (Error
  /// otherwise). Going back and running other tokens gives the same logits as a
  /// fresh run of the shorter sequence.
  void truncate(int n);

  /// Number of positions in the cache.
  int size() const;

 private:
  struct Impl;
  explicit MetalForward(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Single kernels, only so that tests can compare each one with the reference.
// Each copies its inputs to the device, runs one kernel, waits, and copies the
// result back. The meaning is that of the KernelTable entry of the same name,
// without a thread pool. All of them throw Error when metal_available() is
// false.

/// y[M] = W[M,K] * x[K] + bias[M]; `bias` may be nullptr. See
/// KernelTable::gemv_f32.
void metal_gemv_f32(const float* W, const float* x, const float* bias, float* y, int M, int K);

/// y[rows] = W * x[cols] + bias[rows], `W.group == 0`; `bias` may be nullptr. See
/// KernelTable::gemv_q8.
void metal_gemv_q8(const QMatrix8& W, const float* x, const float* bias, float* y);

/// y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]. See KernelTable::rmsnorm.
void metal_rmsnorm(const float* x, const float* w, float* y, int n, float eps);

/// Rotates `v [n_heads, head_dim]` in place. `cos` and `sin` hold head_dim / 2
/// entries each. See KernelTable::rope.
void metal_rope(float* v, int n_heads, int head_dim, const float* cos, const float* sin);

/// out[i] = gate[i] * sigmoid(gate[i]) * up[i]. See KernelTable::silu_mul.
void metal_silu_mul(const float* gate, const float* up, float* out, int n);

/// Attention of one query position over `n_pos` cached positions (>= 1).
/// `q` is `[n_heads, head_dim]`, `k` and `v` are
/// `[n_kv_heads, n_pos, head_dim]`, `out` is `[n_heads, head_dim]`. Head h reads
/// KV head g = h / (n_heads / n_kv_heads):
///   a = softmax over p of dot(q[h], k[g, p]) / sqrt(head_dim);
///   out[h] = sum_p a[p] * v[g, p].
void metal_attention(const float* q, const float* k, const float* v, int n_heads, int n_kv_heads,
                     int head_dim, int n_pos, float* out);

}  // namespace uinfer
