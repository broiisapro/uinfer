#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>

#include "uinfer/kernels.h"
#include "uinfer/kv_cache.h"
#include "uinfer/metal.h"
#include "uinfer/model.h"
#include "uinfer/threadpool.h"

namespace uinfer::detail {

/// Throws Error, starting with "metal backend unavailable: ", when the graphics
/// backend cannot be used. Meant to be called before a model is read.
void RequireMetal();

/// A Qwen2Model on the graphics backend. MetalForward keeps the keys and values
/// on the device, so the caller's KVCache only counts positions here; its memory
/// stays unused.
class MetalSession {
 public:
  /// `weights` must be valid and in the format to run.
  MetalSession(const Weights& weights, int max_seq);

  /// Qwen2Model::forward. Only one sequence is on the device: `cache` may go
  /// back to an earlier position or start again at 0, but another cache cannot
  /// continue in the middle; that is an Error. A copy is another cache, even
  /// when it is copied back into the first one.
  void forward(std::span<const int32_t> tokens, int pos0, KVCache& cache, std::span<float> logits,
               bool all_logits);

  const ModelConfig& config() const { return config_; }
  /// The most positions that fit on the device and in the model.
  int max_positions() const { return std::min(config_.max_pos, max_seq_); }
  /// The reference kernels under the name "metal", for callers that read the
  /// backend's name or use a kernel on its own.
  const KernelTable& kernels() const { return kernels_; }
  ThreadPool& pool() { return pool_; }

 private:
  ModelConfig config_;
  int max_seq_ = 0;
  std::unique_ptr<MetalForward> device_;
  uint64_t owner_ = 0;  // KVCache::id() of the sequence on the device.
  KernelTable kernels_;
  ThreadPool pool_{1};
};

}  // namespace uinfer::detail
