#include "metal_session.h"

#include <string>

#include <uinfer/error.h>

#include "qwen2_internal.h"

namespace uinfer::detail {

void RequireMetal() {
  if (!metal_available()) {
#if UINFER_HAVE_METAL
    throw Error("metal backend unavailable: this system has no Metal device");
#else
    throw Error("metal backend unavailable: this build does not contain it");
#endif
  }
}

MetalSession::MetalSession(const Weights& weights, int max_seq)
    : config_(weights.config),
      max_seq_(max_seq),
      device_(MetalForward::create(weights, max_seq)),
      kernels_(*kernels_for(Backend::Ref)) {
  kernels_.name = backend_name(Backend::Metal);
}

void MetalSession::forward(std::span<const int32_t> tokens, int pos0, KVCache& cache,
                           std::span<float> logits, bool all_logits) {
  ValidateForwardCall(config_, tokens, pos0, cache.max_seq(), cache.config(), logits.size(),
                      all_logits);
  const int end = pos0 + static_cast<int>(tokens.size());
  if (end > max_seq_) {
    throw Error("Qwen2Model::forward: positions [" + std::to_string(pos0) + ", " +
                std::to_string(end) + ") exceed the " + std::to_string(max_seq_) +
                " that the model was loaded for on the metal backend (max_seq)");
  }
  if (pos0 > device_->size() || (pos0 > 0 && owner_ != cache.id())) {
    throw Error(
        "Qwen2Model::forward: the metal backend keeps one sequence and cannot continue "
        "another one, or a copy of it, at position " +
        std::to_string(pos0));
  }
  device_->truncate(pos0);
  owner_ = cache.id();
  device_->forward(tokens, pos0, logits, all_logits);
  cache.set_size(end);
}

}  // namespace uinfer::detail
