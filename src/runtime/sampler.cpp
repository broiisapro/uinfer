#include <uinfer/error.h>
#include <uinfer/sampler.h>

namespace uinfer {

Sampler::Sampler(SamplerConfig config) : rng_(config.seed) { config_ = config; }

int32_t Sampler::sample(std::span<const float>) {
  throw Error("not implemented: uinfer::Sampler::sample");
}

}  // namespace uinfer
