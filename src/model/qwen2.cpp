#include <uinfer/error.h>
#include <uinfer/model.h>

#include <memory>
#include <utility>

namespace uinfer {

struct Qwen2Model::Impl {};

Qwen2Model::Qwen2Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen2Model::~Qwen2Model() = default;

std::unique_ptr<Qwen2Model> Qwen2Model::load(const std::filesystem::path&, const LoadOptions&) {
  throw Error("not implemented: uinfer::Qwen2Model::load");
}

std::unique_ptr<Qwen2Model> Qwen2Model::from_weights(Weights, const LoadOptions&) {
  throw Error("not implemented: uinfer::Qwen2Model::from_weights");
}

const ModelConfig& Qwen2Model::config() const {
  throw Error("not implemented: uinfer::Qwen2Model::config");
}

const KernelTable& Qwen2Model::kernels() const {
  throw Error("not implemented: uinfer::Qwen2Model::kernels");
}

ThreadPool& Qwen2Model::pool() { throw Error("not implemented: uinfer::Qwen2Model::pool"); }

void Qwen2Model::forward(std::span<const int32_t>, int, KVCache&, std::span<float>, bool) {
  throw Error("not implemented: uinfer::Qwen2Model::forward");
}

}  // namespace uinfer
