#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include "metal_engine.h"

#include <algorithm>
#include <cstring>

#include <uinfer/error.h>

#include "metal_shaders.h"

namespace uinfer::metal {
namespace {

std::string Describe(NS::Error* error) {
  return error != nullptr ? error->localizedDescription()->utf8String() : "unknown error";
}

const char* TypeName(WeightType type) {
  switch (type) {
    case WeightType::F32:
      return "f32";
    case WeightType::F16:
      return "f16";
    case WeightType::Bf16:
      return "bf16";
    case WeightType::Q8:
      return "q8";
  }
  return "?";
}

// The tile of the matmul kernels, their local memory, and from how many tokens on a
// tile that is not full beats one token at a time.
constexpr uint32_t kMatmulTokens = 8;
constexpr uint32_t kMatmulRows = 32;
constexpr uint32_t kMatmulCols = 64;
constexpr uint32_t kMatmulLocalBytes = (kMatmulRows + kMatmulTokens) * kMatmulCols * 4;
constexpr uint32_t kMatmulMinTokens = 5;

}  // namespace

Engine* Engine::get() {
  // Kept until the process ends: other static objects may still use the device.
  static Engine* const engine = []() -> Engine* {
    NS::SharedPtr<MTL::Device> device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
    return device ? new Engine(device) : nullptr;
  }();
  return engine;
}

Engine& require_engine() {
  Engine* engine = Engine::get();
  if (engine == nullptr) {
    throw Error("metal backend unavailable: this system has no Metal device");
  }
  return *engine;
}

Engine::Engine(NS::SharedPtr<MTL::Device> device) : device_(std::move(device)) {
  queue_ = NS::TransferPtr(device_->newCommandQueue());
  has_matrices_ = device_->supportsFamily(MTL::GPUFamilyApple7);
}

MTL::ComputePipelineState* Engine::pipeline(const std::string& name) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!library_) {
    const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setFastMathEnabled(false);
    NS::Error* error = nullptr;
    library_ = NS::TransferPtr(device_->newLibrary(
        NS::String::string(kShaderSource, NS::UTF8StringEncoding), options.get(), &error));
    if (!library_) {
      throw Error("metal: the shaders do not compile: " + Describe(error));
    }
  }
  NS::SharedPtr<MTL::ComputePipelineState>& entry = pipelines_[name];
  if (!entry) {
    const auto function = NS::TransferPtr(
        library_->newFunction(NS::String::string(name.c_str(), NS::UTF8StringEncoding)));
    if (!function) {
      throw Error("metal: this system's Metal version has no kernel " + name);
    }
    NS::Error* error = nullptr;
    entry = NS::TransferPtr(device_->newComputePipelineState(function.get(), &error));
    if (!entry) {
      throw Error("metal: cannot build kernel " + name + ": " + Describe(error));
    }
  }
  return entry.get();
}

Buffer Engine::make_buffer(size_t bytes) {
  // Metal has no empty buffers.
  Buffer buffer = NS::TransferPtr(
      device_->newBuffer(std::max<size_t>(bytes, 16), MTL::ResourceStorageModeShared));
  if (!buffer) {
    throw Error("metal: the device cannot allocate " + std::to_string(bytes) + " bytes");
  }
  return buffer;
}

Buffer Engine::make_buffer(const void* data, size_t bytes) {
  Buffer buffer = make_buffer(bytes);
  if (bytes > 0) {
    std::memcpy(buffer->contents(), data, bytes);
  }
  return buffer;
}

Engine::Pass::Pass(Engine& engine)
    : engine_(engine), pool_(NS::TransferPtr(NS::AutoreleasePool::alloc()->init())) {
  commands_ = engine_.queue_->commandBuffer();
  // The device may overlap what a concurrent encoder gets; begin() adds the barriers.
  encoder_ = commands_ != nullptr ? commands_->computeCommandEncoder(MTL::DispatchTypeConcurrent)
                                  : nullptr;
  if (encoder_ == nullptr) {
    throw Error("metal: the device gives no command buffer");
  }
}

Engine::Pass::~Pass() {
  if (encoder_ != nullptr) {
    encoder_->endEncoding();  // An encoder must be ended even if it is dropped.
  }
}

void Engine::Pass::finish() {
  encoder_->endEncoding();
  encoder_ = nullptr;
  commands_->commit();
  commands_->waitUntilCompleted();
  if (commands_->status() != MTL::CommandBufferStatusCompleted) {
    throw Error("metal: the device failed: " + Describe(commands_->error()));
  }
}

void Engine::Pass::begin() {
  if (!independent_) {
    encoder_->memoryBarrier(MTL::BarrierScopeBuffers);
  }
  independent_ = false;
}

void Engine::Pass::run_groups(const char* kernel, MTL::Size groups) {
  MTL::ComputePipelineState* state = engine_.pipeline(kernel);
  encoder_->setComputePipelineState(state);
  encoder_->dispatchThreadgroups(groups, MTL::Size(state->threadExecutionWidth(), 1, 1));
}

void Engine::Pass::run(const char* kernel, MTL::Size grid) {
  MTL::ComputePipelineState* state = engine_.pipeline(kernel);
  encoder_->setComputePipelineState(state);
  const NS::UInteger width = std::min<NS::UInteger>(grid.width, state->threadExecutionWidth());
  const NS::UInteger height =
      std::min<NS::UInteger>(grid.height, state->maxTotalThreadsPerThreadgroup() / width);
  encoder_->dispatchThreads(grid, MTL::Size(width, std::min<NS::UInteger>(height, 4), 1));
}

void Engine::Pass::matmul_part(const char* kernel, const Matrix& w, MatmulParams params,
                               uint32_t token_tiles, uint32_t row_tiles) {
  if (token_tiles == 0 || row_tiles == 0) {
    return;
  }
  encoder_->setBytes(&params, sizeof(params), 5);
  const std::string name = kernel;
  const size_t split = name.find('_');
  run_groups((name.substr(0, split) + "_" + TypeName(w.type) + name.substr(split)).c_str(),
             MTL::Size(row_tiles, token_tiles, 1));
}

void Engine::Pass::matmul(const Matrix& w, MTL::Buffer* x, size_t x_offset, MTL::Buffer* bias,
                          MTL::Buffer* y, uint32_t tokens) {
  begin();
  encoder_->setBuffer(x, x_offset * sizeof(float), 0);
  encoder_->setBuffer(w.w.get(), 0, 1);
  // Every slot needs a buffer; the kernels do not read the ones that are unused.
  encoder_->setBuffer(w.scale ? w.scale.get() : x, 0, 2);
  encoder_->setBuffer(bias != nullptr ? bias : x, 0, 3);
  encoder_->setBuffer(y, 0, 4);
  MatmulParams params = {tokens, w.rows, w.cols, 0, 0, bias != nullptr ? 1u : 0u};
  // The parts write different elements, so they need no barrier.
  uint32_t left = tokens;
  if (engine_.has_matrices_) {
    encoder_->setThreadgroupMemoryLength(kMatmulLocalBytes, 0);
    const uint32_t row_tiles = (w.rows + kMatmulRows - 1) / kMatmulRows;
    uint32_t tiles = tokens / kMatmulTokens;
    if (w.rows % kMatmulRows == 0 && w.cols % kMatmulCols == 0) {
      matmul_part("matmul_whole", w, params, tiles, row_tiles);
    } else {
      matmul_part("matmul_padded", w, params, tiles, row_tiles);
    }
    params.first_token = tiles * kMatmulTokens;
    left = tokens - params.first_token;
    if (left >= kMatmulMinTokens) {
      matmul_part("matmul_padded", w, params, 1, row_tiles);
      left = 0;
    }
  }
  matmul_part("matvec_4", w, params, left, w.rows / 4);
  params.first_row = w.rows / 4 * 4;
  matmul_part("matvec_1", w, params, left, w.rows % 4);
}

void Engine::Pass::rmsnorm(MTL::Buffer* x, MTL::Buffer* w, MTL::Buffer* y, uint32_t tokens,
                           const NormParams& params) {
  begin();
  encoder_->setBuffer(x, 0, 0);
  encoder_->setBuffer(w, 0, 1);
  encoder_->setBuffer(y, 0, 2);
  encoder_->setBytes(&params, sizeof(params), 3);
  run_groups("rmsnorm", MTL::Size(tokens, 1, 1));
}

void Engine::Pass::rope(MTL::Buffer* v, MTL::Buffer* out, size_t out_offset, MTL::Buffer* cos,
                        MTL::Buffer* sin, uint32_t tokens, const RopeParams& params) {
  begin();
  encoder_->setBuffer(v, 0, 0);
  encoder_->setBuffer(out, out_offset * sizeof(float), 1);
  encoder_->setBuffer(cos, 0, 2);
  encoder_->setBuffer(sin, 0, 3);
  encoder_->setBytes(&params, sizeof(params), 4);
  run("rope", MTL::Size(params.head_dim / 2, params.heads, tokens));
}

void Engine::Pass::attention(MTL::Buffer* q, MTL::Buffer* k, MTL::Buffer* v, size_t kv_offset,
                             MTL::Buffer* out, uint32_t tokens, const AttentionParams& params) {
  begin();
  encoder_->setBuffer(q, 0, 0);
  encoder_->setBuffer(k, kv_offset * sizeof(float), 1);
  encoder_->setBuffer(v, kv_offset * sizeof(float), 2);
  encoder_->setBuffer(out, 0, 3);
  encoder_->setBytes(&params, sizeof(params), 4);
  run_groups("attention", MTL::Size(params.heads, tokens, 1));
}

void Engine::Pass::silu_mul(MTL::Buffer* gate, MTL::Buffer* up, MTL::Buffer* out, size_t n) {
  begin();
  encoder_->setBuffer(gate, 0, 0);
  encoder_->setBuffer(up, 0, 1);
  encoder_->setBuffer(out, 0, 2);
  run("silu_mul", MTL::Size(n, 1, 1));
}

void Engine::Pass::add(MTL::Buffer* x, MTL::Buffer* y, size_t n) {
  begin();
  encoder_->setBuffer(x, 0, 0);
  encoder_->setBuffer(y, 0, 1);
  run("add", MTL::Size(n, 1, 1));
}

}  // namespace uinfer::metal
