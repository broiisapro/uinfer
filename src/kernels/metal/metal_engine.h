#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

// The device, the compiled shaders and one encoder function per kernel. Internal
// to src/kernels/metal and tests/metal.
namespace uinfer::metal {

using Buffer = NS::SharedPtr<MTL::Buffer>;

// Weight formats of the matrix product. F16 is IEEE half precision.
enum class WeightType { F32, F16, Bf16, Q8 };

struct MatmulParams {
  uint32_t tokens, rows, cols, first_token, first_row, has_bias;
};
struct NormParams {
  uint32_t n;
  float eps;
};
struct RopeParams {
  uint32_t heads, head_dim, first_pos, rotate, head_stride, pos_stride;
};
struct AttentionParams {
  uint32_t heads, group, head_dim, first_pos, stride;
};

constexpr int kMaxHeadDim = 256;

// A weight matrix on the device; `scale` is set for Q8 only.
struct Matrix {
  Buffer w;
  Buffer scale;
  WeightType type = WeightType::F32;
  uint32_t rows = 0;
  uint32_t cols = 0;
};

class Engine {
 public:
  // The process-wide engine, or nullptr when there is no device.
  static Engine* get();

  // Shared memory that both sides see. Throws Error when the device is full.
  Buffer make_buffer(size_t bytes);
  Buffer make_buffer(const void* data, size_t bytes);

  // One command buffer: each encode call sees the results of the ones before it,
  // unless independent() came in between. finish() waits for all of them and throws
  // Error if the device reported one.
  class Pass {
   public:
    explicit Pass(Engine& engine);
    ~Pass();
    Pass(const Pass&) = delete;
    Pass& operator=(const Pass&) = delete;

    // y[tokens][rows] = x[tokens][cols] * w^T + bias; `bias` may be null.
    // `x_offset` counts floats.
    void matmul(const Matrix& w, MTL::Buffer* x, size_t x_offset, MTL::Buffer* bias, MTL::Buffer* y,
                uint32_t tokens);
    void rmsnorm(MTL::Buffer* x, MTL::Buffer* w, MTL::Buffer* y, uint32_t tokens,
                 const NormParams& params);
    // `out_offset` counts floats.
    void rope(MTL::Buffer* v, MTL::Buffer* out, size_t out_offset, MTL::Buffer* cos,
              MTL::Buffer* sin, uint32_t tokens, const RopeParams& params);
    void attention(MTL::Buffer* q, MTL::Buffer* k, MTL::Buffer* v, size_t kv_offset,
                   MTL::Buffer* out, uint32_t tokens, const AttentionParams& params);
    void silu_mul(MTL::Buffer* gate, MTL::Buffer* up, MTL::Buffer* out, size_t n);
    void add(MTL::Buffer* x, MTL::Buffer* y, size_t n);
    // Promises that the next call neither reads nor writes what the last one
    // writes, nor writes what it reads, nor any call since the last one without
    // this promise. The device may then run them side by side.
    void independent() { independent_ = true; }
    void finish();

   private:
    // Every public call starts here: waits for the calls before it.
    void begin();
    void run(const char* kernel, MTL::Size grid);
    // `groups` threadgroups of one SIMD group each.
    void run_groups(const char* kernel, MTL::Size groups);
    void matmul_part(const char* kernel, const Matrix& w, MatmulParams params, uint32_t token_tiles,
                     uint32_t row_tiles);

    Engine& engine_;
    NS::SharedPtr<NS::AutoreleasePool> pool_;
    MTL::CommandBuffer* commands_ = nullptr;
    MTL::ComputeCommandEncoder* encoder_ = nullptr;
    bool independent_ = false;
  };

 private:
  explicit Engine(NS::SharedPtr<MTL::Device> device);
  MTL::ComputePipelineState* pipeline(const std::string& name);

  NS::SharedPtr<MTL::Device> device_;
  // Whether the device multiplies 8x8 matrices. Without that, products take one
  // token at a time and give the same results.
  bool has_matrices_ = false;
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::Library> library_;
  std::mutex mutex_;
  std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines_;
};

// The engine, or an Error that starts with "metal backend unavailable: ".
Engine& require_engine();

}  // namespace uinfer::metal
