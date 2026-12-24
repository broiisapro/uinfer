#include <uinfer/metal.h>

#include <cstring>
#include <string>

#include <uinfer/error.h>

#include "metal_engine.h"

namespace uinfer {
namespace {

using metal::Buffer;
using metal::Engine;

size_t Bytes(int64_t floats) { return static_cast<size_t>(floats) * sizeof(float); }

void CopyOut(const Buffer& from, float* to, int64_t floats) {
  std::memcpy(to, from->contents(), Bytes(floats));
}

}  // namespace

bool metal_available() { return Engine::get() != nullptr; }

void metal_gemv_f32(const float* W, const float* x, const float* bias, float* y, int M, int K) {
  Engine& engine = metal::require_engine();
  const metal::Matrix matrix = {engine.make_buffer(W, Bytes(int64_t{M} * K)),
                                {},
                                metal::WeightType::F32,
                                static_cast<uint32_t>(M),
                                static_cast<uint32_t>(K)};
  const Buffer in = engine.make_buffer(x, Bytes(K));
  const Buffer add = bias != nullptr ? engine.make_buffer(bias, Bytes(M)) : Buffer{};
  const Buffer out = engine.make_buffer(Bytes(M));
  Engine::Pass pass(engine);
  pass.matmul(matrix, in.get(), 0, add.get(), out.get(), 1);
  pass.finish();
  CopyOut(out, y, M);
}

void metal_gemv_q8(const QMatrix8& W, const float* x, const float* bias, float* y) {
  Engine& engine = metal::require_engine();
  if (W.group != 0) {
    throw Error("metal_gemv_q8: needs one scale per row (group 0), got group " +
                std::to_string(W.group));
  }
  const metal::Matrix matrix = {
      engine.make_buffer(W.q, static_cast<size_t>(W.rows) * static_cast<size_t>(W.cols)),
      engine.make_buffer(W.scale, Bytes(W.rows)), metal::WeightType::Q8,
      static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols)};
  const Buffer in = engine.make_buffer(x, Bytes(W.cols));
  const Buffer add = bias != nullptr ? engine.make_buffer(bias, Bytes(W.rows)) : Buffer{};
  const Buffer out = engine.make_buffer(Bytes(W.rows));
  Engine::Pass pass(engine);
  pass.matmul(matrix, in.get(), 0, add.get(), out.get(), 1);
  pass.finish();
  CopyOut(out, y, W.rows);
}

void metal_rmsnorm(const float* x, const float* w, float* y, int n, float eps) {
  Engine& engine = metal::require_engine();
  if (n < 1) {
    throw Error("metal_rmsnorm: n must be >= 1, got " + std::to_string(n));
  }
  const Buffer in = engine.make_buffer(x, Bytes(n));
  const Buffer weight = engine.make_buffer(w, Bytes(n));
  const Buffer out = engine.make_buffer(Bytes(n));
  Engine::Pass pass(engine);
  pass.rmsnorm(in.get(), weight.get(), out.get(), 1, {static_cast<uint32_t>(n), eps});
  pass.finish();
  CopyOut(out, y, n);
}

void metal_rope(float* v, int n_heads, int head_dim, const float* cos, const float* sin) {
  Engine& engine = metal::require_engine();
  const int64_t floats = int64_t{n_heads} * head_dim;
  const Buffer values = engine.make_buffer(v, Bytes(floats));
  const Buffer cos_row = engine.make_buffer(cos, Bytes(head_dim / 2));
  const Buffer sin_row = engine.make_buffer(sin, Bytes(head_dim / 2));
  const uint32_t dim = static_cast<uint32_t>(head_dim);
  Engine::Pass pass(engine);
  pass.rope(values.get(), values.get(), 0, cos_row.get(), sin_row.get(), 1,
            {static_cast<uint32_t>(n_heads), dim, 0, 1, dim, 0});
  pass.finish();
  CopyOut(values, v, floats);
}

void metal_silu_mul(const float* gate, const float* up, float* out, int n) {
  Engine& engine = metal::require_engine();
  if (n == 0) {
    return;
  }
  const Buffer gates = engine.make_buffer(gate, Bytes(n));
  const Buffer ups = engine.make_buffer(up, Bytes(n));
  Engine::Pass pass(engine);
  pass.silu_mul(gates.get(), ups.get(), gates.get(), static_cast<size_t>(n));
  pass.finish();
  CopyOut(gates, out, n);
}

void metal_attention(const float* q, const float* k, const float* v, int n_heads, int n_kv_heads,
                     int head_dim, int n_pos, float* out) {
  Engine& engine = metal::require_engine();
  if (n_pos < 1 || n_kv_heads < 1 || n_heads % n_kv_heads != 0 || head_dim < 1 ||
      head_dim > metal::kMaxHeadDim) {
    throw Error(
        "metal_attention: needs n_pos >= 1, n_heads a multiple of n_kv_heads, and "
        "head_dim from 1 to " +
        std::to_string(metal::kMaxHeadDim));
  }
  const int64_t cached = int64_t{n_kv_heads} * n_pos * head_dim;
  const Buffer queries = engine.make_buffer(q, Bytes(int64_t{n_heads} * head_dim));
  const Buffer keys = engine.make_buffer(k, Bytes(cached));
  const Buffer values = engine.make_buffer(v, Bytes(cached));
  const Buffer result = engine.make_buffer(Bytes(int64_t{n_heads} * head_dim));
  Engine::Pass pass(engine);
  pass.attention(queries.get(), keys.get(), values.get(), 0, result.get(), 1,
                 {static_cast<uint32_t>(n_heads), static_cast<uint32_t>(n_heads / n_kv_heads),
                  static_cast<uint32_t>(head_dim), static_cast<uint32_t>(n_pos - 1),
                  static_cast<uint32_t>(n_pos * head_dim)});
  pass.finish();
  CopyOut(result, out, int64_t{n_heads} * head_dim);
}

}  // namespace uinfer
