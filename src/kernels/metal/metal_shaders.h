#pragma once

namespace uinfer::metal {

// Compiled at run time with fast math off. The parameter structs mirror the ones
// in metal_engine.h.
inline constexpr const char* kShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MatmulParams { uint tokens, rows, cols, first_token, first_row, has_bias; };

// The sum of `value` over the threads of a SIMD group, joined pairwise in an order
// that is fixed by the thread index. simd_sum() does not promise one.
template <typename T>
T ordered_sum(T value, uint lanes) {
  for (uint step = lanes / 2; step > 0; step /= 2) value += simd_shuffle_down(value, ushort(step));
  return value;  // Complete in thread 0 only.
}

// Y[t, r] = X[t] . W[r] (* scale[r]) + bias[r] for a tile of NT tokens x NR rows.
// One SIMD group computes a tile: each of its threads takes every lanes-th group of
// four columns, which gives short loops and keeps the device busy with few rows.
// Every output adds in the same order, whatever the tile, so cutting the work
// differently never changes a result.
template <typename W4, typename W1, bool Scaled, uint NT, uint NR>
kernel void matmul(device const float* x [[buffer(0)]], device const W1* w [[buffer(1)]],
                   device const float* scale [[buffer(2)]], device const float* bias [[buffer(3)]],
                   device float* y [[buffer(4)]], constant MatmulParams& p [[buffer(5)]],
                   uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint lanes [[threads_per_simdgroup]]) {
  const uint t0 = p.first_token + tile.y * NT;
  const uint r0 = p.first_row + tile.x * NR;
  device const float* xt[NT];
  device const W1* wr[NR];
  float4 acc[NT][NR];
  for (uint t = 0; t < NT; ++t) {
    xt[t] = x + ulong(t0 + t) * p.cols;
    for (uint r = 0; r < NR; ++r) acc[t][r] = float4(0.0f);
  }
  for (uint r = 0; r < NR; ++r) wr[r] = w + ulong(r0 + r) * p.cols;
  const uint whole = p.cols / 4 * 4;
  for (uint j = lane * 4; j < whole; j += lanes * 4) {
    float4 wv[NR];
    for (uint r = 0; r < NR; ++r) wv[r] = float4(*(device const W4*)(wr[r] + j));
    for (uint t = 0; t < NT; ++t) {
      const float4 xv = float4(*(device const packed_float4*)(xt[t] + j));
      for (uint r = 0; r < NR; ++r) acc[t][r] = fma(wv[r], xv, acc[t][r]);
    }
  }
  for (uint t = 0; t < NT; ++t) {
    for (uint r = 0; r < NR; ++r) {
      const float4 a = ordered_sum(acc[t][r], lanes);
      if (lane != 0) continue;
      float sum = (a.x + a.y) + (a.z + a.w);
      for (uint j = whole; j < p.cols; ++j) sum = fma(float(wr[r][j]), xt[t][j], sum);
      if (Scaled) sum *= scale[r0 + r];
      if (p.has_bias != 0) sum += bias[r0 + r];
      y[ulong(t0 + t) * p.rows + r0 + r] = sum;
    }
  }
}

#define UINFER_MATMUL(NAME, W4, W1, SCALED)                                                        \
  template [[host_name("matmul_" NAME "_4x4")]] kernel void matmul<W4, W1, SCALED, 4, 4>(          \
      device const float*, device const W1*, device const float*, device const float*,             \
      device float*, constant MatmulParams&, uint2, uint, uint);                                               \
  template [[host_name("matmul_" NAME "_1x4")]] kernel void matmul<W4, W1, SCALED, 1, 4>(          \
      device const float*, device const W1*, device const float*, device const float*,             \
      device float*, constant MatmulParams&, uint2, uint, uint);                                               \
  template [[host_name("matmul_" NAME "_1x1")]] kernel void matmul<W4, W1, SCALED, 1, 1>(          \
      device const float*, device const W1*, device const float*, device const float*,             \
      device float*, constant MatmulParams&, uint2, uint, uint);

UINFER_MATMUL("f32", packed_float4, float, false)
UINFER_MATMUL("f16", packed_half4, half, false)
UINFER_MATMUL("q8", packed_char4, char, true)
#if __METAL_VERSION__ >= 310
UINFER_MATMUL("bf16", packed_bfloat4, bfloat, false)
#endif

struct NormParams { uint n; float eps; };

// One token per SIMD group: y = x / sqrt(mean(x^2) + eps) * w.
kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* y [[buffer(2)]], constant NormParams& p [[buffer(3)]],
                    uint token [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint lanes [[threads_per_simdgroup]]) {
  device const float* in = x + ulong(token) * p.n;
  device float* out = y + ulong(token) * p.n;
  // Scaled by the largest element, so squares neither overflow nor vanish.
  float largest = 0.0f;
  for (uint i = lane; i < p.n; i += lanes) largest = max(largest, abs(in[i]));
  largest = simd_max(largest);
  if (largest == 0.0f) {
    // Zeros, or NaN, which max() skips and the product keeps.
    for (uint i = lane; i < p.n; i += lanes) out[i] = in[i] * w[i];
    return;
  }
  float sum = 0.0f;
  for (uint i = lane; i < p.n; i += lanes) sum = fma(in[i] / largest, in[i] / largest, sum);
  sum = simd_broadcast_first(ordered_sum(sum, lanes));
  const float norm = precise::sqrt(sum / float(p.n) + p.eps / largest / largest);
  for (uint i = lane; i < p.n; i += lanes) out[i] = in[i] / largest / norm * w[i];
}

struct RopeParams { uint heads, head_dim, first_pos, rotate, head_stride, pos_stride; };

// Rotates (or only copies) v[token][head][head_dim]. The output strides let the
// same kernel work in place and write into the cache.
kernel void rope(device const float* v [[buffer(0)]], device float* out [[buffer(1)]],
                 device const float* cos_table [[buffer(2)]],
                 device const float* sin_table [[buffer(3)]], constant RopeParams& p [[buffer(4)]],
                 uint3 at [[thread_position_in_grid]]) {
  const uint half_dim = p.head_dim / 2;
  const uint i = at.x;
  device const float* in = v + (ulong(at.z) * p.heads + at.y) * p.head_dim;
  device float* to = out + ulong(at.y) * p.head_stride + ulong(at.z) * p.pos_stride;
  const float v0 = in[i];
  const float v1 = in[i + half_dim];
  float c = 1.0f;
  float s = 0.0f;
  if (p.rotate != 0) {
    const ulong row = ulong(p.first_pos + at.z) * half_dim + i;
    c = cos_table[row];
    s = sin_table[row];
  }
  to[i] = v0 * c - v1 * s;
  to[i + half_dim] = v1 * c + v0 * s;
}

struct AttentionParams { uint heads, group, head_dim, first_pos, stride; };

constant uint kMaxHeadDim = 256;

// One SIMD group per query head and token. Each SIMD lane takes every
// simd_size-th cached position; the scores are computed twice, once for their
// maximum and once for the softmax, so nothing has to be stored.
kernel void attention(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                      device const float* v [[buffer(2)]], device float* out [[buffer(3)]],
                      constant AttentionParams& p [[buffer(4)]],
                      uint2 group_at [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint lanes [[threads_per_simdgroup]]) {
  const uint head = group_at.x;
  const uint token = group_at.y;
  const uint positions = p.first_pos + token + 1;
  const ulong kv_offset = ulong(head / p.group) * p.stride;
  device const float* qh = q + (ulong(token) * p.heads + head) * p.head_dim;
  device const float* keys = k + kv_offset;
  device const float* values = v + kv_offset;
  const float to_score = 1.0f / precise::sqrt(float(p.head_dim));

  float largest = -INFINITY;
  for (uint t = lane; t < positions; t += lanes) {
    float score = 0.0f;
    device const float* key = keys + ulong(t) * p.head_dim;
    for (uint i = 0; i < p.head_dim; ++i) score = fma(qh[i], key[i], score);
    largest = max(largest, score * to_score);
  }
  largest = simd_max(largest);

  float total = 0.0f;
  float sum[kMaxHeadDim];
  for (uint i = 0; i < p.head_dim; ++i) sum[i] = 0.0f;
  for (uint t = lane; t < positions; t += lanes) {
    float score = 0.0f;
    device const float* key = keys + ulong(t) * p.head_dim;
    for (uint i = 0; i < p.head_dim; ++i) score = fma(qh[i], key[i], score);
    const float a = precise::exp(score * to_score - largest);
    total += a;
    device const float* value = values + ulong(t) * p.head_dim;
    for (uint i = 0; i < p.head_dim; ++i) sum[i] = fma(a, value[i], sum[i]);
  }
  total = simd_sum(total);
  device float* to = out + (ulong(token) * p.heads + head) * p.head_dim;
  for (uint i = 0; i < p.head_dim; ++i) {
    const float joined = simd_sum(sum[i]);
    if (lane == 0) to[i] = joined / total;
  }
}

kernel void silu_mul(device const float* gate [[buffer(0)]], device const float* up [[buffer(1)]],
                     device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  out[i] = gate[i] / (1.0f + precise::exp(-gate[i])) * up[i];
}

kernel void add(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  x[i] += y[i];
}
)METAL";

}  // namespace uinfer::metal
