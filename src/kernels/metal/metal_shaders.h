#pragma once

namespace uinfer::metal {

// Compiled at run time with fast math off. The parameter structs mirror the ones
// in metal_engine.h.
inline constexpr const char* kShaderSource = R"METAL(
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

struct MatmulParams { uint tokens, rows, cols, first_token, first_row, has_bias; };

// The sum of `value` over the threads of a SIMD group, neighbours joined first. Its
// order is fixed, which simd_sum() does not promise.
template <typename T>
T ordered_sum(T value, uint lanes) {
  for (uint step = 1; step < lanes; step *= 2) value += simd_shuffle_down(value, ushort(step));
  return value;  // Complete in thread 0 only.
}

// The matrix products: Y[t, r] = X[t] . W[r] (* scale[r]) + bias[r]. Both kernels
// add in the same order, so that cutting the work differently never changes a
// result: one chain of fused multiply-adds over kChain columns from left to right,
// neighbouring chains joined pairwise in blocks of 32, and the blocks in turn. The
// chain is what simdgroup_multiply_accumulate() computes.
constant uint kChain = 16;

// Four columns from j on, with zeros after the last column.
template <typename V4, typename V1>
float4 padded(device const V1* row, uint j, uint cols) {
  if (j + 4 <= cols) return float4(*(device const V4*)(row + j));
  float4 v = float4(0.0f);
  for (uint i = 0; j + i < cols; ++i) v[i] = float(row[j + i]);
  return v;
}

// One token times NR rows; each thread takes a chain.
template <typename W4, typename W1, bool Scaled, uint NR>
kernel void matvec(device const float* x [[buffer(0)]], device const W1* w [[buffer(1)]],
                   device const float* scale [[buffer(2)]], device const float* bias [[buffer(3)]],
                   device float* y [[buffer(4)]], constant MatmulParams& p [[buffer(5)]],
                   uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint lanes [[threads_per_simdgroup]]) {
  const uint t = p.first_token + tile.y;
  const uint r0 = p.first_row + tile.x * NR;
  device const float* xt = x + ulong(t) * p.cols;
  device const W1* wr[NR];
  float total[NR];
  for (uint r = 0; r < NR; ++r) {
    wr[r] = w + ulong(r0 + r) * p.cols;
    total[r] = 0.0f;
  }
  for (uint block = 0; block < p.cols; block += lanes * kChain) {
    float acc[NR];
    for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;
    uint j = block + lane * kChain;
    const uint end = min(j + kChain, p.cols);
    for (; j + 4 <= end; j += 4) {
      const float4 xv = float4(*(device const packed_float4*)(xt + j));
      for (uint r = 0; r < NR; ++r) {
        const float4 wv = float4(*(device const W4*)(wr[r] + j));
        acc[r] = fma(wv.w, xv.w, fma(wv.z, xv.z, fma(wv.y, xv.y, fma(wv.x, xv.x, acc[r]))));
      }
    }
    for (; j < end; ++j) {
      for (uint r = 0; r < NR; ++r) acc[r] = fma(float(wr[r][j]), xt[j], acc[r]);
    }
    for (uint r = 0; r < NR; ++r) total[r] += ordered_sum(acc[r], lanes);
  }
  if (lane != 0) return;
  for (uint r = 0; r < NR; ++r) {
    float sum = total[r];
    if (Scaled) sum *= scale[r0 + r];
    if (p.has_bias != 0) sum += bias[r0 + r];
    y[ulong(t) * p.rows + r0 + r] = sum;
  }
}

// 8 tokens times 32 rows for one SIMD group of 32 threads. Unless Whole, the tile may
// reach past the last token, row and column, where it computes with zeros. `L` holds
// every weight exactly.
template <typename W4, typename W1, typename L, bool Scaled, bool Whole>
kernel void matmul(device const float* x [[buffer(0)]], device const W1* w [[buffer(1)]],
                   device const float* scale [[buffer(2)]], device const float* bias [[buffer(3)]],
                   device float* y [[buffer(4)]], constant MatmulParams& p [[buffer(5)]],
                   threadgroup float4* local [[threadgroup(0)]],
                   uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kChains = 4;                   // At once, on 64 columns.
  constexpr uint kSpan = kChains * kChain;
  constexpr uint kRounds = 32 / kChains;        // In a block.
  const uint t0 = p.first_token + tile.y * 8;
  const uint r0 = p.first_row + tile.x * 32;
  device const float* xt = x + ulong(t0) * p.cols;
  // First the weights [row][column], then the sums [chain][token][row].
  threadgroup vec<L, 4>* weights = (threadgroup vec<L, 4>*)local;
  threadgroup float* sums = (threadgroup float*)local;
  threadgroup float4* tokens = local + 32 * kSpan / 4;  // [token][column], unless Whole.

  // Each thread owns two times four rows of the result.
  float4 total[2] = {float4(0.0f), float4(0.0f)};
  float4 joined[3][2];  // Of 1, 2 and 4 rounds that wait for their neighbours.
  const uint rounds = (p.cols + kSpan - 1) / kSpan;
  for (uint round = 0; round < rounds; ++round) {
    const uint first = round * kSpan;
    const uint row = r0 + lane;
    for (uint i = 0; i < kSpan / 4; ++i) {
      device const W1* from = w + ulong(row) * p.cols;
      const uint j = first + i * 4;
      weights[lane * kSpan / 4 + i] = vec<L, 4>(Whole          ? float4(*(device const W4*)(from + j))
                                                : row < p.rows ? padded<W4, W1>(from, j, p.cols)
                                                               : float4(0.0f));
    }
    if (!Whole) {
      for (uint at = lane; at < 8 * kSpan / 4; at += 32) {
        const uint t = at / (kSpan / 4);
        const uint j = first + at % (kSpan / 4) * 4;
        tokens[at] = t0 + t < p.tokens
                         ? padded<packed_float4, float>(xt + ulong(t) * p.cols, j, p.cols)
                         : float4(0.0f);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[kChains][4];
    for (uint c = 0; c < kChains; ++c) {
      for (uint b = 0; b < 4; ++b) acc[c][b] = simdgroup_float8x8(0.0f);
      for (uint j = c * kChain; j < (c + 1) * kChain; j += 8) {
        simdgroup_float8x8 xm;
        if (Whole) {
          simdgroup_load(xm, xt + first + j, p.cols);
        } else {
          simdgroup_load(xm, (threadgroup const float*)tokens + j, kSpan);
        }
        for (uint b = 0; b < 4; ++b) {
          simdgroup_matrix<L, 8, 8> wm;
          simdgroup_load(wm, (threadgroup const L*)weights + b * 8 * kSpan + j, kSpan, 0, true);
          simdgroup_multiply_accumulate(acc[c][b], xm, wm, acc[c][b]);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = 0; c < kChains; ++c) {
      for (uint b = 0; b < 4; ++b) simdgroup_store(acc[c][b], sums + c * 256 + b * 8, 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 2; ++i) {
      threadgroup const float4* own = local + lane + i * 32;
      float4 v = (own[0] + own[64]) + (own[128] + own[192]);
      uint level = 0;
      for (uint n = round % kRounds; (n & 1) != 0; n >>= 1) v = joined[level++][i] + v;
      if (level == 3) {
        total[i] += v;
      } else {
        joined[level][i] = v;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (const uint left = rounds % kRounds; left != 0) {
    for (uint i = 0; i < 2; ++i) {
      float4 v = float4(0.0f);
      for (uint level = 0; level < 3; ++level) {
        if ((left >> level & 1) != 0) v = joined[level][i] + v;
      }
      total[i] += v;
    }
  }
  for (uint i = 0; i < 2; ++i) {
    const uint at = lane + i * 32;
    const uint t = t0 + at / 8;
    if (t >= p.tokens) continue;
    for (uint c = 0; c < 4; ++c) {
      const uint r = r0 + at % 8 * 4 + c;
      if (r >= p.rows) break;
      float sum = total[i][c];
      if (Scaled) sum *= scale[r];
      if (p.has_bias != 0) sum += bias[r];
      y[ulong(t) * p.rows + r] = sum;
    }
  }
}

#define UINFER_MATVEC(NAME, W4, W1, SCALED, NR)                                                    \
  template [[host_name("matvec_" NAME "_" #NR)]] kernel void matvec<W4, W1, SCALED, NR>(           \
      device const float*, device const W1*, device const float*, device const float*,             \
      device float*, constant MatmulParams&, uint2, uint, uint);
#define UINFER_MATMUL(NAME, KIND, W4, W1, L, SCALED, WHOLE)                                           \
  template [[host_name("matmul_" NAME "_" KIND)]] kernel void matmul<W4, W1, L, SCALED, WHOLE>(       \
      device const float*, device const W1*, device const float*, device const float*,             \
      device float*, constant MatmulParams&, threadgroup float4*, uint2, uint);
#define UINFER_PRODUCTS(NAME, W4, W1, L, SCALED)                                                      \
  UINFER_MATVEC(NAME, W4, W1, SCALED, 4)                                                           \
  UINFER_MATVEC(NAME, W4, W1, SCALED, 1)                                                           \
  UINFER_MATMUL(NAME, "whole", W4, W1, L, SCALED, true)                                               \
  UINFER_MATMUL(NAME, "padded", W4, W1, L, SCALED, false)

UINFER_PRODUCTS("f32", packed_float4, float, float, false)
UINFER_PRODUCTS("f16", packed_half4, half, half, false)
UINFER_PRODUCTS("q8", packed_char4, char, half, true)
#if __METAL_VERSION__ >= 310
UINFER_PRODUCTS("bf16", packed_bfloat4, bfloat, bfloat, false)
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

  // Four sums side by side, so that an addition need not wait for the last one.
  const uint quads = p.head_dim / 4;
  const auto score_of = [&](uint t) {
    device const float* key = keys + ulong(t) * p.head_dim;
    float4 acc = float4(0.0f);
    for (uint i = 0; i < quads; ++i) {
      acc = fma(float4(((device const packed_float4*)qh)[i]),
                float4(((device const packed_float4*)key)[i]), acc);
    }
    float score = (acc.x + acc.y) + (acc.z + acc.w);
    for (uint i = quads * 4; i < p.head_dim; ++i) score = fma(qh[i], key[i], score);
    return score * to_score;
  };

  float largest = -INFINITY;
  for (uint t = lane; t < positions; t += lanes) largest = max(largest, score_of(t));
  largest = simd_max(largest);

  float total = 0.0f;
  float4 sum[(kMaxHeadDim + 3) / 4];
  const uint parts = (p.head_dim + 3) / 4;
  for (uint i = 0; i < parts; ++i) sum[i] = float4(0.0f);
  for (uint t = lane; t < positions; t += lanes) {
    const float a = precise::exp(score_of(t) - largest);
    total += a;
    device const float* value = values + ulong(t) * p.head_dim;
    for (uint i = 0; i < parts; ++i) {
      sum[i] = fma(a, padded<packed_float4, float>(value, i * 4, p.head_dim), sum[i]);
    }
  }
  total = simd_sum(total);
  device float* to = out + (ulong(token) * p.heads + head) * p.head_dim;
  for (uint i = 0; i < parts; ++i) {
    const float4 joined = simd_sum(sum[i]);
    if (lane != 0) continue;
    for (uint c = 0; c < 4 && i * 4 + c < p.head_dim; ++c) to[i * 4 + c] = joined[c] / total;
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
