#include <algorithm>
#include <cstdint>
#include <memory>

#include <arm_sme.h>

#include <uinfer/kernels.h>

#include "../backends.h"

// Experimental SME backend: an f32 GEMM on the matrix unit. The other entries
// call the NEON kernels, because this backend is about prompt processing only.
//
// Only the functions marked UINFER_STREAMING or UINFER_STREAMING_ZA use SME. The table is handed
// out after a CPU check (see registry.cpp), so they never run without FEAT_SME.
#define UINFER_STREAMING __arm_locally_streaming __attribute__((target("sme")))
#define UINFER_STREAMING_ZA __arm_new("za") UINFER_STREAMING

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;
// Terms and tokens per block, which bound the packed operands: 512 terms of 128
// tokens are 256 KiB. The token count is a multiple of every panel width used.
constexpr int kDepth = 512;
constexpr int kTokenBlock = 128;
// Panels are two vectors wide. Vectors longer than 1024 bits are not used by
// any CPU so far and would need a wider buffer for edge tiles.
constexpr int kMaxPanel = 64;

UINFER_STREAMING int VectorFloats() { return static_cast<int>(svcntw()); }

// Transposes `count` rows (stride `stride`) of `depth` floats into
// out[depth][lanes], one vector of rows at a time through the ZA array. Rows
// that are missing become zeros.
UINFER_STREAMING_ZA void PackPanel(const float* src, int64_t stride, int count, int lanes,
                                   int depth, float* out) {
  const int vl = static_cast<int>(svcntw());
  const svbool_t all = svptrue_b32();
  for (int first = 0; first < lanes; first += vl) {
    const int rows = std::clamp(count - first, 0, vl);
    for (int j = 0; j < depth; j += vl) {
      const int columns = std::min(depth - j, vl);
      const svbool_t some = svwhilelt_b32(0, columns);
      svzero_za();
      for (int r = 0; r < rows; ++r) {
        svld1_hor_za32(0, static_cast<uint32_t>(r), some, src + (first + r) * stride + j);
      }
      for (int c = 0; c < columns; ++c) {
        svst1_ver_za32(0, static_cast<uint32_t>(c), all,
                       out + static_cast<int64_t>(j + c) * lanes + first);
      }
    }
  }
}

// c[2 vl][2 vl] += sum over depth of x * w. The four ZA tiles hold the four
// quarters. FMOPA is a fused multiply-add per element, in increasing depth.
UINFER_STREAMING_ZA void Tile(const float* x, const float* w, int depth, float* c, int64_t stride) {
  const int64_t vl = static_cast<int64_t>(svcntw());
  const svbool_t all = svptrue_b32();
  for (int64_t i = 0; i < vl; ++i) {
    const uint32_t slice = static_cast<uint32_t>(i);
    svld1_hor_za32(0, slice, all, c + i * stride);
    svld1_hor_za32(1, slice, all, c + i * stride + vl);
    svld1_hor_za32(2, slice, all, c + (i + vl) * stride);
    svld1_hor_za32(3, slice, all, c + (i + vl) * stride + vl);
  }
  for (int j = 0; j < depth; ++j) {
    const svfloat32_t x0 = svld1_f32(all, x);
    const svfloat32_t x1 = svld1_f32(all, x + vl);
    const svfloat32_t w0 = svld1_f32(all, w);
    const svfloat32_t w1 = svld1_f32(all, w + vl);
    svmopa_za32_f32_m(0, all, all, x0, w0);
    svmopa_za32_f32_m(1, all, all, x0, w1);
    svmopa_za32_f32_m(2, all, all, x1, w0);
    svmopa_za32_f32_m(3, all, all, x1, w1);
    x += 2 * vl;
    w += 2 * vl;
  }
  for (int64_t i = 0; i < vl; ++i) {
    const uint32_t slice = static_cast<uint32_t>(i);
    svst1_hor_za32(0, slice, all, c + i * stride);
    svst1_hor_za32(1, slice, all, c + i * stride + vl);
    svst1_hor_za32(2, slice, all, c + (i + vl) * stride);
    svst1_hor_za32(3, slice, all, c + (i + vl) * stride + vl);
  }
}

// Y[N,M] = X[N,K] W[M,K]^T + bias[M]. Every output is one chain of fused
// multiply-adds in increasing k with the bias added last, so neither tiles nor
// threads change a result. All cores of a cluster share one matrix unit, so
// more threads mostly help with packing.
void SmeGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m, int k,
                ThreadPool& pool) {
  const int panel = 2 * VectorFloats();
  if (panel > kMaxPanel) {
    neon_kernels().gemm_f32(x, w, bias, y, n, m, k, pool);
    return;
  }
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    const size_t depth_max = static_cast<size_t>(std::min(k, kDepth));
    const std::unique_ptr<float[]> packed(
        new float[depth_max * static_cast<size_t>(kTokenBlock + panel)]);
    float* const packed_w = packed.get();
    float* const packed_x = packed_w + depth_max * static_cast<size_t>(panel);
    for (int i = 0; i < n; ++i) {
      float* out = y + static_cast<int64_t>(i) * m;
      std::fill(out + begin, out + end, 0.0f);
    }
    for (int block = 0; block < n; block += kTokenBlock) {
      const int block_tokens = std::min(n - block, kTokenBlock);
      const float* block_x = x + static_cast<int64_t>(block) * k;
      float* block_y = y + static_cast<int64_t>(block) * m;
      for (int j = 0; j < k; j += kDepth) {
        const int depth = std::min(k - j, kDepth);
        for (int i = 0; i < block_tokens; i += panel) {
          PackPanel(block_x + static_cast<int64_t>(i) * k + j, k, block_tokens - i, panel, depth,
                    packed_x + static_cast<int64_t>(i) * depth);
        }
        for (int64_t r = begin; r < end; r += panel) {
          const int rows = static_cast<int>(std::min<int64_t>(end - r, panel));
          PackPanel(w + r * k + j, k, rows, panel, depth, packed_w);
          for (int i = 0; i < block_tokens; i += panel) {
            const int tokens = std::min(block_tokens - i, panel);
            const float* tile_x = packed_x + static_cast<int64_t>(i) * depth;
            float* tile_y = block_y + static_cast<int64_t>(i) * m + r;
            if (rows == panel && tokens == panel) {
              Tile(tile_x, packed_w, depth, tile_y, m);
              continue;
            }
            float edge[kMaxPanel * kMaxPanel] = {};
            for (int t = 0; t < tokens; ++t) {
              std::copy_n(tile_y + static_cast<int64_t>(t) * m, rows, edge + t * panel);
            }
            Tile(tile_x, packed_w, depth, edge, panel);
            for (int t = 0; t < tokens; ++t) {
              std::copy_n(edge + t * panel, rows, tile_y + static_cast<int64_t>(t) * m);
            }
          }
        }
      }
    }
    if (bias != nullptr) {
      for (int i = 0; i < n; ++i) {
        float* out = y + static_cast<int64_t>(i) * m;
        for (int64_t r = begin; r < end; ++r) {
          out[r] += bias[r];
        }
      }
    }
  });
}

void SmeGemvF32(const float* w, const float* x, const float* bias, float* y, int m, int k,
                ThreadPool& pool) {
  neon_kernels().gemv_f32(w, x, bias, y, m, k, pool);
}
void SmeGemvQ8(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  neon_kernels().gemv_q8(w, x, bias, y, pool);
}
void SmeGemmQ8(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
               ThreadPool& pool) {
  neon_kernels().gemm_q8(x, w, bias, y, n, pool);
}
void SmeRmsNorm(const float* x, const float* w, float* y, int n, float eps) {
  neon_kernels().rmsnorm(x, w, y, n, eps);
}
void SmeRope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin) {
  neon_kernels().rope(v, n_heads, head_dim, pos, cos, sin);
}
void SmeSoftmax(float* x, int n) { neon_kernels().softmax(x, n); }
void SmeSiluMul(const float* gate, const float* up, float* out, int n) {
  neon_kernels().silu_mul(gate, up, out, n);
}
float SmeDot(const float* a, const float* b, int n) { return neon_kernels().dot(a, b, n); }
void SmeAxpy(float a, const float* x, float* y, int n) { neon_kernels().axpy(a, x, y, n); }

}  // namespace

const KernelTable& sme_kernels() {
  static const KernelTable table{
      .name = "sme",
      .gemv_f32 = SmeGemvF32,
      .gemm_f32 = SmeGemmF32,
      .gemv_q8 = SmeGemvQ8,
      .gemm_q8 = SmeGemmQ8,
      .rmsnorm = SmeRmsNorm,
      .rope = SmeRope,
      .softmax = SmeSoftmax,
      .silu_mul = SmeSiluMul,
      .dot = SmeDot,
      .axpy = SmeAxpy,
  };
  return table;
}

}  // namespace uinfer
