#include "neon_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include <arm_neon.h>

#include <uinfer/cpu_info.h>
#include <uinfer/error.h>

// int8 x int8 products summed in int32. The integer part is exact whatever the
// order, so every instruction set and thread count gives the same bits.
//
// The baseline build targets Armv8.0, so functions that need SDOT or SMMLA name
// the extension themselves and are only called after a CPU check.
#define UINFER_TARGET_DOTPROD __attribute__((target("dotprod")))
#define UINFER_TARGET_I8MM __attribute__((target("dotprod,i8mm")))

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

// GEMM tile: 8 tokens x 8 weight rows, 16 int32x4 accumulators.
constexpr int kTileTokens = 8;
constexpr int kTileRows = 8;
// Terms per block, a multiple of 8: both packed panels take 16 KiB of L1.
constexpr int kDepth = 2048;
constexpr int kTokenBlock = 128;
// Below this many tokens, packing costs more than the tiles save.
constexpr int kTiledMinTokens = 8;

void CheckRowScales(const QMatrix8& w, const char* kernel) {
  if (w.group != 0) {
    throw Error(std::string(kernel) + ": needs one scale per row (group 0), got group " +
                std::to_string(w.group));
  }
}

inline float Finish(int32_t sum, float w_scale, float x_scale, const float* bias, int64_t r) {
  const float value = w_scale * x_scale * static_cast<float>(sum);
  return (bias != nullptr) ? value + bias[r] : value;
}

// ---- one row times one vector ----

// A product is at most 128 * 128 = 16384, so it fits int16, and each pair is
// widened to int32 before it is added. Nothing can overflow on the way.
int32_t DotBase(const int8_t* a, const int8_t* b, int n) {
  int32x4_t acc[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
  int j = 0;
  for (; j + 32 <= n; j += 32) {
    const int8x16_t a0 = vld1q_s8(a + j);
    const int8x16_t b0 = vld1q_s8(b + j);
    const int8x16_t a1 = vld1q_s8(a + j + 16);
    const int8x16_t b1 = vld1q_s8(b + j + 16);
    acc[0] = vpadalq_s16(acc[0], vmull_s8(vget_low_s8(a0), vget_low_s8(b0)));
    acc[1] = vpadalq_s16(acc[1], vmull_high_s8(a0, b0));
    acc[2] = vpadalq_s16(acc[2], vmull_s8(vget_low_s8(a1), vget_low_s8(b1)));
    acc[3] = vpadalq_s16(acc[3], vmull_high_s8(a1, b1));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3])));
  for (; j < n; ++j) {
    sum += static_cast<int32_t>(a[j]) * b[j];
  }
  return sum;
}

UINFER_TARGET_DOTPROD int32_t DotSdot(const int8_t* a, const int8_t* b, int n) {
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  int32x4_t acc2 = vdupq_n_s32(0);
  int32x4_t acc3 = vdupq_n_s32(0);
  int j = 0;
  for (; j + 64 <= n; j += 64) {
    acc0 = vdotq_s32(acc0, vld1q_s8(a + j), vld1q_s8(b + j));
    acc1 = vdotq_s32(acc1, vld1q_s8(a + j + 16), vld1q_s8(b + j + 16));
    acc2 = vdotq_s32(acc2, vld1q_s8(a + j + 32), vld1q_s8(b + j + 32));
    acc3 = vdotq_s32(acc3, vld1q_s8(a + j + 48), vld1q_s8(b + j + 48));
  }
  for (; j + 16 <= n; j += 16) {
    acc0 = vdotq_s32(acc0, vld1q_s8(a + j), vld1q_s8(b + j));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
  for (; j < n; ++j) {
    sum += static_cast<int32_t>(a[j]) * b[j];
  }
  return sum;
}

// ---- tiles ----

// Interleaves `count` byte rows (stride `stride`) in units of `Unit` bytes:
// out[depth / Unit][lanes][Unit]. Missing rows and the last partial unit are
// zero, which adds nothing to a sum.
template <int Unit>
void PackBytes(const int8_t* src, int64_t stride, int count, int lanes, int depth, int8_t* out) {
  const int whole = depth / Unit * Unit;
  if (count < lanes || whole < depth) {
    std::memset(out, 0,
                static_cast<size_t>((depth + Unit - 1) / Unit) * static_cast<size_t>(lanes) * Unit);
  }
  for (int i = 0; i < count; ++i) {
    const int8_t* row = src + i * stride;
    int8_t* dst = out + static_cast<int64_t>(i) * Unit;
    for (int j = 0; j < whole; j += Unit) {
      std::memcpy(dst, row + j, Unit);
      dst += static_cast<int64_t>(lanes) * Unit;
    }
    if (whole < depth) {
      std::memcpy(dst, row + whole, static_cast<size_t>(depth - whole));
    }
  }
}

// sums[Tokens][8] += packed tokens x packed rows.
using TileFn = void (*)(const int8_t* x, const int8_t* w, int units, int32_t* sums);

template <int Tokens>
UINFER_TARGET_DOTPROD void TileSdot(const int8_t* x, const int8_t* w, int units, int32_t* sums) {
  int32x4_t acc[Tokens][2];
  for (int i = 0; i < Tokens; ++i) {
    acc[i][0] = vld1q_s32(sums + i * kTileRows);
    acc[i][1] = vld1q_s32(sums + i * kTileRows + 4);
  }
  for (int u = 0; u < units; ++u) {
    const int8x16_t w0 = vld1q_s8(w);
    const int8x16_t w1 = vld1q_s8(w + 16);
    for (int i = 0; i < Tokens; ++i) {
      int32_t four;
      std::memcpy(&four, x + i * 4, sizeof(four));
      const int8x16_t xv = vreinterpretq_s8_s32(vdupq_n_s32(four));
      acc[i][0] = vdotq_s32(acc[i][0], w0, xv);
      acc[i][1] = vdotq_s32(acc[i][1], w1, xv);
    }
    x += Tokens * 4;
    w += kTileRows * 4;
  }
  for (int i = 0; i < Tokens; ++i) {
    vst1q_s32(sums + i * kTileRows, acc[i][0]);
    vst1q_s32(sums + i * kTileRows + 4, acc[i][1]);
  }
}

// SMMLA multiplies a 2x8 by an 8x2 block: each accumulator holds two tokens by
// two rows.
template <int Pairs>
UINFER_TARGET_I8MM void TileSmmla(const int8_t* x, const int8_t* w, int units, int32_t* sums) {
  int32x4_t acc[Pairs][4];
  for (int i = 0; i < Pairs; ++i) {
    for (int v = 0; v < 4; ++v) {
      acc[i][v] = vdupq_n_s32(0);
    }
  }
  for (int u = 0; u < units; ++u) {
    const int8x16_t wv[4] = {vld1q_s8(w), vld1q_s8(w + 16), vld1q_s8(w + 32), vld1q_s8(w + 48)};
    for (int i = 0; i < Pairs; ++i) {
      const int8x16_t xv = vld1q_s8(x + i * 16);
      acc[i][0] = vmmlaq_s32(acc[i][0], xv, wv[0]);
      acc[i][1] = vmmlaq_s32(acc[i][1], xv, wv[1]);
      acc[i][2] = vmmlaq_s32(acc[i][2], xv, wv[2]);
      acc[i][3] = vmmlaq_s32(acc[i][3], xv, wv[3]);
    }
    x += Pairs * 16;
    w += kTileRows * 8;
  }
  for (int i = 0; i < Pairs; ++i) {
    int32_t* first = sums + i * 2 * kTileRows;
    int32_t* second = first + kTileRows;
    for (int v = 0; v < 4; ++v) {
      vst1_s32(first + v * 2, vadd_s32(vld1_s32(first + v * 2), vget_low_s32(acc[i][v])));
      vst1_s32(second + v * 2, vadd_s32(vld1_s32(second + v * 2), vget_high_s32(acc[i][v])));
    }
  }
}

struct TileSet {
  int unit;        // bytes of one row that stay together
  int token_step;  // tokens are padded to a multiple of this
  void (*pack)(const int8_t* src, int64_t stride, int count, int lanes, int depth, int8_t* out);
  TileFn tiles[kTileTokens + 1];  // indexed by padded token count
};

constexpr TileSet kSdotTiles = {4,
                                1,
                                &PackBytes<4>,
                                {nullptr, TileSdot<1>, TileSdot<2>, TileSdot<3>, TileSdot<4>,
                                 TileSdot<5>, TileSdot<6>, TileSdot<7>, TileSdot<8>}};

constexpr TileSet kSmmlaTiles = {8,
                                 2,
                                 &PackBytes<8>,
                                 {nullptr, nullptr, TileSmmla<1>, nullptr, TileSmmla<2>, nullptr,
                                  TileSmmla<3>, nullptr, TileSmmla<4>}};

void GemmTiled(const TileSet& set, const int8_t* xq, const float* x_scales, const QMatrix8& w,
               const float* bias, float* y, int n, ThreadPool& pool) {
  const int k = w.cols;
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    const size_t depth_max = (static_cast<size_t>(std::min(k, kDepth)) + 7) / 8 * 8;
    const size_t tokens_max = static_cast<size_t>(std::min(n, kTokenBlock)) + 1;
    const std::unique_ptr<int8_t[]> packed_x(new int8_t[depth_max * tokens_max]);
    const int64_t row_count = (end - begin + kTileRows - 1) / kTileRows * kTileRows;
    const std::unique_ptr<int32_t[]> sums(new int32_t[static_cast<size_t>(row_count) * tokens_max]);
    alignas(64) int8_t packed_w[kTileRows * kDepth];

    for (int block = 0; block < n; block += kTokenBlock) {
      const int block_tokens = std::min(n - block, kTokenBlock);
      const int8_t* block_x = xq + static_cast<int64_t>(block) * k;
      std::memset(sums.get(), 0, static_cast<size_t>(row_count) * tokens_max * sizeof(int32_t));
      const auto padded = [&](int i) {
        const int tokens = std::min(block_tokens - i, kTileTokens);
        return (tokens + set.token_step - 1) / set.token_step * set.token_step;
      };
      for (int j = 0; j < k; j += kDepth) {
        const int depth = std::min(k - j, kDepth);
        const int units = (depth + set.unit - 1) / set.unit;
        const int64_t token_bytes = static_cast<int64_t>(units) * set.unit;
        for (int i = 0; i < block_tokens; i += kTileTokens) {
          set.pack(block_x + static_cast<int64_t>(i) * k + j, k,
                   std::min(block_tokens - i, kTileTokens), padded(i), depth,
                   packed_x.get() + i * token_bytes);
        }
        for (int64_t r = begin; r < end; r += kTileRows) {
          set.pack(w.q + r * k + j, k, static_cast<int>(std::min<int64_t>(end - r, kTileRows)),
                   kTileRows, depth, packed_w);
          int32_t* panel = sums.get() + (r - begin) * static_cast<int64_t>(tokens_max);
          for (int i = 0; i < block_tokens; i += kTileTokens) {
            set.tiles[padded(i)](packed_x.get() + i * token_bytes, packed_w, units,
                                 panel + static_cast<int64_t>(i) * kTileRows);
          }
        }
      }
      for (int64_t r = begin; r < end; ++r) {
        const int64_t tile = (r - begin) / kTileRows * kTileRows;
        const int32_t* column =
            sums.get() + tile * static_cast<int64_t>(tokens_max) + (r - begin - tile);
        for (int i = 0; i < block_tokens; ++i) {
          y[static_cast<int64_t>(block + i) * w.rows + r] =
              Finish(column[static_cast<int64_t>(i) * kTileRows], w.scale[r], x_scales[block + i],
                     bias, r);
        }
      }
    }
  });
}

NeonInt8Isa BestIsa() {
  static const NeonInt8Isa best = [] {
    const CpuInfo& cpu = CpuInfo::get();
    if (cpu.dotprod && cpu.i8mm) {
      return NeonInt8Isa::I8mm;
    }
    return cpu.dotprod ? NeonInt8Isa::DotProd : NeonInt8Isa::Base;
  }();
  return best;
}

}  // namespace

void NeonGemvQ8DotIsa(NeonInt8Isa isa, const QMatrix8& w, const int8_t* xq, float x_scale,
                      const float* bias, float* y, ThreadPool& pool) {
  CheckRowScales(w, "gemv_q8_dot");
  const auto dot = (isa == NeonInt8Isa::Base) ? &DotBase : &DotSdot;
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      y[r] = Finish(dot(w.q + r * w.cols, xq, w.cols), w.scale[r], x_scale, bias, r);
    }
  });
}

void NeonGemmQ8DotIsa(NeonInt8Isa isa, const int8_t* xq, const float* x_scales, const QMatrix8& w,
                      const float* bias, float* y, int n, ThreadPool& pool) {
  CheckRowScales(w, "gemm_q8_dot");
  if (isa != NeonInt8Isa::Base && n >= kTiledMinTokens) {
    GemmTiled(isa == NeonInt8Isa::I8mm ? kSmmlaTiles : kSdotTiles, xq, x_scales, w, bias, y, n,
              pool);
    return;
  }
  const auto dot = (isa == NeonInt8Isa::Base) ? &DotBase : &DotSdot;
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      for (int i = 0; i < n; ++i) {
        const int32_t sum = dot(w.q + r * w.cols, xq + static_cast<int64_t>(i) * w.cols, w.cols);
        y[static_cast<int64_t>(i) * w.rows + r] = Finish(sum, w.scale[r], x_scales[i], bias, r);
      }
    }
  });
}

void NeonGemvQ8Dot(const QMatrix8& w, const int8_t* xq, float x_scale, const float* bias, float* y,
                   ThreadPool& pool) {
  NeonGemvQ8DotIsa(BestIsa(), w, xq, x_scale, bias, y, pool);
}

void NeonGemmQ8Dot(const int8_t* xq, const float* x_scales, const QMatrix8& w, const float* bias,
                   float* y, int n, ThreadPool& pool) {
  NeonGemmQ8DotIsa(BestIsa(), xq, x_scales, w, bias, y, n, pool);
}

// scale = max|x| / 127, q = x / scale rounded half away from zero. The division
// (not a multiplication by 1 / scale) keeps the codes equal to the reference.
void NeonQuantizeActQ8(const float* x, int n, int8_t* q, float* scale) {
  float32x4_t max_v = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const float32x4x4_t v = vld1q_f32_x4(x + i);
    max_v = vmaxq_f32(max_v, vmaxq_f32(vmaxq_f32(vabsq_f32(v.val[0]), vabsq_f32(v.val[1])),
                                       vmaxq_f32(vabsq_f32(v.val[2]), vabsq_f32(v.val[3]))));
  }
  float max_abs = vmaxvq_f32(max_v);
  for (; i < n; ++i) {
    max_abs = std::max(max_abs, std::fabs(x[i]));
  }
  const float step = max_abs / 127.0f;
  *scale = step;
  if (step == 0.0f) {
    std::memset(q, 0, static_cast<size_t>(n));
    return;
  }
  const float32x4_t step_v = vdupq_n_f32(step);
  const int8x16_t lowest = vdupq_n_s8(-127);
  const auto four = [&](const float* p) { return vcvtaq_s32_f32(vdivq_f32(vld1q_f32(p), step_v)); };
  i = 0;
  for (; i + 16 <= n; i += 16) {
    const int16x8_t low = vcombine_s16(vqmovn_s32(four(x + i)), vqmovn_s32(four(x + i + 4)));
    const int16x8_t high = vcombine_s16(vqmovn_s32(four(x + i + 8)), vqmovn_s32(four(x + i + 12)));
    vst1q_s8(q + i, vmaxq_s8(vcombine_s8(vqmovn_s16(low), vqmovn_s16(high)), lowest));
  }
  for (; i < n; ++i) {
    q[i] = static_cast<int8_t>(std::clamp(std::round(x[i] / step), -127.0f, 127.0f));
  }
}

// RMSNorm and quantization in two passes over x instead of four. The first pass
// finds the sum of squares and max|x * w|, the second writes the codes. The norm
// scales every element alike, so the largest output is max|x * w| times the norm.
void NeonRmsNormQuantQ8(const float* x, const float* w, float eps, int n, int8_t* q, float* scale) {
  if (n < 1) {
    throw Error("rmsnorm_quant_q8: n must be >= 1, got " + std::to_string(n));
  }
  float64x2_t squares[4] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
  float32x4_t max_v = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int half = 0; half < 2; ++half) {
      const float32x4_t v = vld1q_f32(x + i + half * 4);
      const float64x2_t low = vcvt_f64_f32(vget_low_f32(v));
      const float64x2_t high = vcvt_high_f64_f32(v);
      squares[half * 2] = vfmaq_f64(squares[half * 2], low, low);
      squares[half * 2 + 1] = vfmaq_f64(squares[half * 2 + 1], high, high);
      max_v = vmaxq_f32(max_v, vabsq_f32(vmulq_f32(v, vld1q_f32(w + i + half * 4))));
    }
  }
  double sum_squares =
      vaddvq_f64(vaddq_f64(vaddq_f64(squares[0], squares[1]), vaddq_f64(squares[2], squares[3])));
  float max_abs = vmaxvq_f32(max_v);
  for (; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    max_abs = std::max(max_abs, std::fabs(x[i] * w[i]));
  }
  const float norm =
      static_cast<float>(1.0 / std::sqrt(sum_squares / static_cast<double>(n) + eps));
  const float step = max_abs * norm / 127.0f;
  *scale = step;
  if (step == 0.0f) {
    std::memset(q, 0, static_cast<size_t>(n));
    return;
  }
  const float32x4_t step_v = vdupq_n_f32(step);
  const int8x16_t lowest = vdupq_n_s8(-127);
  const auto four = [&](int at) {
    const float32x4_t y = vmulq_f32(vmulq_n_f32(vld1q_f32(x + at), norm), vld1q_f32(w + at));
    return vcvtaq_s32_f32(vdivq_f32(y, step_v));
  };
  i = 0;
  for (; i + 16 <= n; i += 16) {
    const int16x8_t low = vcombine_s16(vqmovn_s32(four(i)), vqmovn_s32(four(i + 4)));
    const int16x8_t high = vcombine_s16(vqmovn_s32(four(i + 8)), vqmovn_s32(four(i + 12)));
    vst1q_s8(q + i, vmaxq_s8(vcombine_s8(vqmovn_s16(low), vqmovn_s16(high)), lowest));
  }
  for (; i < n; ++i) {
    q[i] = static_cast<int8_t>(std::clamp(std::round(x[i] * norm * w[i] / step), -127.0f, 127.0f));
  }
}

}  // namespace uinfer
