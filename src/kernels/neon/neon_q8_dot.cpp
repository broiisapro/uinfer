#include "neon_block_gemm.h"
#include "neon_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

// Below this many tokens, packing costs more than the tiles save. Measured on an
// M5; the results are the same either way.
constexpr int kSmmlaMinTokens = 6;
constexpr int kSdotMinTokens = 12;

// The most products of 127 * 127 that always fit in an int32 sum.
constexpr int kMaxExactCols = 133144;

void CheckMatrix(const QMatrix8& w, const char* kernel) {
  if (w.group != 0) {
    throw Error(std::string(kernel) + ": needs one scale per row (group 0), got group " +
                std::to_string(w.group));
  }
  if (w.cols > kMaxExactCols) {
    throw Error(std::string(kernel) + ": cols must be <= " + std::to_string(kMaxExactCols) +
                " for an exact int32 sum, got " + std::to_string(w.cols));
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

// sums[Tokens][8] += packed tokens x packed rows, see neon_block_gemm.h.

template <int Tokens>
UINFER_TARGET_DOTPROD void TileSdot(const int8_t* x, const int8_t* w, int units, int32_t* sums) {
  int32x4_t acc[Tokens][2];
  for (int i = 0; i < Tokens; ++i) {
    acc[i][0] = vld1q_s32(sums + i * kBlockRows);
    acc[i][1] = vld1q_s32(sums + i * kBlockRows + 4);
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
    w += kBlockRows * 4;
  }
  for (int i = 0; i < Tokens; ++i) {
    vst1q_s32(sums + i * kBlockRows, acc[i][0]);
    vst1q_s32(sums + i * kBlockRows + 4, acc[i][1]);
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
    w += kBlockRows * 8;
  }
  for (int i = 0; i < Pairs; ++i) {
    int32_t* first = sums + i * 2 * kBlockRows;
    int32_t* second = first + kBlockRows;
    for (int v = 0; v < 4; ++v) {
      vst1_s32(first + v * 2, vadd_s32(vld1_s32(first + v * 2), vget_low_s32(acc[i][v])));
      vst1_s32(second + v * 2, vadd_s32(vld1_s32(second + v * 2), vget_high_s32(acc[i][v])));
    }
  }
}

using Int8Gemm = BlockGemm<int8_t, int8_t, int8_t, int32_t>;

constexpr Int8Gemm kSdotGemm = {4,
                                1,
                                &PackUnits<4, int8_t>,
                                &PackUnits<4, int8_t>,
                                {nullptr, TileSdot<1>, TileSdot<2>, TileSdot<3>, TileSdot<4>,
                                 TileSdot<5>, TileSdot<6>, TileSdot<7>, TileSdot<8>}};

constexpr Int8Gemm kSmmlaGemm = {8,
                                 2,
                                 &PackUnits<8, int8_t>,
                                 &PackUnits<8, int8_t>,
                                 {nullptr, nullptr, TileSmmla<1>, nullptr, TileSmmla<2>, nullptr,
                                  TileSmmla<3>, nullptr, TileSmmla<4>}};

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
  CheckMatrix(w, "gemv_q8_dot");
  const auto dot = (isa == NeonInt8Isa::Base) ? &DotBase : &DotSdot;
  pool.parallel_for(0, w.rows, NeonGemvRowGrain(w.cols), [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      y[r] = Finish(dot(w.q + r * w.cols, xq, w.cols), w.scale[r], x_scale, bias, r);
    }
  });
}

void NeonGemmQ8DotIsa(NeonInt8Isa isa, const int8_t* xq, const float* x_scales, const QMatrix8& w,
                      const float* bias, float* y, int n, ThreadPool& pool) {
  CheckMatrix(w, "gemm_q8_dot");
  const int tiled_from = (isa == NeonInt8Isa::I8mm) ? kSmmlaMinTokens : kSdotMinTokens;
  if (isa != NeonInt8Isa::Base && n >= tiled_from) {
    RunBlockGemm(
        isa == NeonInt8Isa::I8mm ? kSmmlaGemm : kSdotGemm, xq, w.q, w.rows, w.cols, n, y,
        [&](int32_t sum, int64_t i, int64_t r) {
          return Finish(sum, w.scale[r], x_scales[i], bias, r);
        },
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
  if (n < 0) {
    throw Error("quantize_act_q8: n must be >= 0, got " + std::to_string(n));
  }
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

// RMSNorm and quantization without storing the values in between. The second pass
// takes the largest normalized value and not max|x * w|, which could overflow or
// vanish although the normalized values do not.
void NeonRmsNormQuantQ8(const float* x, const float* w, float eps, int n, int8_t* q, float* scale) {
  if (n < 1) {
    throw Error("rmsnorm_quant_q8: n must be >= 1, got " + std::to_string(n));
  }
  float64x2_t squares[4] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    for (int half = 0; half < 2; ++half) {
      const float32x4_t v = vld1q_f32(x + i + half * 4);
      const float64x2_t low = vcvt_f64_f32(vget_low_f32(v));
      const float64x2_t high = vcvt_high_f64_f32(v);
      squares[half * 2] = vfmaq_f64(squares[half * 2], low, low);
      squares[half * 2 + 1] = vfmaq_f64(squares[half * 2 + 1], high, high);
    }
  }
  double sum_squares =
      vaddvq_f64(vaddq_f64(vaddq_f64(squares[0], squares[1]), vaddq_f64(squares[2], squares[3])));
  for (; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  if (sum_squares == 0.0) {
    // With eps 0 the norm would be infinite, and 0 times infinity is NaN.
    *scale = 0.0f;
    std::memset(q, 0, static_cast<size_t>(n));
    return;
  }
  const float norm =
      static_cast<float>(1.0 / std::sqrt(sum_squares / static_cast<double>(n) + eps));
  const auto normalized = [&](int at) {
    return vmulq_f32(vmulq_n_f32(vld1q_f32(x + at), norm), vld1q_f32(w + at));
  };
  float32x4_t max_v = vdupq_n_f32(0.0f);
  for (i = 0; i + 8 <= n; i += 8) {
    max_v = vmaxq_f32(max_v, vmaxq_f32(vabsq_f32(normalized(i)), vabsq_f32(normalized(i + 4))));
  }
  float max_abs = vmaxvq_f32(max_v);
  for (; i < n; ++i) {
    max_abs = std::max(max_abs, std::fabs(x[i] * norm * w[i]));
  }
  const float step = max_abs / 127.0f;
  *scale = step;
  if (step == 0.0f) {
    std::memset(q, 0, static_cast<size_t>(n));
    return;
  }
  const float32x4_t step_v = vdupq_n_f32(step);
  const int8x16_t lowest = vdupq_n_s8(-127);
  const auto four = [&](int at) { return vcvtaq_s32_f32(vdivq_f32(normalized(at), step_v)); };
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
