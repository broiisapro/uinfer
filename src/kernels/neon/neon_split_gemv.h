#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <arm_neon.h>

#include <uinfer/cpu_info.h>
#include <uinfer/threadpool.h>

#include "neon_kernels.h"

// W * x for integer weights and f32 activations without widening the weights.
// Internal to src/kernels/neon.
//
// x is written as unit * (d0 * 2^24 + d1 * 2^16 + d2 * 2^8 + d3) with int8 digits
// and `unit` a power of two: a 30-bit fixed-point copy of x relative to its
// largest element, where an f32 keeps 24 bits of each element. Each digit then
// takes one SDOT against the raw int8 weights: 4 instructions for 16 weights,
// where widening the weights to f32 takes 14.
//
// The sums of digits are exact in int32, so only the last few f32 operations of
// a row round, always in the same order.
#define UINFER_TARGET_DOTPROD __attribute__((target("dotprod")))

namespace uinfer {

// Up to this many columns the digits fit in 32 KiB on the caller's stack, which
// keeps decoding free of heap allocations. Wider matrices are widened instead.
constexpr int kSplitMaxCols = 8192;
constexpr int kSplitRows = 4;
// The most tokens of the several-row version. Its digits then take 640 KiB for
// 4864 columns; with longer prompts the tiled f32 GEMM is faster.
constexpr int kSplitMaxTokens = 32;

// Writes the digits of x as [n / 16 rounded up][4 digits][16], zero padded.
// Returns false, and leaves the caller to widen, when x is not finite or when one
// element is so much larger than the rest that 30 bits would lose precision in
// them.
inline bool SplitActivations(const float* x, int n, int8_t* digits, float* unit) {
  float32x4_t max_v = vdupq_n_f32(0.0f);
  float64x2_t sum_v = vdupq_n_f64(0.0);
  int j = 0;
  for (; j + 4 <= n; j += 4) {
    const float32x4_t v = vabsq_f32(vld1q_f32(x + j));
    max_v = vmaxq_f32(max_v, v);
    sum_v = vaddq_f64(sum_v, vaddq_f64(vcvt_f64_f32(vget_low_f32(v)), vcvt_high_f64_f32(v)));
  }
  float max_abs = vmaxvq_f32(max_v);
  double sum = vaddvq_f64(sum_v);
  bool finite = std::isfinite(max_abs);
  for (; j < n; ++j) {
    finite = finite && std::isfinite(x[j]);
    max_abs = std::max(max_abs, std::fabs(x[j]));
    sum += std::fabs(x[j]);
  }
  // The rounding error is at most max_abs * 2^-30 per element. It stays below
  // 1e-6 of the average element, even if the largest one meets a zero weight.
  constexpr double kMinMeanOverMax = 1e6 * 0x1p-30;
  if (!finite || (sum - max_abs < kMinMeanOverMax * max_abs * (n - 1))) {
    return false;
  }
  int exponent = 0;
  std::frexp(max_abs, &exponent);  // max_abs < 2^exponent
  exponent = std::max(exponent, -90);
  const float to_fixed = std::ldexp(1.0f, 30 - exponent);
  *unit = std::ldexp(1.0f, exponent - 30);

  for (j = 0; j < n; j += 16) {
    float padded[16] = {};
    const float* src = x + j;
    if (n - j < 16) {
      std::copy_n(src, n - j, padded);
      src = padded;
    }
    int32x4_t rest[4];
    for (int v = 0; v < 4; ++v) {
      rest[v] = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src + v * 4), to_fixed));
    }
    for (int d = 3; d >= 0; --d) {
      int32x4_t digit[4];
      for (int v = 0; v < 4; ++v) {
        // The low 8 bits, sign extended; the first digit takes what is left.
        digit[v] = (d > 0) ? vshrq_n_s32(vshlq_n_s32(rest[v], 24), 24) : rest[v];
        rest[v] = vshrq_n_s32(vsubq_s32(rest[v], digit[v]), 8);
      }
      const int16x8_t low = vcombine_s16(vmovn_s32(digit[0]), vmovn_s32(digit[1]));
      const int16x8_t high = vcombine_s16(vmovn_s32(digit[2]), vmovn_s32(digit[3]));
      vst1q_s8(digits + static_cast<int64_t>(j) * 4 + d * 16,
               vcombine_s8(vmovn_s16(low), vmovn_s16(high)));
    }
  }
  return true;
}

// The sums of `Rows` rows, four digits each, over whole groups of columns.
// `Codes::Load(row, j)` returns the int8 codes of columns j to j + 15 and
// `scale(r, g)` the scale of group g in row r.
template <int Rows, class Codes, class ScaleFn>
UINFER_TARGET_DOTPROD inline void SplitRows(const typename Codes::Type* w, int64_t stride, int cols,
                                            int group, const int8_t* digits, ScaleFn scale,
                                            float32x4_t* total) {
  for (int r = 0; r < Rows; ++r) {
    total[r] = vdupq_n_f32(0.0f);
  }
  const int whole = cols / 16 * 16;
  for (int start = 0; start < cols; start += group) {
    const int stop = std::min(start + group, cols);
    int32x4_t acc[Rows][4];
    for (int r = 0; r < Rows; ++r) {
      for (int d = 0; d < 4; ++d) {
        acc[r][d] = vdupq_n_s32(0);
      }
    }
    for (int j = start; j < stop; j += 16) {
      const int8_t* x = digits + static_cast<int64_t>(j) * 4;
      const int8x16_t x0 = vld1q_s8(x);
      const int8x16_t x1 = vld1q_s8(x + 16);
      const int8x16_t x2 = vld1q_s8(x + 32);
      const int8x16_t x3 = vld1q_s8(x + 48);
      for (int r = 0; r < Rows; ++r) {
        const int8x16_t codes = (j < whole) ? Codes::Load(w + r * stride, j)
                                            : Codes::LoadTail(w + r * stride, j, cols - whole);
        acc[r][0] = vdotq_s32(acc[r][0], codes, x0);
        acc[r][1] = vdotq_s32(acc[r][1], codes, x1);
        acc[r][2] = vdotq_s32(acc[r][2], codes, x2);
        acc[r][3] = vdotq_s32(acc[r][3], codes, x3);
      }
    }
    for (int r = 0; r < Rows; ++r) {
      const int32x4_t sums =
          vpaddq_s32(vpaddq_s32(acc[r][0], acc[r][1]), vpaddq_s32(acc[r][2], acc[r][3]));
      total[r] = vfmaq_n_f32(total[r], vcvtq_f32_s32(sums), scale(r, start / group));
    }
  }
}

// y = W * x + bias. Returns false without writing when it cannot be used: no
// SDOT, too many columns, or x not finite. `scales_per_row` scales follow each
// other per row, and `load_scale` turns one into an f32.
template <class Codes, class Scale, class LoadScaleFn>
bool SplitGemv(const typename Codes::Type* w, int64_t stride, const Scale* scales, int rows,
               int cols, int group, const float* x, const float* bias, float* y,
               LoadScaleFn load_scale, ThreadPool& pool) {
  if (!CpuInfo::get().dotprod || cols > kSplitMaxCols) {
    return false;
  }
  alignas(64) int8_t digits[kSplitMaxCols * 4];
  float unit = 0.0f;
  if (!SplitActivations(x, cols, digits, &unit)) {
    return false;
  }
  const int64_t scales_per_row = (group == cols) ? 1 : cols / group;
  const float place[4] = {unit * 0x1p24f, unit * 0x1p16f, unit * 0x1p8f, unit};
  pool.parallel_for(0, rows, NeonGemvRowGrain(cols), [&](int64_t begin, int64_t end) {
    const float32x4_t place_v = vld1q_f32(place);
    const auto run = [&]<int Rows>(int64_t r) {
      float32x4_t total[Rows];
      SplitRows<Rows, Codes>(
          w + r * stride, stride, cols, group, digits,
          [&](int row, int g) { return load_scale(scales[(r + row) * scales_per_row + g]); },
          total);
      for (int i = 0; i < Rows; ++i) {
        const float sum = vaddvq_f32(vmulq_f32(total[i], place_v));
        y[r + i] = (bias != nullptr) ? sum + bias[r + i] : sum;
      }
    };
    int64_t r = begin;
    for (; r + kSplitRows <= end; r += kSplitRows) {
      run.template operator()<kSplitRows>(r);
    }
    for (; r < end; ++r) {
      run.template operator()<1>(r);
    }
  });
  return true;
}

// Codes stored as int8.
struct Int8Codes {
  using Type = int8_t;
  static int8x16_t Load(const int8_t* row, int j) { return vld1q_s8(row + j); }
  static int8x16_t LoadTail(const int8_t* row, int j, int count) {
    int8_t padded[16] = {};
    std::memcpy(padded, row + j, static_cast<size_t>(count));
    return vld1q_s8(padded);
  }
};

}  // namespace uinfer
