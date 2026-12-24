#include "neon_kernels.h"
#include "neon_split_gemv.h"
#include "neon_widen.h"

#include <cstdint>
#include <memory>
#include <string>

#include <arm_neon.h>

#include <uinfer/cpu_info.h>
#include <uinfer/error.h>
#include <uinfer/tensor.h>
#include <uinfer/threadpool.h>

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

void CheckGroups(const QMatrix4& w, const char* kernel) {
  if ((w.group != 32 && w.group != 64 && w.group != 128) || w.cols % w.group != 0) {
    throw Error(std::string(kernel) + ": group must be 32, 64 or 128 and divide cols, got group " +
                std::to_string(w.group) + " and cols " + std::to_string(w.cols));
  }
}

// The 32 codes (-8 to 7) of 16 bytes, in column order: the low half of a byte
// is the even column.
inline int8x16x2_t UnpackCodes(const uint8_t* q) {
  const uint8x16_t bytes = vld1q_u8(q);
  const int8x16_t eight = vdupq_n_s8(8);
  const int8x16_t even = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, vdupq_n_u8(15))), eight);
  const int8x16_t odd = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), eight);
  return {{vzip1q_s8(even, odd), vzip2q_s8(even, odd)}};
}

constexpr int kMaxGroups = kSplitMaxCols / 32;
// The most tokens for which the digit sums are used instead of the f32 tiles.
constexpr int kSplitTokensQ4 = 16;

// Prepares the digits of neon_split_gemv.h for packed codes. A byte holds an even
// and an odd column, so each digit becomes [16 even][16 odd] per 32 columns, and
// the halves of 16 bytes can be used as they are. Also returns 8 times the sum
// of each digit over each group: the stored halves are 8 too large.
UINFER_TARGET_DOTPROD void PrepareDigits(int8_t* digits, int cols, int group, int32x4_t* eights) {
  const int8x16_t ones = vdupq_n_s8(1);
  for (int start = 0; start < cols; start += group) {
    int32x4_t sums[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0)};
    for (int j = start; j < start + group; j += 32) {
      int8_t* at = digits + static_cast<int64_t>(j) * 4;
      const int8x16x4_t first = vld1q_s8_x4(at);
      const int8x16x4_t second = vld1q_s8_x4(at + 64);
      for (int d = 0; d < 4; ++d) {
        sums[d] = vdotq_s32(vdotq_s32(sums[d], first.val[d], ones), second.val[d], ones);
        vst1q_s8(at + d * 32, vuzp1q_s8(first.val[d], second.val[d]));
        vst1q_s8(at + d * 32 + 16, vuzp2q_s8(first.val[d], second.val[d]));
      }
    }
    eights[start / group] =
        vshlq_n_s32(vpaddq_s32(vpaddq_s32(sums[0], sums[1]), vpaddq_s32(sums[2], sums[3])), 3);
  }
}

// The scaled digit sums of `Rows` rows that start at row r.
template <int Rows>
UINFER_TARGET_DOTPROD void DigitSums(const QMatrix4& w, int64_t r, const int8_t* digits,
                                     const int32x4_t* eights, float32x4_t* total) {
  const int64_t stride = w.cols / 2;
  const int groups = w.cols / w.group;
  const uint8_t* q = w.q + r * stride;
  const uint16_t* scales = w.scale_f16 + r * groups;
  const uint8x16_t low_half = vdupq_n_u8(15);
  for (int i = 0; i < Rows; ++i) {
    total[i] = vdupq_n_f32(0.0f);
  }
  for (int g = 0; g < groups; ++g) {
    int32x4_t acc[Rows][4];
    for (int i = 0; i < Rows; ++i) {
      for (int d = 0; d < 4; ++d) {
        acc[i][d] = vdupq_n_s32(0);
      }
    }
    for (int j = 0; j < w.group; j += 32) {
      const int8x16x4_t high_digits = vld1q_s8_x4(digits);
      const int8x16x4_t low_digits = vld1q_s8_x4(digits + 64);
      for (int i = 0; i < Rows; ++i) {
        const uint8x16_t bytes = vld1q_u8(q + i * stride);
        const int8x16_t even = vreinterpretq_s8_u8(vandq_u8(bytes, low_half));
        const int8x16_t odd = vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4));
        acc[i][0] =
            vdotq_s32(vdotq_s32(acc[i][0], even, high_digits.val[0]), odd, high_digits.val[1]);
        acc[i][1] =
            vdotq_s32(vdotq_s32(acc[i][1], even, high_digits.val[2]), odd, high_digits.val[3]);
        acc[i][2] =
            vdotq_s32(vdotq_s32(acc[i][2], even, low_digits.val[0]), odd, low_digits.val[1]);
        acc[i][3] =
            vdotq_s32(vdotq_s32(acc[i][3], even, low_digits.val[2]), odd, low_digits.val[3]);
      }
      digits += 128;
      q += 16;
    }
    for (int i = 0; i < Rows; ++i) {
      const int32x4_t sums =
          vpaddq_s32(vpaddq_s32(acc[i][0], acc[i][1]), vpaddq_s32(acc[i][2], acc[i][3]));
      total[i] = vfmaq_n_f32(total[i], vcvtq_f32_s32(vsubq_s32(sums, eights[g])),
                             f16_to_f32(scales[static_cast<int64_t>(i) * groups + g]));
    }
  }
}

// Y = X * W^T + bias for n tokens with the digit sums of neon_split_gemv.h. Returns
// false without writing when they cannot be used. Four rows of weights stay in L1
// while every token uses them, and a token gets the same bits in any batch.
bool SplitGemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
                 ThreadPool& pool) {
  if (!CpuInfo::get().dotprod || w.cols > kSplitMaxCols || n > kSplitMaxTokens) {
    return false;
  }
  // One token needs no heap memory.
  alignas(64) int8_t one_digits[kSplitMaxCols * 4];
  int32x4_t one_eights[kMaxGroups];
  int8_t* digits = one_digits;
  int32x4_t* eights = one_eights;
  std::unique_ptr<int8_t[]> more_digits;
  std::unique_ptr<int32x4_t[]> more_eights;
  const int groups = w.cols / w.group;
  const int64_t digit_stride = static_cast<int64_t>(w.cols) * 4;
  if (n > 1) {
    more_digits.reset(new int8_t[static_cast<size_t>(digit_stride * n)]);
    more_eights.reset(new int32x4_t[static_cast<size_t>(groups) * static_cast<size_t>(n)]);
    digits = more_digits.get();
    eights = more_eights.get();
  }
  float units[kSplitMaxTokens];
  bool fits[kSplitMaxTokens];
  for (int t = 0; t < n; ++t) {
    int8_t* own = digits + t * digit_stride;
    fits[t] = SplitActivations(x + static_cast<int64_t>(t) * w.cols, w.cols, own, &units[t]);
    if (fits[t]) {
      PrepareDigits(own, w.cols, w.group, eights + static_cast<int64_t>(t) * groups);
    }
  }
  if (n == 1 && !fits[0]) {
    return false;
  }
  const int64_t grain = NeonGemvRowGrain(static_cast<int64_t>(w.cols) * n);
  pool.parallel_for(0, w.rows, grain, [&](int64_t begin, int64_t end) {
    const auto run = [&]<int Rows>(int64_t r) {
      for (int t = 0; t < n; ++t) {
        if (!fits[t]) {
          continue;
        }
        float32x4_t total[Rows];
        DigitSums<Rows>(w, r, digits + t * digit_stride, eights + static_cast<int64_t>(t) * groups,
                        total);
        const float place[4] = {units[t] * 0x1p24f, units[t] * 0x1p16f, units[t] * 0x1p8f,
                                units[t]};
        const float32x4_t place_v = vld1q_f32(place);
        float* out = y + static_cast<int64_t>(t) * w.rows + r;
        for (int i = 0; i < Rows; ++i) {
          const float sum = vaddvq_f32(vmulq_f32(total[i], place_v));
          out[i] = (bias != nullptr) ? sum + bias[r + i] : sum;
        }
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
  // NeonGemvQ4 widens the tokens that the digits cannot hold.
  for (int t = 0; t < n; ++t) {
    if (!fits[t]) {
      NeonGemvQ4(w, x + static_cast<int64_t>(t) * w.cols, bias,
                 y + static_cast<int64_t>(t) * w.rows, pool);
    }
  }
  return true;
}

}  // namespace

// y[r] = sum_j code[r,j] * scale[r, j / group] * x[j] + bias[r]. CPUs
// with SDOT use the digit sums of neon_split_gemv.h. Otherwise x stays f32, so
// nothing is lost beyond f32 rounding: eight accumulators sum one group, and
// the group's scale is applied when they join the row's totals. The order is
// fixed; rows are partitioned with grain 16.
void NeonGemvQ4(const QMatrix4& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  CheckGroups(w, "gemv_q4");
  if (SplitGemmQ4(x, w, bias, y, 1, pool)) {
    return;
  }
  const int groups = w.cols / w.group;
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const uint8_t* q = w.q + r * (w.cols / 2);
      const uint16_t* scales = w.scale_f16 + r * groups;
      const float* xg = x;
      float32x4_t total[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f)};
      for (int g = 0; g < groups; ++g) {
        float32x4_t acc[8] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                              vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        for (int j = 0; j < w.group; j += 32) {
          const int8x16x2_t codes = UnpackCodes(q + j / 2);
          const float32x4x4_t first = WidenInt8(codes.val[0]);
          const float32x4x4_t second = WidenInt8(codes.val[1]);
          for (int v = 0; v < 4; ++v) {
            acc[v] = vfmaq_f32(acc[v], first.val[v], vld1q_f32(xg + j + v * 4));
            acc[v + 4] = vfmaq_f32(acc[v + 4], second.val[v], vld1q_f32(xg + j + 16 + v * 4));
          }
        }
        const float scale = f16_to_f32(scales[g]);
        for (int v = 0; v < 4; ++v) {
          total[v] = vfmaq_n_f32(total[v], vaddq_f32(acc[v], acc[v + 4]), scale);
        }
        q += w.group / 2;
        xg += w.group;
      }
      const float sum =
          vaddvq_f32(vaddq_f32(vaddq_f32(total[0], total[1]), vaddq_f32(total[2], total[3])));
      y[r] = (bias != nullptr) ? sum + bias[r] : sum;
    }
  });
}

// The same product for `n` tokens: with the digit sums for a few, where each token
// gets the bits of NeonGemvQ4, and through the tiled f32 GEMM for more.
void NeonGemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
                ThreadPool& pool) {
  CheckGroups(w, "gemm_q4");
  if (n == 1) {
    NeonGemvQ4(w, x, bias, y, pool);
    return;
  }
  if (n >= 2 && n <= kSplitTokensQ4 && SplitGemmQ4(x, w, bias, y, n, pool)) {
    return;
  }
  const int groups = w.cols / w.group;
  NeonGemmWidened(
      x, bias, y, n, w.rows, w.cols,
      [&](int64_t row, int col, int count, float* out) {
        const uint8_t* q = w.q + row * (w.cols / 2) + col / 2;
        const uint16_t* scales = w.scale_f16 + row * groups + col / w.group;
        for (int j = 0; j < count; j += 32) {
          const int8x16x2_t codes = UnpackCodes(q + j / 2);
          const float scale = f16_to_f32(scales[j / w.group]);
          for (int half = 0; half < 2; ++half) {
            const float32x4x4_t wide = WidenInt8(codes.val[half]);
            for (int v = 0; v < 4; ++v) {
              vst1q_f32(out + j + half * 16 + v * 4, vmulq_n_f32(wide.val[v], scale));
            }
          }
        }
      },
      pool);
}

}  // namespace uinfer
