#include "neon_kernels.h"
#include "neon_split_gemv.h"

#include <algorithm>
#include <cstdint>
#include <memory>

#include <arm_neon.h>

#include <uinfer/cpu_info.h>
#include <uinfer/threadpool.h>

// int8 weights times a few f32 rows with the digit sums of neon_split_gemv.h.
//
// SMMLA multiplies two rows of eight int8 values by two others, so one
// instruction takes two digits of a token against two weight rows. The weights
// are never widened, and eight rows of them stay in L1 while every token uses
// them. All sums are exact and the last few f32 operations are the ones of
// SplitGemv, so a token gets the same bits alone and in any batch. CPUs without
// SMMLA run the SDOT rows of SplitGemv in the same order.
#define UINFER_TARGET_I8MM __attribute__((target("dotprod,i8mm")))

namespace uinfer {
namespace {

// Weight rows per step. A tile covers all of them for one or two tokens and half
// of them for three or four, which is 16 accumulators for two or four tokens.
constexpr int kRows = 8;
constexpr int kTileTokens = 4;

// The int8 codes of `kRows` rows, and their last cols % 16 columns zero padded.
struct WeightRows {
  const int8_t* codes[kRows];
  int8_t tail[kRows][16];
};

// Reorders one token's digits from [d0][d1][d2][d3] per 16 columns to
// [d0 d1][d2 d3] for the first 8 columns and the same for the last 8.
void PairDigits(int8_t* digits, int blocks) {
  for (int b = 0; b < blocks; ++b, digits += 64) {
    const int64x2_t d0 = vreinterpretq_s64_s8(vld1q_s8(digits));
    const int64x2_t d1 = vreinterpretq_s64_s8(vld1q_s8(digits + 16));
    const int64x2_t d2 = vreinterpretq_s64_s8(vld1q_s8(digits + 32));
    const int64x2_t d3 = vreinterpretq_s64_s8(vld1q_s8(digits + 48));
    vst1q_s8(digits, vreinterpretq_s8_s64(vzip1q_s64(d0, d1)));
    vst1q_s8(digits + 16, vreinterpretq_s8_s64(vzip1q_s64(d2, d3)));
    vst1q_s8(digits + 32, vreinterpretq_s8_s64(vzip2q_s64(d0, d1)));
    vst1q_s8(digits + 48, vreinterpretq_s8_s64(vzip2q_s64(d2, d3)));
  }
}

// sums[token][first_row + row][digit] over all columns, for `Pairs` pairs of rows.
template <int Tokens, int Pairs>
UINFER_TARGET_I8MM void Tile(const WeightRows& w, int first_row, int cols, const int8_t* digits,
                             int64_t token_stride, int32x4_t (*sums)[kRows]) {
  int32x4_t acc[Tokens][Pairs][2];
  for (int t = 0; t < Tokens; ++t) {
    for (int p = 0; p < Pairs; ++p) {
      acc[t][p][0] = vdupq_n_s32(0);
      acc[t][p][1] = vdupq_n_s32(0);
    }
  }
  const int whole = cols / 16;
  const int blocks = (cols + 15) / 16;
  for (int b = 0; b < blocks; ++b) {
    int8x16_t codes[2][Pairs];  // [columns 0 to 7 or 8 to 15][pair of rows]
    for (int p = 0; p < Pairs; ++p) {
      const int row = first_row + p * 2;
      const int64_t at = static_cast<int64_t>(b) * 16;
      const int64x2_t even =
          vreinterpretq_s64_s8(vld1q_s8(b < whole ? w.codes[row] + at : w.tail[row]));
      const int64x2_t odd =
          vreinterpretq_s64_s8(vld1q_s8(b < whole ? w.codes[row + 1] + at : w.tail[row + 1]));
      codes[0][p] = vreinterpretq_s8_s64(vzip1q_s64(even, odd));
      codes[1][p] = vreinterpretq_s8_s64(vzip2q_s64(even, odd));
    }
    for (int half = 0; half < 2; ++half) {
      for (int t = 0; t < Tokens; ++t) {
        const int8_t* x = digits + t * token_stride + static_cast<int64_t>(b) * 64 + half * 32;
        const int8x16_t high = vld1q_s8(x);
        const int8x16_t low = vld1q_s8(x + 16);
        for (int p = 0; p < Pairs; ++p) {
          acc[t][p][0] = vmmlaq_s32(acc[t][p][0], high, codes[half][p]);
          acc[t][p][1] = vmmlaq_s32(acc[t][p][1], low, codes[half][p]);
        }
      }
    }
  }
  for (int t = 0; t < Tokens; ++t) {
    for (int p = 0; p < Pairs; ++p) {
      sums[t][first_row + p * 2] = vuzp1q_s32(acc[t][p][0], acc[t][p][1]);
      sums[t][first_row + p * 2 + 1] = vuzp2q_s32(acc[t][p][0], acc[t][p][1]);
    }
  }
}

void AllRows(const WeightRows& w, int cols, const int8_t* digits, int64_t token_stride, int tokens,
             int32x4_t (*sums)[kRows]) {
  switch (tokens) {
    case 1:
      Tile<1, 4>(w, 0, cols, digits, token_stride, sums);
      break;
    case 2:
      Tile<2, 4>(w, 0, cols, digits, token_stride, sums);
      break;
    case 3:
      Tile<3, 2>(w, 0, cols, digits, token_stride, sums);
      Tile<3, 2>(w, 4, cols, digits, token_stride, sums);
      break;
    default:
      Tile<4, 2>(w, 0, cols, digits, token_stride, sums);
      Tile<4, 2>(w, 4, cols, digits, token_stride, sums);
  }
}

// Rows past the end repeat the last one; their sums are dropped.
WeightRows Gather(const QMatrix8& w, int64_t first, int rows) {
  const int whole = w.cols / 16 * 16;
  WeightRows out = {};
  for (int i = 0; i < kRows; ++i) {
    out.codes[i] = w.q + (first + std::min(i, rows - 1)) * w.cols;
    std::copy_n(out.codes[i] + whole, w.cols - whole, out.tail[i]);
  }
  return out;
}

// The scaled digit sums of up to eight rows for one token, without SMMLA.
void SdotRows(const QMatrix8& w, int64_t first, int rows, const int8_t* digits,
              float32x4_t* total) {
  int row = 0;
  const auto scale = [&](int i, int) { return w.scale[first + row + i]; };
  for (; row + kSplitRows <= rows; row += kSplitRows) {
    SplitRows<kSplitRows, Int8Codes>(w.q + (first + row) * w.cols, w.cols, w.cols, w.cols, digits,
                                     scale, total + row);
  }
  for (; row < rows; ++row) {
    SplitRows<1, Int8Codes>(w.q + (first + row) * w.cols, w.cols, w.cols, w.cols, digits, scale,
                            total + row);
  }
}

}  // namespace

bool NeonGemmQ8SplitIsa(NeonInt8Isa isa, const float* x, const QMatrix8& w, const float* bias,
                        float* y, int n, ThreadPool& pool) {
  if (isa == NeonInt8Isa::Base || w.cols > kSplitMaxCols || n > kSplitMaxTokens) {
    return false;
  }
  const bool smmla = isa == NeonInt8Isa::I8mm;
  const int blocks = (w.cols + 15) / 16;
  const int64_t token_stride = static_cast<int64_t>(blocks) * 64;
  const std::unique_ptr<int8_t[]> digits(new int8_t[static_cast<size_t>(token_stride * n)]);
  float units[kSplitMaxTokens];
  bool fits[kSplitMaxTokens];
  // Under a microsecond per token, so not worth waking the workers.
  for (int t = 0; t < n; ++t) {
    int8_t* own = digits.get() + t * token_stride;
    fits[t] = SplitActivations(x + static_cast<int64_t>(t) * w.cols, w.cols, own, &units[t]);
    if (!fits[t]) {
      std::fill_n(own, token_stride, int8_t{0});
    } else if (smmla) {
      PairDigits(own, blocks);
    }
  }
  const int64_t grain = NeonGemvRowGrain(static_cast<int64_t>(w.cols) * n);
  const auto finish = [&](const float32x4_t* total, int rows, int t, int64_t r) {
    if (!fits[t]) {
      return;
    }
    const float place[4] = {units[t] * 0x1p24f, units[t] * 0x1p16f, units[t] * 0x1p8f, units[t]};
    const float32x4_t place_v = vld1q_f32(place);
    float* out = y + static_cast<int64_t>(t) * w.rows + r;
    for (int row = 0; row < rows; ++row) {
      const float sum = vaddvq_f32(vmulq_f32(total[row], place_v));
      out[row] = (bias != nullptr) ? sum + bias[r + row] : sum;
    }
  };
  pool.parallel_for(0, w.rows, grain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; r += kRows) {
      const int rows = static_cast<int>(std::min<int64_t>(end - r, kRows));
      if (smmla) {
        const WeightRows weights = Gather(w, r, rows);
        for (int t = 0; t < n; t += kTileTokens) {
          const int tokens = std::min(n - t, kTileTokens);
          int32x4_t sums[kTileTokens][kRows];
          AllRows(weights, w.cols, digits.get() + t * token_stride, token_stride, tokens, sums);
          for (int i = 0; i < tokens; ++i) {
            float32x4_t total[kRows];
            for (int row = 0; row < rows; ++row) {
              total[row] =
                  vfmaq_n_f32(vdupq_n_f32(0.0f), vcvtq_f32_s32(sums[i][row]), w.scale[r + row]);
            }
            finish(total, rows, t + i, r);
          }
        }
      } else {
        for (int t = 0; t < n; ++t) {
          float32x4_t total[kRows];
          SdotRows(w, r, rows, digits.get() + t * token_stride, total);
          finish(total, rows, t, r);
        }
      }
    }
  });
  // NeonGemvQ8 widens the tokens that the digits cannot hold.
  for (int t = 0; t < n; ++t) {
    if (!fits[t]) {
      NeonGemvQ8(w, x + static_cast<int64_t>(t) * w.cols, bias,
                 y + static_cast<int64_t>(t) * w.rows, pool);
    }
  }
  return true;
}

bool NeonGemmQ8Split(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                     ThreadPool& pool) {
  const CpuInfo& cpu = CpuInfo::get();
  if (!cpu.dotprod) {
    return false;
  }
  return NeonGemmQ8SplitIsa(cpu.i8mm ? NeonInt8Isa::I8mm : NeonInt8Isa::DotProd, x, w, bias, y, n,
                            pool);
}

}  // namespace uinfer
