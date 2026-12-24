#include "neon_block_gemm.h"
#include "neon_kernels.h"

#include <algorithm>
#include <bit>
#include <cstdint>

#include <arm_neon.h>

#include <uinfer/cpu_info.h>
#include <uinfer/tensor.h>

// bf16 weights. Without the BF16 extension every weight is widened exactly to
// f32. With it, x is rounded to bf16 and BFDOT or BFMMLA multiply pairs, which
// stays within BF16_KERNEL_REL_TOL. The baseline build targets Armv8.0, so
// those functions name the extension and are only called after a CPU check.
#define UINFER_TARGET_BF16 __attribute__((target("bf16")))

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;
// Columns of x rounded at a time by the BFDOT kernel (8 KiB of stack).
constexpr int kGemvBlock = 4096;
// Below this many tokens, packing costs more than the tiles save.
constexpr int kTiledMinTokens = 4;

inline float HorizontalSum(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {
  return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}

inline float WidenOne(uint16_t w) { return std::bit_cast<float>(static_cast<uint32_t>(w) << 16); }

inline float32x4_t WidenLow(uint16x8_t w) {
  return vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w), 16));
}

inline float32x4_t WidenHigh(uint16x8_t w) {
  return vreinterpretq_f32_u32(vshll_high_n_u16(w, 16));
}

float DotWiden(const uint16_t* w, const float* x, int n) {
  float32x4_t acc[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
  int j = 0;
  for (; j + 16 <= n; j += 16) {
    const uint16x8_t w0 = vld1q_u16(w + j);
    const uint16x8_t w1 = vld1q_u16(w + j + 8);
    acc[0] = vfmaq_f32(acc[0], WidenLow(w0), vld1q_f32(x + j));
    acc[1] = vfmaq_f32(acc[1], WidenHigh(w0), vld1q_f32(x + j + 4));
    acc[2] = vfmaq_f32(acc[2], WidenLow(w1), vld1q_f32(x + j + 8));
    acc[3] = vfmaq_f32(acc[3], WidenHigh(w1), vld1q_f32(x + j + 12));
  }
  float sum = HorizontalSum(acc[0], acc[1], acc[2], acc[3]);
  for (; j < n; ++j) {
    sum += WidenOne(w[j]) * x[j];
  }
  return sum;
}

UINFER_TARGET_BF16 void RoundToBf16(const float* x, int n, uint16_t* out) {
  int j = 0;
  for (; j + 8 <= n; j += 8) {
    const bfloat16x8_t low = vcvtq_low_bf16_f32(vld1q_f32(x + j));
    vst1q_u16(out + j, vreinterpretq_u16_bf16(vcvtq_high_bf16_f32(low, vld1q_f32(x + j + 4))));
  }
  if (j < n) {
    float padded[8] = {};
    std::copy_n(x + j, n - j, padded);
    uint16_t rounded[8];
    RoundToBf16(padded, 8, rounded);
    std::copy_n(rounded, n - j, out + j);
  }
}

UINFER_TARGET_BF16 inline bfloat16x8_t LoadBf16(const uint16_t* p) {
  return vreinterpretq_bf16_u16(vld1q_u16(p));
}

UINFER_TARGET_BF16 float DotBfdot(const uint16_t* w, const uint16_t* x, int n) {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  int j = 0;
  for (; j + 32 <= n; j += 32) {
    acc0 = vbfdotq_f32(acc0, LoadBf16(w + j), LoadBf16(x + j));
    acc1 = vbfdotq_f32(acc1, LoadBf16(w + j + 8), LoadBf16(x + j + 8));
    acc2 = vbfdotq_f32(acc2, LoadBf16(w + j + 16), LoadBf16(x + j + 16));
    acc3 = vbfdotq_f32(acc3, LoadBf16(w + j + 24), LoadBf16(x + j + 24));
  }
  for (; j + 8 <= n; j += 8) {
    acc0 = vbfdotq_f32(acc0, LoadBf16(w + j), LoadBf16(x + j));
  }
  float sum = HorizontalSum(acc0, acc1, acc2, acc3);
  for (; j < n; ++j) {
    sum += WidenOne(w[j]) * WidenOne(x[j]);
  }
  return sum;
}

// Rounds `count` token rows to bf16 and interleaves them in units of four.
void PackRounded(const float* src, int64_t stride, int count, int lanes, int depth, uint16_t* out) {
  uint16_t rounded[kBlockTokens * 128];
  for (int j = 0; j < depth; j += 128) {
    const int part = std::min(depth - j, 128);
    for (int i = 0; i < count; ++i) {
      RoundToBf16(src + i * stride + j, part, rounded + static_cast<int64_t>(i) * 128);
    }
    PackUnits<4>(rounded, 128, count, lanes, part, out + static_cast<int64_t>(j) * lanes);
  }
}

// BFMMLA multiplies a 2x4 by a 4x2 block: each accumulator holds two tokens by
// two rows. See neon_block_gemm.h for the layout.
template <int Pairs>
UINFER_TARGET_BF16 void TileBfmmla(const uint16_t* x, const uint16_t* w, int units, float* sums) {
  float32x4_t acc[Pairs][4];
  for (int i = 0; i < Pairs; ++i) {
    for (int v = 0; v < 4; ++v) {
      acc[i][v] = vdupq_n_f32(0.0f);
    }
  }
  for (int u = 0; u < units; ++u) {
    const bfloat16x8_t w0 = LoadBf16(w);
    const bfloat16x8_t w1 = LoadBf16(w + 8);
    const bfloat16x8_t w2 = LoadBf16(w + 16);
    const bfloat16x8_t w3 = LoadBf16(w + 24);
    for (int i = 0; i < Pairs; ++i) {
      const bfloat16x8_t xv = LoadBf16(x + i * 8);
      acc[i][0] = vbfmmlaq_f32(acc[i][0], xv, w0);
      acc[i][1] = vbfmmlaq_f32(acc[i][1], xv, w1);
      acc[i][2] = vbfmmlaq_f32(acc[i][2], xv, w2);
      acc[i][3] = vbfmmlaq_f32(acc[i][3], xv, w3);
    }
    x += Pairs * 8;
    w += kBlockRows * 4;
  }
  for (int i = 0; i < Pairs; ++i) {
    float* first = sums + i * 2 * kBlockRows;
    float* second = first + kBlockRows;
    for (int v = 0; v < 4; ++v) {
      vst1_f32(first + v * 2, vadd_f32(vld1_f32(first + v * 2), vget_low_f32(acc[i][v])));
      vst1_f32(second + v * 2, vadd_f32(vld1_f32(second + v * 2), vget_high_f32(acc[i][v])));
    }
  }
}

constexpr BlockGemm<float, uint16_t, uint16_t, float> kBfmmlaGemm = {
    4,
    2,
    &PackRounded,
    &PackUnits<4, uint16_t>,
    {nullptr, nullptr, TileBfmmla<1>, nullptr, TileBfmmla<2>, nullptr, TileBfmmla<3>, nullptr,
     TileBfmmla<4>}};

bool HasBf16() {
  static const bool has = CpuInfo::get().bf16;
  return has;
}

}  // namespace

// y[r] = sum_j w[r,j] * x[j] + bias[r]. Rows are partitioned with grain 16. The
// BFDOT version sums blocks of 4096 columns, a split that never moves.
void NeonGemvBf16Isa(NeonBf16Isa isa, const QMatrixBF16& w, const float* x, const float* bias,
                     float* y, ThreadPool& pool) {
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    if (isa == NeonBf16Isa::Widen) {
      for (int64_t r = begin; r < end; ++r) {
        y[r] = DotWiden(w.w + r * w.cols, x, w.cols);
      }
    } else {
      std::fill(y + begin, y + end, 0.0f);
      uint16_t rounded[kGemvBlock];
      for (int j = 0; j < w.cols; j += kGemvBlock) {
        const int count = std::min(w.cols - j, kGemvBlock);
        RoundToBf16(x + j, count, rounded);
        for (int64_t r = begin; r < end; ++r) {
          y[r] += DotBfdot(w.w + r * w.cols + j, rounded, count);
        }
      }
    }
    if (bias != nullptr) {
      for (int64_t r = begin; r < end; ++r) {
        y[r] += bias[r];
      }
    }
  });
}

void NeonGemmBf16Isa(NeonBf16Isa isa, const float* x, const QMatrixBF16& w, const float* bias,
                     float* y, int n, ThreadPool& pool) {
  if (n < kTiledMinTokens) {
    for (int64_t i = 0; i < n; ++i) {
      NeonGemvBf16Isa(isa, w, x + i * w.cols, bias, y + i * w.rows, pool);
    }
    return;
  }
  if (isa == NeonBf16Isa::Bf16) {
    RunBlockGemm(
        kBfmmlaGemm, x, w.w, w.rows, w.cols, n, y,
        [&](float sum, int64_t, int64_t r) { return bias != nullptr ? sum + bias[r] : sum; }, pool);
    return;
  }
  NeonGemmWidened(
      x, bias, y, n, w.rows, w.cols,
      [&](int64_t row, int col, int count, float* out) {
        const uint16_t* src = w.w + row * w.cols + col;
        int j = 0;
        for (; j + 8 <= count; j += 8) {
          const uint16x8_t eight = vld1q_u16(src + j);
          vst1q_f32(out + j, WidenLow(eight));
          vst1q_f32(out + j + 4, WidenHigh(eight));
        }
        for (; j < count; ++j) {
          out[j] = WidenOne(src[j]);
        }
      },
      pool);
}

void NeonGemvBf16(const QMatrixBF16& w, const float* x, const float* bias, float* y,
                  ThreadPool& pool) {
  NeonGemvBf16Isa(HasBf16() ? NeonBf16Isa::Bf16 : NeonBf16Isa::Widen, w, x, bias, y, pool);
}

// Apple cores run BFMMLA at a fraction of their FMA rate: on an M5, widening
// into the f32 tiles is about twice as fast for a 128-token prompt, and exact.
// BFDOT still wins for the few tokens that are not tiled.
void NeonGemmBf16(const float* x, const QMatrixBF16& w, const float* bias, float* y, int n,
                  ThreadPool& pool) {
#if defined(__APPLE__)
  const bool use_bf16 = HasBf16() && n < kTiledMinTokens;
#else
  const bool use_bf16 = HasBf16();
#endif
  NeonGemmBf16Isa(use_bf16 ? NeonBf16Isa::Bf16 : NeonBf16Isa::Widen, x, w, bias, y, n, pool);
}

}  // namespace uinfer
