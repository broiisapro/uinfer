#include "neon_kernels.h"
#include "neon_split_gemv.h"

#include <string>

#include <arm_neon.h>

#include <uinfer/error.h>

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

// From this many tokens on, the tiled GEMM pays for packing its operands.
constexpr int kTiledMinTokens = 8;

// One 16-element int8 chunk widened inside registers:
// int8 -> int16 -> int32 -> f32, four float32x4 vectors.
inline void WidenInt8x16(const int8_t* q, float32x4_t& out0, float32x4_t& out1, float32x4_t& out2,
                         float32x4_t& out3) {
  const int8x16_t qv = vld1q_s8(q);
  const int16x8_t lo16 = vmovl_s8(vget_low_s8(qv));
  const int16x8_t hi16 = vmovl_s8(vget_high_s8(qv));
  out0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
  out1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
  out2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
  out3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
}

inline float HorizontalSum4(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {
  return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}

}  // namespace

// y[r] = sum_j (q[r,j] * scale[r]) * x[j] + bias[r], W8A32. CPUs with SDOT use
// the digit sums of neon_split_gemv.h. Otherwise the int8 weights
// are widened inside registers and accumulated with vfmaq_f32; the per-row
// scale is applied once to the finished dot, which differs in rounding from the
// reference's per-weight dequantization (it stays within INT8_KERNEL_REL_TOL,
// scale-aware). Rows are partitioned with grain 16.
void NeonGemvQ8(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  if (w.group != 0) {
    throw Error("not implemented: uinfer::gemv_q8 with group != 0 (Phase 2)");
  }
  if (SplitGemv<Int8Codes>(
          w.q, w.cols, w.scale, w.rows, w.cols, w.cols, x, bias, y, [](float s) { return s; },
          pool)) {
    return;
  }
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* row = w.q + r * w.cols;
      float32x4_t acc0 = vdupq_n_f32(0.0f);
      float32x4_t acc1 = vdupq_n_f32(0.0f);
      float32x4_t acc2 = vdupq_n_f32(0.0f);
      float32x4_t acc3 = vdupq_n_f32(0.0f);
      int j = 0;
      for (; j + 16 <= w.cols; j += 16) {
        float32x4_t w0;
        float32x4_t w1;
        float32x4_t w2;
        float32x4_t w3;
        WidenInt8x16(row + j, w0, w1, w2, w3);
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + j));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + j + 4));
        acc2 = vfmaq_f32(acc2, w2, vld1q_f32(x + j + 8));
        acc3 = vfmaq_f32(acc3, w3, vld1q_f32(x + j + 12));
      }
      float acc = HorizontalSum4(acc0, acc1, acc2, acc3);
      for (; j < w.cols; ++j) {
        acc += static_cast<float>(row[j]) * x[j];
      }
      acc *= w.scale[r];
      if (bias != nullptr) {
        acc += bias[r];
      }
      y[r] = acc;
    }
  });
}

// The int8 weights as f32 in the tiled GEMM. Pays for packing from about eight
// tokens on.
void NeonGemmQ8Tiled(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                     ThreadPool& pool) {
  NeonGemmWidened(
      x, bias, y, n, w.rows, w.cols,
      [&](int64_t row, int col, int count, float* out) {
        const int8_t* q = w.q + row * w.cols + col;
        const float scale = w.scale[row];
        int j = 0;
        for (; j + 16 <= count; j += 16) {
          float32x4_t wide[4];
          WidenInt8x16(q + j, wide[0], wide[1], wide[2], wide[3]);
          for (int v = 0; v < 4; ++v) {
            vst1q_f32(out + j + v * 4, vmulq_n_f32(wide[v], scale));
          }
        }
        for (; j < count; ++j) {
          out[j] = static_cast<float>(q[j]) * scale;
        }
      },
      pool);
}

// The widening and per-output scale rule of NeonGemvQ8, reusing each weight chunk
// across four tokens.
void NeonGemmQ8Widen(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                     ThreadPool& pool) {
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* row = w.q + r * w.cols;
      const float scale = w.scale[r];
      const float b = (bias != nullptr) ? bias[r] : 0.0f;
      int i = 0;
      for (; i + 4 <= n; i += 4) {
        const float* x0 = x + static_cast<int64_t>(i) * w.cols;
        const float* x1 = x0 + w.cols;
        const float* x2 = x1 + w.cols;
        const float* x3 = x2 + w.cols;
        float32x4_t a00 = vdupq_n_f32(0.0f);
        float32x4_t a01 = vdupq_n_f32(0.0f);
        float32x4_t a02 = vdupq_n_f32(0.0f);
        float32x4_t a03 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f);
        float32x4_t a11 = vdupq_n_f32(0.0f);
        float32x4_t a12 = vdupq_n_f32(0.0f);
        float32x4_t a13 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f);
        float32x4_t a21 = vdupq_n_f32(0.0f);
        float32x4_t a22 = vdupq_n_f32(0.0f);
        float32x4_t a23 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f);
        float32x4_t a31 = vdupq_n_f32(0.0f);
        float32x4_t a32 = vdupq_n_f32(0.0f);
        float32x4_t a33 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 16 <= w.cols; j += 16) {
          float32x4_t w0;
          float32x4_t w1;
          float32x4_t w2;
          float32x4_t w3;
          WidenInt8x16(row + j, w0, w1, w2, w3);
          a00 = vfmaq_f32(a00, w0, vld1q_f32(x0 + j));
          a01 = vfmaq_f32(a01, w1, vld1q_f32(x0 + j + 4));
          a02 = vfmaq_f32(a02, w2, vld1q_f32(x0 + j + 8));
          a03 = vfmaq_f32(a03, w3, vld1q_f32(x0 + j + 12));
          a10 = vfmaq_f32(a10, w0, vld1q_f32(x1 + j));
          a11 = vfmaq_f32(a11, w1, vld1q_f32(x1 + j + 4));
          a12 = vfmaq_f32(a12, w2, vld1q_f32(x1 + j + 8));
          a13 = vfmaq_f32(a13, w3, vld1q_f32(x1 + j + 12));
          a20 = vfmaq_f32(a20, w0, vld1q_f32(x2 + j));
          a21 = vfmaq_f32(a21, w1, vld1q_f32(x2 + j + 4));
          a22 = vfmaq_f32(a22, w2, vld1q_f32(x2 + j + 8));
          a23 = vfmaq_f32(a23, w3, vld1q_f32(x2 + j + 12));
          a30 = vfmaq_f32(a30, w0, vld1q_f32(x3 + j));
          a31 = vfmaq_f32(a31, w1, vld1q_f32(x3 + j + 4));
          a32 = vfmaq_f32(a32, w2, vld1q_f32(x3 + j + 8));
          a33 = vfmaq_f32(a33, w3, vld1q_f32(x3 + j + 12));
        }
        float acc0 = HorizontalSum4(a00, a01, a02, a03);
        float acc1 = HorizontalSum4(a10, a11, a12, a13);
        float acc2 = HorizontalSum4(a20, a21, a22, a23);
        float acc3 = HorizontalSum4(a30, a31, a32, a33);
        for (int t = j; t < w.cols; ++t) {
          const float qt = static_cast<float>(row[t]);
          acc0 += qt * x0[t];
          acc1 += qt * x1[t];
          acc2 += qt * x2[t];
          acc3 += qt * x3[t];
        }
        y[static_cast<int64_t>(i) * w.rows + r] = acc0 * scale + b;
        y[static_cast<int64_t>(i + 1) * w.rows + r] = acc1 * scale + b;
        y[static_cast<int64_t>(i + 2) * w.rows + r] = acc2 * scale + b;
        y[static_cast<int64_t>(i + 3) * w.rows + r] = acc3 * scale + b;
      }
      for (; i < n; ++i) {
        const float* xi = x + static_cast<int64_t>(i) * w.cols;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 16 <= w.cols; j += 16) {
          float32x4_t w0;
          float32x4_t w1;
          float32x4_t w2;
          float32x4_t w3;
          WidenInt8x16(row + j, w0, w1, w2, w3);
          acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xi + j));
          acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xi + j + 4));
          acc2 = vfmaq_f32(acc2, w2, vld1q_f32(xi + j + 8));
          acc3 = vfmaq_f32(acc3, w3, vld1q_f32(xi + j + 12));
        }
        float acc = HorizontalSum4(acc0, acc1, acc2, acc3);
        for (; j < w.cols; ++j) {
          acc += static_cast<float>(row[j]) * xi[j];
        }
        y[static_cast<int64_t>(i) * w.rows + r] = acc * scale + b;
      }
    }
  });
}

// Y[i,r] = sum_j (q[r,j] * scale[r]) * X[i,j] + bias[r]. The choice depends only
// on the CPU, `n` and the shape; rows are partitioned in multiples of 16.
void NeonGemmQ8(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                ThreadPool& pool) {
  if (w.group != 0) {
    throw Error("not implemented: uinfer::gemm_q8 with group != 0 (Phase 2)");
  }
  if (n == 1) {
    NeonGemvQ8(w, x, bias, y, pool);
    return;
  }
  if (NeonGemmQ8Split(x, w, bias, y, n, pool)) {
    return;
  }
  if (n >= kTiledMinTokens) {
    NeonGemmQ8Tiled(x, w, bias, y, n, pool);
  } else {
    NeonGemmQ8Widen(x, w, bias, y, n, pool);
  }
}

}  // namespace uinfer
