#include "neon_kernels.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include <arm_neon.h>

#include <uinfer/error.h>

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

// From this many tokens on, the tiled GEMM pays for packing its operands.
constexpr int kTiledMinTokens = 8;

// Horizontal sum of four independent float32x4 accumulators. The summation
// order is fixed, so the result does not depend on the thread count.
inline float HorizontalSum(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {
  return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}

}  // namespace

// y[M] = W[M,K] x[K] + bias[M]. Rows are partitioned with grain 16 so no two
// threads write a shared output cache line; each row is reduced by one thread
// with four independent accumulators plus a scalar tail for K % 16.
void NeonGemvF32(const float* w, const float* x, const float* bias, float* y, int m, int k,
                 ThreadPool& pool) {
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      float32x4_t acc0 = vdupq_n_f32(0.0f);
      float32x4_t acc1 = vdupq_n_f32(0.0f);
      float32x4_t acc2 = vdupq_n_f32(0.0f);
      float32x4_t acc3 = vdupq_n_f32(0.0f);
      int j = 0;
      for (; j + 16 <= k; j += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(row + j), vld1q_f32(x + j));
        acc1 = vfmaq_f32(acc1, vld1q_f32(row + j + 4), vld1q_f32(x + j + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(row + j + 8), vld1q_f32(x + j + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(row + j + 12), vld1q_f32(x + j + 12));
      }
      float acc = HorizontalSum(acc0, acc1, acc2, acc3);
      for (; j < k; ++j) {
        acc += row[j] * x[j];
      }
      if (bias != nullptr) {
        acc += bias[r];
      }
      y[r] = acc;
    }
  });
}

// Y[N,M] = X[N,K] W[M,K]^T + bias[M]. The two implementations add in different
// orders, but the choice depends only on `n`, never on the thread count.
void NeonGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m, int k,
                 ThreadPool& pool) {
  if (n >= kTiledMinTokens) {
    NeonGemmF32Tiled(x, w, bias, y, n, m, k, pool);
  } else {
    NeonGemmF32RowDot(x, w, bias, y, n, m, k, pool);
  }
}

// Nothing is packed: each weight row is register-reused across a block of four
// tokens (16 float32x4 accumulators: 4 tokens x 4 K-planes). Rows are
// partitioned with grain 16, so each weight row is loaded once per four tokens
// and each output element is reduced by one thread.
void NeonGemmF32RowDot(const float* x, const float* w, const float* bias, float* y, int n, int m,
                       int k, ThreadPool& pool) {
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      const float b = (bias != nullptr) ? bias[r] : 0.0f;
      int i = 0;
      for (; i + 4 <= n; i += 4) {
        const float* x0 = x + static_cast<int64_t>(i) * k;
        const float* x1 = x0 + k;
        const float* x2 = x1 + k;
        const float* x3 = x2 + k;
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
        for (; j + 16 <= k; j += 16) {
          const float32x4_t w0 = vld1q_f32(row + j);
          const float32x4_t w1 = vld1q_f32(row + j + 4);
          const float32x4_t w2 = vld1q_f32(row + j + 8);
          const float32x4_t w3 = vld1q_f32(row + j + 12);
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
        float acc0 = HorizontalSum(a00, a01, a02, a03);
        float acc1 = HorizontalSum(a10, a11, a12, a13);
        float acc2 = HorizontalSum(a20, a21, a22, a23);
        float acc3 = HorizontalSum(a30, a31, a32, a33);
        for (int t = j; t < k; ++t) {
          acc0 += row[t] * x0[t];
          acc1 += row[t] * x1[t];
          acc2 += row[t] * x2[t];
          acc3 += row[t] * x3[t];
        }
        y[static_cast<int64_t>(i) * m + r] = acc0 + b;
        y[static_cast<int64_t>(i + 1) * m + r] = acc1 + b;
        y[static_cast<int64_t>(i + 2) * m + r] = acc2 + b;
        y[static_cast<int64_t>(i + 3) * m + r] = acc3 + b;
      }
      // Fewer than four tokens left: one row-dot per token, same accumulation
      // order as NeonGemvF32.
      for (; i < n; ++i) {
        const float* xi = x + static_cast<int64_t>(i) * k;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 16 <= k; j += 16) {
          acc0 = vfmaq_f32(acc0, vld1q_f32(row + j), vld1q_f32(xi + j));
          acc1 = vfmaq_f32(acc1, vld1q_f32(row + j + 4), vld1q_f32(xi + j + 4));
          acc2 = vfmaq_f32(acc2, vld1q_f32(row + j + 8), vld1q_f32(xi + j + 8));
          acc3 = vfmaq_f32(acc3, vld1q_f32(row + j + 12), vld1q_f32(xi + j + 12));
        }
        float acc = HorizontalSum(acc0, acc1, acc2, acc3);
        for (; j < k; ++j) {
          acc += row[j] * xi[j];
        }
        y[static_cast<int64_t>(i) * m + r] = acc + b;
      }
    }
  });
}

// In-place RMSNorm. The sum of squares is accumulated in double (two lanes at
// a time) to match the reference's precision; the elementwise pass is pure
// NEON. y may alias x because the whole reduction finishes before any write.
void NeonRmsNorm(const float* x, const float* w, float* y, int n, float eps) {
  if (n < 1) {
    throw Error("rmsnorm: n must be >= 1, got " + std::to_string(n));
  }
  float64x2_t sum0 = vdupq_n_f64(0.0);
  float64x2_t sum1 = vdupq_n_f64(0.0);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    const float64x2_t d00 = vcvt_f64_f32(vget_low_f32(v0));
    const float64x2_t d01 = vcvt_f64_f32(vget_high_f32(v0));
    const float64x2_t d10 = vcvt_f64_f32(vget_low_f32(v1));
    const float64x2_t d11 = vcvt_f64_f32(vget_high_f32(v1));
    sum0 = vfmaq_f64(sum0, d00, d00);
    sum0 = vfmaq_f64(sum0, d01, d01);
    sum1 = vfmaq_f64(sum1, d10, d10);
    sum1 = vfmaq_f64(sum1, d11, d11);
  }
  double sum_squares = vaddvq_f64(vaddq_f64(sum0, sum1));
  for (; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float scale =
      static_cast<float>(1.0 / std::sqrt(sum_squares / static_cast<double>(n) + eps));
  const float32x4_t scale_v = vdupq_n_f32(scale);
  i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), scale_v), vld1q_f32(w + i)));
    vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), scale_v), vld1q_f32(w + i + 4)));
    vst1q_f32(y + i + 8, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8), scale_v), vld1q_f32(w + i + 8)));
    vst1q_f32(y + i + 12,
              vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), scale_v), vld1q_f32(w + i + 12)));
  }
  for (; i < n; ++i) {
    y[i] = x[i] * scale * w[i];
  }
}

// Non-interleaved rotate_half over [n_heads, head_dim]. Four pairs per
// iteration, scalar tail for head_dim/2 % 4.
void NeonRope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin) {
  (void)pos;
  const int half = head_dim / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* head = v + static_cast<int64_t>(h) * head_dim;
    int i = 0;
    for (; i + 4 <= half; i += 4) {
      const float32x4_t v0 = vld1q_f32(head + i);
      const float32x4_t v1 = vld1q_f32(head + i + half);
      const float32x4_t c = vld1q_f32(cos + i);
      const float32x4_t s = vld1q_f32(sin + i);
      const float32x4_t out0 = vsubq_f32(vmulq_f32(v0, c), vmulq_f32(v1, s));
      const float32x4_t out1 = vaddq_f32(vmulq_f32(v1, c), vmulq_f32(v0, s));
      vst1q_f32(head + i, out0);
      vst1q_f32(head + i + half, out1);
    }
    for (; i < half; ++i) {
      const float v0 = head[i];
      const float v1 = head[i + half];
      head[i] = v0 * cos[i] - v1 * sin[i];
      head[i + half] = v1 * cos[i] + v0 * sin[i];
    }
  }
}

// Stable in-place softmax. The max and the normalization are vectorized; the
// exponential is std::exp on the four lanes of each vector, which matches the
// reference's expf rounding closely (no polynomial approximation is used). The
// sum of the exponentials is accumulated in double.
void NeonSoftmax(float* x, int n) {
  if (n < 1) {
    throw Error("softmax: n must be >= 1, got " + std::to_string(n));
  }
  float32x4_t vmax = vdupq_n_f32(-std::numeric_limits<float>::infinity());
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    vmax = vmaxq_f32(vmax, vld1q_f32(x + i));
    vmax = vmaxq_f32(vmax, vld1q_f32(x + i + 4));
    vmax = vmaxq_f32(vmax, vld1q_f32(x + i + 8));
    vmax = vmaxq_f32(vmax, vld1q_f32(x + i + 12));
  }
  float max_value = vmaxvq_f32(vmax);
  for (; i < n; ++i) {
    max_value = std::max(max_value, x[i]);
  }

  i = 0;
  for (; i + 4 <= n; i += 4) {
    float lanes[4];
    vst1q_f32(lanes, vsubq_f32(vld1q_f32(x + i), vdupq_n_f32(max_value)));
    lanes[0] = std::exp(lanes[0]);
    lanes[1] = std::exp(lanes[1]);
    lanes[2] = std::exp(lanes[2]);
    lanes[3] = std::exp(lanes[3]);
    vst1q_f32(x + i, vld1q_f32(lanes));
  }
  for (; i < n; ++i) {
    x[i] = std::exp(x[i] - max_value);
  }

  float64x2_t sum0 = vdupq_n_f64(0.0);
  float64x2_t sum1 = vdupq_n_f64(0.0);
  i = 0;
  for (; i + 8 <= n; i += 8) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    sum0 = vaddq_f64(sum0, vcvt_f64_f32(vget_low_f32(v0)));
    sum0 = vaddq_f64(sum0, vcvt_f64_f32(vget_high_f32(v0)));
    sum1 = vaddq_f64(sum1, vcvt_f64_f32(vget_low_f32(v1)));
    sum1 = vaddq_f64(sum1, vcvt_f64_f32(vget_high_f32(v1)));
  }
  double sum = vaddvq_f64(vaddq_f64(sum0, sum1));
  for (; i < n; ++i) {
    sum += static_cast<double>(x[i]);
  }
  const float inv = static_cast<float>(1.0 / sum);
  const float32x4_t inv_sum = vdupq_n_f32(inv);
  i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv_sum));
    vst1q_f32(x + i + 4, vmulq_f32(vld1q_f32(x + i + 4), inv_sum));
    vst1q_f32(x + i + 8, vmulq_f32(vld1q_f32(x + i + 8), inv_sum));
    vst1q_f32(x + i + 12, vmulq_f32(vld1q_f32(x + i + 12), inv_sum));
  }
  for (; i < n; ++i) {
    x[i] *= inv;
  }
}

// out = gate * sigmoid(gate) * up. The sigmoid exponential is std::exp per
// lane (the same expf the reference uses); divide-then-multiply keeps the
// reference's operation order.
void NeonSiluMul(const float* gate, const float* up, float* out, int n) {
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float lanes[4];
    vst1q_f32(lanes, vld1q_f32(gate + i));
    lanes[0] = 1.0f + std::exp(-lanes[0]);
    lanes[1] = 1.0f + std::exp(-lanes[1]);
    lanes[2] = 1.0f + std::exp(-lanes[2]);
    lanes[3] = 1.0f + std::exp(-lanes[3]);
    const float32x4_t out_v =
        vmulq_f32(vdivq_f32(vld1q_f32(gate + i), vld1q_f32(lanes)), vld1q_f32(up + i));
    vst1q_f32(out + i, out_v);
  }
  for (; i < n; ++i) {
    out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
  }
}

float NeonDot(const float* a, const float* b, int n) {
  if (n < 0) {
    throw Error("dot: n must be >= 0, got " + std::to_string(n));
  }
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  float acc = HorizontalSum(acc0, acc1, acc2, acc3);
  for (; i < n; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

void NeonAxpy(float a, const float* x, float* y, int n) {
  if (n < 0) {
    throw Error("axpy: n must be >= 0, got " + std::to_string(n));
  }
  const float32x4_t a_v = vdupq_n_f32(a);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), a_v, vld1q_f32(x + i)));
    vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), a_v, vld1q_f32(x + i + 4)));
    vst1q_f32(y + i + 8, vfmaq_f32(vld1q_f32(y + i + 8), a_v, vld1q_f32(x + i + 8)));
    vst1q_f32(y + i + 12, vfmaq_f32(vld1q_f32(y + i + 12), a_v, vld1q_f32(x + i + 12)));
  }
  for (; i < n; ++i) {
    y[i] += a * x[i];
  }
}

}  // namespace uinfer
