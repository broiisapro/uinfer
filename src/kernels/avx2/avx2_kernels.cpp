#include <uinfer/error.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include <immintrin.h>

#include "../backends.h"
#include "avx2_gemm_f32.h"
#include "avx2_quant.h"

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;

inline float HorizontalSum(__m256 v) {
  const __m128 low = _mm256_castps256_ps128(v);
  const __m128 high = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(low, high);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

inline double HorizontalSumDouble(__m256d v) {
  const __m128d low = _mm256_castpd256_pd128(v);
  const __m128d high = _mm256_extractf128_pd(v, 1);
  __m128d sum = _mm_add_pd(low, high);
  sum = _mm_hadd_pd(sum, sum);
  return _mm_cvtsd_f64(sum);
}

inline float HorizontalMax(__m256 v) {
  const __m128 low = _mm256_castps256_ps128(v);
  const __m128 high = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_max_ps(low, high);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

// exp(x) = 2^n * exp(r) with n = round(x * log2 e), |r| <= log(2)/2: a
// degree-7 polynomial (truncation error < 1e-8 relative) and an exact 2^n
// built in the exponent field. Inputs outside the f32 normal range saturate
// to +inf / 0 like libm (the subnormal range flushes to 0, an absolute error
// below 1.2e-38).
inline __m256 Exp256(__m256 x) {
  const __m256 kLog2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 kLn2Hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 kLn2Lo = _mm256_set1_ps(1.42860676533018705e-6f);
  const __m256 n =
      _mm256_round_ps(_mm256_mul_ps(x, kLog2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(n, kLn2Hi, x);
  r = _mm256_fnmadd_ps(n, kLn2Lo, r);
  __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  const __m256i exponent =
      _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
  __m256 result = _mm256_mul_ps(p, _mm256_castsi256_ps(exponent));
  result = _mm256_blendv_ps(result, _mm256_set1_ps(std::numeric_limits<float>::infinity()),
                            _mm256_cmp_ps(x, _mm256_set1_ps(88.72283935546875f), _CMP_GT_OQ));
  result = _mm256_blendv_ps(result, _mm256_setzero_ps(),
                            _mm256_cmp_ps(x, _mm256_set1_ps(-87.33654475021362f), _CMP_LT_OQ));
  return result;
}

float DotF32(const float* a, const float* b, int n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
  }
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
  }
  float sum = HorizontalSum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

void GemvF32(const float* w, const float* x, const float* bias, float* y, int m, int k,
             ThreadPool& pool) {
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      float acc = DotF32(row, x, k);
      if (bias != nullptr) {
        acc += bias[r];
      }
      y[r] = acc;
    }
  });
}

void GemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m, int k,
             ThreadPool& pool) {
  if (Avx2PackingPays(n, m)) {
    Avx2PackedGemmF32(x, w, bias, y, n, m, k, pool);
    return;
  }
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      const float b = bias != nullptr ? bias[r] : 0.0f;
      int i = 0;
      for (; i + 4 <= n; i += 4) {
        const float* x0 = x + static_cast<int64_t>(i) * k;
        const float* x1 = x0 + k;
        const float* x2 = x1 + k;
        const float* x3 = x2 + k;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= k; j += 8) {
          const __m256 wv = _mm256_loadu_ps(row + j);
          acc0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + j), acc0);
          acc1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + j), acc1);
          acc2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + j), acc2);
          acc3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + j), acc3);
        }
        float s0 = HorizontalSum(acc0);
        float s1 = HorizontalSum(acc1);
        float s2 = HorizontalSum(acc2);
        float s3 = HorizontalSum(acc3);
        for (; j < k; ++j) {
          const float wj = row[j];
          s0 += wj * x0[j];
          s1 += wj * x1[j];
          s2 += wj * x2[j];
          s3 += wj * x3[j];
        }
        y[static_cast<int64_t>(i) * m + r] = s0 + b;
        y[static_cast<int64_t>(i + 1) * m + r] = s1 + b;
        y[static_cast<int64_t>(i + 2) * m + r] = s2 + b;
        y[static_cast<int64_t>(i + 3) * m + r] = s3 + b;
      }
      for (; i < n; ++i) {
        y[static_cast<int64_t>(i) * m + r] = DotF32(row, x + static_cast<int64_t>(i) * k, k) + b;
      }
    }
  });
}

void RmsNorm(const float* x, const float* w, float* y, int n, float eps) {
  if (n < 1) {
    throw Error("rmsnorm: n must be >= 1, got " + std::to_string(n));
  }
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  __m256d acc2 = _mm256_setzero_pd();
  __m256d acc3 = _mm256_setzero_pd();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256 v0 = _mm256_loadu_ps(x + i);
    const __m256 v1 = _mm256_loadu_ps(x + i + 8);
    const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v0));
    const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v0, 1));
    const __m256d d2 = _mm256_cvtps_pd(_mm256_castps256_ps128(v1));
    const __m256d d3 = _mm256_cvtps_pd(_mm256_extractf128_ps(v1, 1));
    acc0 = _mm256_fmadd_pd(d0, d0, acc0);
    acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    acc2 = _mm256_fmadd_pd(d2, d2, acc2);
    acc3 = _mm256_fmadd_pd(d3, d3, acc3);
  }
  double sum_squares =
      HorizontalSumDouble(_mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3)));
  for (; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float scale = static_cast<float>(1.0 / std::sqrt(sum_squares / n + eps));
  const __m256 scale_v = _mm256_set1_ps(scale);
  i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 xv = _mm256_loadu_ps(x + i);
    const __m256 wv = _mm256_loadu_ps(w + i);
    _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(xv, scale_v), wv));
  }
  for (; i < n; ++i) {
    y[i] = x[i] * scale * w[i];
  }
}

void Rope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin) {
  (void)pos;
  const int half = head_dim / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* head = v + static_cast<int64_t>(h) * head_dim;
    int i = 0;
    for (; i + 8 <= half; i += 8) {
      const __m256 v0 = _mm256_loadu_ps(head + i);
      const __m256 v1 = _mm256_loadu_ps(head + i + half);
      const __m256 c = _mm256_loadu_ps(cos + i);
      const __m256 s = _mm256_loadu_ps(sin + i);
      const __m256 out0 = _mm256_fnmadd_ps(v1, s, _mm256_mul_ps(v0, c));
      const __m256 out1 = _mm256_fmadd_ps(v0, s, _mm256_mul_ps(v1, c));
      _mm256_storeu_ps(head + i, out0);
      _mm256_storeu_ps(head + i + half, out1);
    }
    for (; i < half; ++i) {
      const float v0 = head[i];
      const float v1 = head[i + half];
      head[i] = v0 * cos[i] - v1 * sin[i];
      head[i + half] = v1 * cos[i] + v0 * sin[i];
    }
  }
}

void Softmax(float* x, int n) {
  if (n < 1) {
    throw Error("softmax: n must be >= 1, got " + std::to_string(n));
  }
  int i = 0;
  __m256 max_v = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
  for (; i + 8 <= n; i += 8) {
    max_v = _mm256_max_ps(max_v, _mm256_loadu_ps(x + i));
  }
  float max_value = HorizontalMax(max_v);
  for (; i < n; ++i) {
    max_value = std::max(max_value, x[i]);
  }
  const __m256 max_broadcast = _mm256_set1_ps(max_value);
  __m256d sum0 = _mm256_setzero_pd();
  __m256d sum1 = _mm256_setzero_pd();
  i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 e = Exp256(_mm256_sub_ps(_mm256_loadu_ps(x + i), max_broadcast));
    _mm256_storeu_ps(x + i, e);
    sum0 = _mm256_add_pd(sum0, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
    sum1 = _mm256_add_pd(sum1, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
  }
  double sum = HorizontalSumDouble(_mm256_add_pd(sum0, sum1));
  for (; i < n; ++i) {
    x[i] = std::exp(x[i] - max_value);
    sum += static_cast<double>(x[i]);
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  const __m256 inv_sum_v = _mm256_set1_ps(inv_sum);
  i = 0;
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv_sum_v));
  }
  for (; i < n; ++i) {
    x[i] *= inv_sum;
  }
}

void SiluMul(const float* gate, const float* up, float* out, int n) {
  const __m256 one = _mm256_set1_ps(1.0f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 g = _mm256_loadu_ps(gate + i);
    const __m256 e = Exp256(_mm256_sub_ps(_mm256_setzero_ps(), g));
    const __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(s, _mm256_loadu_ps(up + i)));
  }
  for (; i < n; ++i) {
    out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
  }
}

float Dot(const float* a, const float* b, int n) {
  if (n < 0) {
    throw Error("dot: n must be >= 0, got " + std::to_string(n));
  }
  return DotF32(a, b, n);
}

void Axpy(float a, const float* x, float* y, int n) {
  if (n < 0) {
    throw Error("axpy: n must be >= 0, got " + std::to_string(n));
  }
  const __m256 a_v = _mm256_set1_ps(a);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 xv = _mm256_loadu_ps(x + i);
    const __m256 yv = _mm256_loadu_ps(y + i);
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(a_v, xv, yv));
  }
  for (; i < n; ++i) {
    y[i] += a * x[i];
  }
}

// Widens 8 int8 weights to 8 f32 lanes.
inline __m256 Load8Q8(const int8_t* q) {
  const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q));
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
}

float DotQ8F32(const int8_t* q, const float* x, int n) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    acc0 = _mm256_fmadd_ps(Load8Q8(q + i), _mm256_loadu_ps(x + i), acc0);
    acc1 = _mm256_fmadd_ps(Load8Q8(q + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
    acc2 = _mm256_fmadd_ps(Load8Q8(q + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
    acc3 = _mm256_fmadd_ps(Load8Q8(q + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
  }
  for (; i + 8 <= n; i += 8) {
    acc0 = _mm256_fmadd_ps(Load8Q8(q + i), _mm256_loadu_ps(x + i), acc0);
  }
  float sum = HorizontalSum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
  for (; i < n; ++i) {
    sum += static_cast<float>(q[i]) * x[i];
  }
  return sum;
}

void GemvQ8(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool) {
  if (w.group != 0) {
    throw Error("avx2 gemv_q8: group != 0 is not supported (Phase 2), got group=" +
                std::to_string(w.group));
  }
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float acc = DotQ8F32(w.q + r * w.cols, x, w.cols) * w.scale[r];
      y[r] = bias != nullptr ? acc + bias[r] : acc;
    }
  });
}

void GemmQ8(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
            ThreadPool& pool) {
  if (w.group != 0) {
    throw Error("avx2 gemm_q8: group != 0 is not supported (Phase 2), got group=" +
                std::to_string(w.group));
  }
  pool.parallel_for(0, w.rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int8_t* row = w.q + r * w.cols;
      const float scale = w.scale[r];
      const float b = bias != nullptr ? bias[r] : 0.0f;
      int i = 0;
      for (; i + 4 <= n; i += 4) {
        const float* x0 = x + static_cast<int64_t>(i) * w.cols;
        const float* x1 = x0 + w.cols;
        const float* x2 = x1 + w.cols;
        const float* x3 = x2 + w.cols;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= w.cols; j += 8) {
          const __m256 qv = Load8Q8(row + j);
          acc0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x0 + j), acc0);
          acc1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x1 + j), acc1);
          acc2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x2 + j), acc2);
          acc3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(x3 + j), acc3);
        }
        float s0 = HorizontalSum(acc0);
        float s1 = HorizontalSum(acc1);
        float s2 = HorizontalSum(acc2);
        float s3 = HorizontalSum(acc3);
        for (; j < w.cols; ++j) {
          const float qj = static_cast<float>(row[j]);
          s0 += qj * x0[j];
          s1 += qj * x1[j];
          s2 += qj * x2[j];
          s3 += qj * x3[j];
        }
        y[static_cast<int64_t>(i) * w.rows + r] = s0 * scale + b;
        y[static_cast<int64_t>(i + 1) * w.rows + r] = s1 * scale + b;
        y[static_cast<int64_t>(i + 2) * w.rows + r] = s2 * scale + b;
        y[static_cast<int64_t>(i + 3) * w.rows + r] = s3 * scale + b;
      }
      for (; i < n; ++i) {
        const float dot = DotQ8F32(row, x + static_cast<int64_t>(i) * w.cols, w.cols);
        y[static_cast<int64_t>(i) * w.rows + r] = dot * scale + b;
      }
    }
  });
}

}  // namespace

const KernelTable& avx2_kernels() {
  static const KernelTable table{
      .name = "avx2",
      .gemv_f32 = GemvF32,
      .gemm_f32 = GemmF32,
      .gemv_q8 = GemvQ8,
      .gemm_q8 = GemmQ8,
      .rmsnorm = RmsNorm,
      .rope = Rope,
      .softmax = Softmax,
      .silu_mul = SiluMul,
      .dot = Dot,
      .axpy = Axpy,
      .quantize_act_q8 = Avx2QuantizeActQ8,
      .gemv_q8_dot = Avx2GemvQ8Dot,
      .gemm_q8_dot = Avx2GemmQ8Dot,
      .gemv_q8g = Avx2GemvQ8G,
      .gemm_q8g = Avx2GemmQ8G,
      .gemv_bf16 = Avx2GemvBF16,
      .gemm_bf16 = Avx2GemmBF16,
      .gemv_q4 = Avx2GemvQ4,
      .gemm_q4 = Avx2GemmQ4,
      .rmsnorm_quant_q8 = Avx2RmsNormQuantQ8,
  };
  return table;
}

}  // namespace uinfer
