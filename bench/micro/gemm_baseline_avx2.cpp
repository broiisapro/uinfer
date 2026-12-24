#include "gemm_baseline.h"

#if UINFER_HAVE_AVX2

#include <cstdint>

#include <immintrin.h>

// Compiled with the AVX2 flags of the kernel library, see CMakeLists.txt.

namespace uinfer::bench {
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

}  // namespace

void Avx2BaselineGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m,
                         int k, ThreadPool& pool) {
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

}  // namespace uinfer::bench

#endif  // UINFER_HAVE_AVX2
