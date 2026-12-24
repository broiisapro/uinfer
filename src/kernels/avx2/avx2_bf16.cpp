#include <bit>
#include <cstdint>

#include <immintrin.h>

#include "avx2_quant.h"
#include "avx2_simd.h"

namespace uinfer {
namespace {

// A bf16 pattern is the upper half of an f32, so widening is a shift and exact.
inline float Widen(uint16_t bits) {
  return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

inline __m256 Load8BF16(const uint16_t* w) {
  const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

// Eight independent sums in the main loop: two fused multiply-adds per cycle
// with a latency of four cycles need that many.
float DotBF16(const uint16_t* w, const float* x, int n) {
  constexpr int kSums = 8;
  __m256 acc[kSums];
  for (__m256& a : acc) {
    a = _mm256_setzero_ps();
  }
  int j = 0;
  for (; n - j >= 8 * kSums; j += 8 * kSums) {
    for (int s = 0; s < kSums; ++s) {
      acc[s] = _mm256_fmadd_ps(Load8BF16(w + j + 8 * s), _mm256_loadu_ps(x + j + 8 * s), acc[s]);
    }
  }
  for (int s = 0; n - j >= 8; j += 8, ++s) {
    acc[s] = _mm256_fmadd_ps(Load8BF16(w + j), _mm256_loadu_ps(x + j), acc[s]);
  }
  for (int width = kSums / 2; width > 0; width /= 2) {
    for (int s = 0; s < width; ++s) {
      acc[s] = _mm256_add_ps(acc[s], acc[s + width]);
    }
  }
  float sum = avx2::HorizontalSum(acc[0]);
  for (; j < n; ++j) {
    sum += Widen(w[j]) * x[j];
  }
  return sum;
}

// sums[t] = the dot product of `w` with token t, for T tokens stored one after
// the other. Every token has the same two sums and the same tail for every T.
template <int T>
inline void DotBF16Tokens(const uint16_t* w, const float* x, int n, float* sums) {
  const float* xt[T];
  __m256 acc0[T];
  __m256 acc1[T];
  for (int t = 0; t < T; ++t) {
    xt[t] = x + static_cast<int64_t>(t) * n;
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }
  int j = 0;
  for (; n - j >= 16; j += 16) {
    const __m256 w0 = Load8BF16(w + j);
    const __m256 w1 = Load8BF16(w + j + 8);
    for (int t = 0; t < T; ++t) {
      acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt[t] + j), acc0[t]);
      acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt[t] + j + 8), acc1[t]);
    }
  }
  if (n - j >= 8) {
    const __m256 w0 = Load8BF16(w + j);
    for (int t = 0; t < T; ++t) {
      acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt[t] + j), acc0[t]);
    }
    j += 8;
  }
  for (int t = 0; t < T; ++t) {
    float sum = avx2::HorizontalSum(_mm256_add_ps(acc0[t], acc1[t]));
    for (int k = j; k < n; ++k) {
      sum += Widen(w[k]) * xt[t][k];
    }
    sums[t] = sum;
  }
}

}  // namespace

void Avx2GemvBF16(const QMatrixBF16& w, const float* x, const float* bias, float* y,
                  ThreadPool& pool) {
  avx2::ForEachRow(w.rows, pool, [&](int64_t r) {
    const float acc = DotBF16(w.w + r * w.cols, x, w.cols);
    y[r] = bias != nullptr ? acc + bias[r] : acc;
  });
}

void Avx2GemmBF16(const float* x, const QMatrixBF16& w, const float* bias, float* y, int n,
                  ThreadPool& pool) {
  avx2::ForEachTokenBlock(w.rows, n, pool, [&]<int T>(int64_t r, int i) {
    float sums[T];
    DotBF16Tokens<T>(w.w + r * w.cols, x + static_cast<int64_t>(i) * w.cols, w.cols, sums);
    for (int t = 0; t < T; ++t) {
      y[static_cast<int64_t>(i + t) * w.rows + r] = bias != nullptr ? sums[t] + bias[r] : sums[t];
    }
  });
}

}  // namespace uinfer
