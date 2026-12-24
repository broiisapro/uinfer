#include <uinfer/error.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include <immintrin.h>

#include "avx2_quant.h"

namespace uinfer {
namespace {

inline __m256 Abs(__m256 v) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v); }

// The values to quantize, read straight from memory.
struct PlainValues {
  const float* x;

  __m256 Load8(int i) const { return _mm256_loadu_ps(x + i); }
  float At(int i) const { return x[i]; }
};

// The values rmsnorm would write, (x[i] * factor) * w[i], computed on demand.
struct NormalizedValues {
  const float* x;
  const float* w;
  float factor;

  __m256 Load8(int i) const {
    const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(factor));
    return _mm256_mul_ps(scaled, _mm256_loadu_ps(w + i));
  }
  float At(int i) const { return x[i] * factor * w[i]; }
};

template <class Values>
float MaxAbs(const Values& values, int n) {
  __m256 max0 = _mm256_setzero_ps();
  __m256 max1 = _mm256_setzero_ps();
  __m256 max2 = _mm256_setzero_ps();
  __m256 max3 = _mm256_setzero_ps();
  int i = 0;
  for (; n - i >= 32; i += 32) {
    max0 = _mm256_max_ps(max0, Abs(values.Load8(i)));
    max1 = _mm256_max_ps(max1, Abs(values.Load8(i + 8)));
    max2 = _mm256_max_ps(max2, Abs(values.Load8(i + 16)));
    max3 = _mm256_max_ps(max3, Abs(values.Load8(i + 24)));
  }
  for (; n - i >= 8; i += 8) {
    max0 = _mm256_max_ps(max0, Abs(values.Load8(i)));
  }
  max0 = _mm256_max_ps(_mm256_max_ps(max0, max1), _mm256_max_ps(max2, max3));
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(max0), _mm256_extractf128_ps(max0, 1));
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_movehdup_ps(m));
  float result = _mm_cvtss_f32(m);
  for (; i < n; ++i) {
    result = std::max(result, std::fabs(values.At(i)));
  }
  return result;
}

// Rounds to the nearest integer with ties away from zero, like std::round.
//
// The hardware rounds ties to even (2.5 -> 2), and truncating v + 0.5 is wrong
// too: that sum is itself rounded, so 0.49999997f + 0.5f gives 1. Here nothing
// is rounded before the decision. `whole` is v truncated, and v - whole is
// exact in f32, because it is a multiple of the last place of v and smaller
// than v (or equal to it when whole is 0). Comparing that exact fraction with
// one half says whether to step one further from zero. A compare gives -1
// where it holds, so subtracting it adds 1.
//
// |v| must be below 2^31; the quotients passed here are below 191 (see
// QuantizeValues).
inline __m256i RoundHalfAwayFromZero(__m256 v) {
  const __m256i whole = _mm256_cvttps_epi32(v);
  const __m256 fraction = _mm256_sub_ps(v, _mm256_cvtepi32_ps(whole));
  const __m256 up = _mm256_cmp_ps(fraction, _mm256_set1_ps(0.5f), _CMP_GE_OQ);
  const __m256 down = _mm256_cmp_ps(fraction, _mm256_set1_ps(-0.5f), _CMP_LE_OQ);
  return _mm256_add_epi32(_mm256_sub_epi32(whole, _mm256_castps_si256(up)),
                          _mm256_castps_si256(down));
}

// quantize_act_q8 for any source of values; n >= 0.
template <class Values>
void QuantizeValues(const Values& values, int n, int8_t* q, float* scale) {
  const float s = MaxAbs(values, n) / 127.0f;
  *scale = s;
  if (s == 0.0f) {
    std::fill_n(q, n, static_cast<int8_t>(0));
    return;
  }
  const __m256 divisor = _mm256_set1_ps(s);
  const __m256i lowest = _mm256_set1_epi8(-127);
  // Restores the order after the two packs, which work on 128-bit halves.
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  int i = 0;
  // A quotient is 127 give or take rounding when s is a normal number. A
  // subnormal s can be too small by up to a third (the smallest one stands for
  // everything from 0.5 to 1.5 of itself), which leaves quotients below 191.
  // They fit in 16 bits, so only the pack to 8 bits saturates; it gives
  // [-128, 127] and the maximum with -127 finishes the clamp.
  for (; n - i >= 32; i += 32) {
    const __m256i a = RoundHalfAwayFromZero(_mm256_div_ps(values.Load8(i), divisor));
    const __m256i b = RoundHalfAwayFromZero(_mm256_div_ps(values.Load8(i + 8), divisor));
    const __m256i c = RoundHalfAwayFromZero(_mm256_div_ps(values.Load8(i + 16), divisor));
    const __m256i d = RoundHalfAwayFromZero(_mm256_div_ps(values.Load8(i + 24), divisor));
    const __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
    const __m256i codes = _mm256_max_epi8(_mm256_permutevar8x32_epi32(packed, order), lowest);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + i), codes);
  }
  for (; i < n; ++i) {
    q[i] = static_cast<int8_t>(std::clamp(std::round(values.At(i) / s), -127.0f, 127.0f));
  }
}

double SumSquares(const float* x, int n) {
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  __m256d acc2 = _mm256_setzero_pd();
  __m256d acc3 = _mm256_setzero_pd();
  int i = 0;
  for (; n - i >= 16; i += 16) {
    const __m256d d0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
    const __m256d d1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
    const __m256d d2 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8));
    const __m256d d3 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12));
    acc0 = _mm256_fmadd_pd(d0, d0, acc0);
    acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    acc2 = _mm256_fmadd_pd(d2, d2, acc2);
    acc3 = _mm256_fmadd_pd(d3, d3, acc3);
  }
  acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
  __m128d half = _mm_add_pd(_mm256_castpd256_pd128(acc0), _mm256_extractf128_pd(acc0, 1));
  half = _mm_add_sd(half, _mm_unpackhi_pd(half, half));
  double sum = _mm_cvtsd_f64(half);
  for (; i < n; ++i) {
    sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  return sum;
}

}  // namespace

void Avx2QuantizeActQ8(const float* x, int n, int8_t* q, float* scale) {
  if (n < 0) {
    throw Error("quantize_act_q8: n must be >= 0, got " + std::to_string(n));
  }
  QuantizeValues(PlainValues{x}, n, q, scale);
}

// The normalized values are computed twice, once for their maximum and once for
// the codes, instead of being stored. Taking the maximum of |x * w| together
// with the sum of squares would save a loop, but that product can overflow or
// underflow where the normalized value does not.
void Avx2RmsNormQuantQ8(const float* x, const float* w, float eps, int n, int8_t* q, float* scale) {
  if (n < 1) {
    throw Error("rmsnorm_quant_q8: n must be >= 1, got " + std::to_string(n));
  }
  const double sum_squares = SumSquares(x, n);
  if (sum_squares == 0.0) {
    // All zero (no square of a nonzero f32 underflows in f64). Handled here so
    // that eps == 0 does not turn into a division by zero.
    *scale = 0.0f;
    std::fill_n(q, n, static_cast<int8_t>(0));
    return;
  }
  const float factor = static_cast<float>(1.0 / std::sqrt(sum_squares / n + eps));
  QuantizeValues(NormalizedValues{x, w, factor}, n, q, scale);
}

}  // namespace uinfer
