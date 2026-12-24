#include <uinfer/error.h>

#include <cstdint>
#include <string>

#include <immintrin.h>

#include "avx2_quant.h"
#include "avx2_simd.h"

// Exact int8 dot products.
//
// _mm256_maddubs_epi16 multiplies unsigned by signed bytes and adds neighbouring
// products into 16 bits with saturation. The signed product w * x is rewritten
// as |w| * (x with the sign of w), which has the same value. Neither step nor
// the pair sum can go wrong, because codes are in [-127, 127]:
//   - |w| is at most 127 and negating x stays within [-127, 127]. Only -128 has
//     no negation in 8 bits, and it never occurs;
//   - a pair sum is at most 2 * 127 * 127 = 32258 in magnitude, below 32767, so
//     the saturation never acts.
// There is no room for a second pair sum in 16 bits, so every one is widened to
// int32 at once by _mm256_madd_epi16 with ones.
//
// The int32 accumulators cannot wrap either. Each one, and each partial sum
// while they are added up, is a sum of w * x over some of the columns, so its
// magnitude is at most cols * 127 * 127, and that fits in int32 for
// cols <= 133144, which the entry points check. The order of the additions
// therefore does not matter and the result is the exact sum.

namespace uinfer {
namespace {

constexpr int kMaxCols = 133144;
static_assert(int64_t{kMaxCols} * 127 * 127 <= INT32_MAX);
static_assert((int64_t{kMaxCols} + 1) * 127 * 127 > INT32_MAX);

inline __m256i Load32(const int8_t* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

inline __m256i Load16Widened(const int8_t* p) {
  return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

// Eight int32 sums of four products each; `w_abs` is |w|.
inline __m256i DotGroupsOf4(__m256i w, __m256i w_abs, __m256i x) {
  const __m256i pairs = _mm256_maddubs_epi16(w_abs, _mm256_sign_epi8(x, w));
  return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

inline int32_t HorizontalSum(__m256i v) {
  __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  sum = _mm_add_epi32(sum, _mm_unpackhi_epi64(sum, sum));
  sum = _mm_add_epi32(sum, _mm_shuffle_epi32(sum, 1));
  return _mm_cvtsi128_si32(sum);
}

int32_t DotQ8(const int8_t* w, const int8_t* x, int n) {
  __m256i acc0 = _mm256_setzero_si256();
  __m256i acc1 = _mm256_setzero_si256();
  __m256i acc2 = _mm256_setzero_si256();
  __m256i acc3 = _mm256_setzero_si256();
  int j = 0;
  for (; n - j >= 128; j += 128) {
    const __m256i w0 = Load32(w + j);
    const __m256i w1 = Load32(w + j + 32);
    const __m256i w2 = Load32(w + j + 64);
    const __m256i w3 = Load32(w + j + 96);
    acc0 = _mm256_add_epi32(acc0, DotGroupsOf4(w0, _mm256_abs_epi8(w0), Load32(x + j)));
    acc1 = _mm256_add_epi32(acc1, DotGroupsOf4(w1, _mm256_abs_epi8(w1), Load32(x + j + 32)));
    acc2 = _mm256_add_epi32(acc2, DotGroupsOf4(w2, _mm256_abs_epi8(w2), Load32(x + j + 64)));
    acc3 = _mm256_add_epi32(acc3, DotGroupsOf4(w3, _mm256_abs_epi8(w3), Load32(x + j + 96)));
  }
  for (; n - j >= 32; j += 32) {
    const __m256i w0 = Load32(w + j);
    acc0 = _mm256_add_epi32(acc0, DotGroupsOf4(w0, _mm256_abs_epi8(w0), Load32(x + j)));
  }
  if (n - j >= 16) {
    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(Load16Widened(w + j), Load16Widened(x + j)));
    j += 16;
  }
  int32_t sum =
      HorizontalSum(_mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3)));
  for (; j < n; ++j) {
    sum += static_cast<int32_t>(w[j]) * static_cast<int32_t>(x[j]);
  }
  return sum;
}

// sums[t] = the dot product of `w` with token t, for T tokens stored one after
// the other. The weights are loaded once for all of them.
template <int T>
inline void DotQ8Tokens(const int8_t* w, const int8_t* x, int n, int32_t* sums) {
  const int8_t* xt[T];
  __m256i acc[T];
  for (int t = 0; t < T; ++t) {
    xt[t] = x + static_cast<int64_t>(t) * n;
    acc[t] = _mm256_setzero_si256();
  }
  int j = 0;
  for (; n - j >= 32; j += 32) {
    const __m256i wv = Load32(w + j);
    const __m256i w_abs = _mm256_abs_epi8(wv);
    for (int t = 0; t < T; ++t) {
      acc[t] = _mm256_add_epi32(acc[t], DotGroupsOf4(wv, w_abs, Load32(xt[t] + j)));
    }
  }
  if (n - j >= 16) {
    const __m256i wv = Load16Widened(w + j);
    for (int t = 0; t < T; ++t) {
      acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(wv, Load16Widened(xt[t] + j)));
    }
    j += 16;
  }
  for (int t = 0; t < T; ++t) {
    int32_t sum = HorizontalSum(acc[t]);
    for (int k = j; k < n; ++k) {
      sum += static_cast<int32_t>(w[k]) * static_cast<int32_t>(xt[t][k]);
    }
    sums[t] = sum;
  }
}

void CheckMatrix(const char* kernel, const QMatrix8& w) {
  if (w.group != 0) {
    throw Error(std::string(kernel) + ": group must be 0, got " + std::to_string(w.group));
  }
  if (w.cols > kMaxCols) {
    throw Error(std::string(kernel) + ": cols must be <= " + std::to_string(kMaxCols) + ", got " +
                std::to_string(w.cols));
  }
}

}  // namespace

void Avx2GemvQ8Dot(const QMatrix8& w, const int8_t* xq, float x_scale, const float* bias, float* y,
                   ThreadPool& pool) {
  CheckMatrix("gemv_q8_dot", w);
  avx2::ForEachRow(w.rows, pool, [&](int64_t r) {
    const float sum = static_cast<float>(DotQ8(w.q + r * w.cols, xq, w.cols));
    const float value = w.scale[r] * x_scale * sum;
    y[r] = bias != nullptr ? value + bias[r] : value;
  });
}

void Avx2GemmQ8Dot(const int8_t* xq, const float* x_scales, const QMatrix8& w, const float* bias,
                   float* y, int n, ThreadPool& pool) {
  CheckMatrix("gemm_q8_dot", w);
  avx2::ForEachTokenBlock(w.rows, n, pool, [&]<int T>(int64_t r, int i) {
    int32_t sums[T];
    DotQ8Tokens<T>(w.q + r * w.cols, xq + static_cast<int64_t>(i) * w.cols, w.cols, sums);
    for (int t = 0; t < T; ++t) {
      const float value = w.scale[r] * x_scales[i + t] * static_cast<float>(sums[t]);
      y[static_cast<int64_t>(i + t) * w.rows + r] = bias != nullptr ? value + bias[r] : value;
    }
  });
}

}  // namespace uinfer
