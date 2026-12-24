#pragma once

#include <cstdint>
#include <string>

#include <immintrin.h>

#include <uinfer/error.h>

#include "avx2_simd.h"

// Dot products for weight rows that carry one scale per group of columns. The
// storage format is a template parameter `Row` with two members:
//   __m256 Codes8(int j) const   the codes of columns j to j + 7 as f32,
//                                before scaling; j is a multiple of 8;
//   float Scale(int g) const     the scale of group g.
// `group` is 32, 64 or 128 and divides `cols`, so no row has a tail.

namespace uinfer::avx2 {

inline void CheckGroup(const char* kernel, int cols, int group) {
  if (group != 32 && group != 64 && group != 128) {
    throw Error(std::string(kernel) + ": group must be 32, 64 or 128, got " +
                std::to_string(group));
  }
  if (cols % group != 0) {
    throw Error(std::string(kernel) + ": cols must be a multiple of group " +
                std::to_string(group) + ", got " + std::to_string(cols));
  }
}

// One token. Each group is summed over its unscaled codes, in four independent
// sums, and scaled once at its end: four extra operations per group instead of
// one per vector.
template <class Row>
inline float GroupedDot(const Row& row, const float* x, int cols, int group) {
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  __m256 acc2 = _mm256_setzero_ps();
  __m256 acc3 = _mm256_setzero_ps();
  const int groups = cols / group;
  int j = 0;
  for (int g = 0; g < groups; ++g) {
    __m256 part0 = _mm256_setzero_ps();
    __m256 part1 = _mm256_setzero_ps();
    __m256 part2 = _mm256_setzero_ps();
    __m256 part3 = _mm256_setzero_ps();
    for (const int end = j + group; j < end; j += 32) {
      part0 = _mm256_fmadd_ps(row.Codes8(j), _mm256_loadu_ps(x + j), part0);
      part1 = _mm256_fmadd_ps(row.Codes8(j + 8), _mm256_loadu_ps(x + j + 8), part1);
      part2 = _mm256_fmadd_ps(row.Codes8(j + 16), _mm256_loadu_ps(x + j + 16), part2);
      part3 = _mm256_fmadd_ps(row.Codes8(j + 24), _mm256_loadu_ps(x + j + 24), part3);
    }
    const __m256 scale = _mm256_set1_ps(row.Scale(g));
    acc0 = _mm256_fmadd_ps(part0, scale, acc0);
    acc1 = _mm256_fmadd_ps(part1, scale, acc1);
    acc2 = _mm256_fmadd_ps(part2, scale, acc2);
    acc3 = _mm256_fmadd_ps(part3, scale, acc3);
  }
  return HorizontalSum(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
}

// sums[t] = the dot product with token t, for T tokens stored one after the
// other. Here the weights are scaled as they are loaded, because that work is
// shared by all tokens. Every token has the same two sums for every T.
template <int T, class Row>
inline void GroupedDotTokens(const Row& row, const float* x, int cols, int group, float* sums) {
  const float* xt[T];
  __m256 acc0[T];
  __m256 acc1[T];
  for (int t = 0; t < T; ++t) {
    xt[t] = x + static_cast<int64_t>(t) * cols;
    acc0[t] = _mm256_setzero_ps();
    acc1[t] = _mm256_setzero_ps();
  }
  const int groups = cols / group;
  int j = 0;
  for (int g = 0; g < groups; ++g) {
    const __m256 scale = _mm256_set1_ps(row.Scale(g));
    for (const int end = j + group; j < end; j += 16) {
      const __m256 w0 = _mm256_mul_ps(row.Codes8(j), scale);
      const __m256 w1 = _mm256_mul_ps(row.Codes8(j + 8), scale);
      for (int t = 0; t < T; ++t) {
        acc0[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xt[t] + j), acc0[t]);
        acc1[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xt[t] + j + 8), acc1[t]);
      }
    }
  }
  for (int t = 0; t < T; ++t) {
    sums[t] = HorizontalSum(_mm256_add_ps(acc0[t], acc1[t]));
  }
}

// y[rows] = W * x + bias; row_at(r) returns the Row of output row r.
template <class RowAt>
void GroupedGemv(const RowAt& row_at, int rows, int cols, int group, const float* x,
                 const float* bias, float* y, ThreadPool& pool) {
  ForEachRow(rows, pool, [&](int64_t r) {
    const float acc = GroupedDot(row_at(r), x, cols, group);
    y[r] = bias != nullptr ? acc + bias[r] : acc;
  });
}

// Y[n, rows] = X[n, cols] * W^T + bias.
template <class RowAt>
void GroupedGemm(const RowAt& row_at, int rows, int cols, int group, const float* x,
                 const float* bias, float* y, int n, ThreadPool& pool) {
  ForEachTokenBlock(rows, n, pool, [&]<int T>(int64_t r, int i) {
    float sums[T];
    GroupedDotTokens<T>(row_at(r), x + static_cast<int64_t>(i) * cols, cols, group, sums);
    for (int t = 0; t < T; ++t) {
      y[static_cast<int64_t>(i + t) * rows + r] = bias != nullptr ? sums[t] + bias[r] : sums[t];
    }
  });
}

}  // namespace uinfer::avx2
