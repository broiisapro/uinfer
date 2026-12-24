#pragma once

#include <algorithm>
#include <cstdint>

#include <immintrin.h>

#include <uinfer/threadpool.h>

// Helpers shared by the AVX2 kernels for weight formats other than f32.

namespace uinfer::avx2 {

inline constexpr int64_t kRowGrain = 16;

// Tokens handled together by the matrix-matrix kernels. Six tokens with two
// f32 accumulators each, plus two weight vectors and a scale, use 15 of the 16
// vector registers; twelve independent sums also hide the latency of the
// fused multiply-add on every AVX2 core.
inline constexpr int kTokenBlock = 6;

inline float HorizontalSum(__m256 v) {
  const __m128 low = _mm256_castps256_ps128(v);
  const __m128 high = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(low, high);
  sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
  sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
  return _mm_cvtss_f32(sum);
}

// Calls fn(r) for every output row, split across the pool by rows only.
template <class RowFn>
void ForEachRow(int rows, ThreadPool& pool, const RowFn& fn) {
  pool.parallel_for(0, rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      fn(r);
    }
  });
}

// Calls fn.operator()<T>(r, i) so that every output row r meets every token in
// [0, n) exactly once, as part of the block of T tokens that starts at i.
//
// Rows are taken 16 at a time and all tokens pass over them before the next 16:
// the weights of those rows stay in cache between token blocks, and the block's
// activations stay in cache between rows. T is kTokenBlock except for the last
// n % kTokenBlock tokens. `fn` must compute an output element the same way for
// every T, so that a result depends neither on n nor on the thread count.
template <class BlockFn>
void ForEachTokenBlock(int rows, int n, ThreadPool& pool, const BlockFn& fn) {
  static_assert(kTokenBlock == 6, "the switch below lists the possible remainders");
  pool.parallel_for(0, rows, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t first = begin; first < end; first += kRowGrain) {
      const int64_t last = std::min(first + kRowGrain, end);
      int i = 0;
      for (; n - i >= kTokenBlock; i += kTokenBlock) {
        for (int64_t r = first; r < last; ++r) {
          fn.template operator()<kTokenBlock>(r, i);
        }
      }
      for (int64_t r = first; r < last; ++r) {
        switch (n - i) {
          case 5:
            fn.template operator()<5>(r, i);
            break;
          case 4:
            fn.template operator()<4>(r, i);
            break;
          case 3:
            fn.template operator()<3>(r, i);
            break;
          case 2:
            fn.template operator()<2>(r, i);
            break;
          case 1:
            fn.template operator()<1>(r, i);
            break;
          default:
            break;
        }
      }
    }
  });
}

}  // namespace uinfer::avx2
