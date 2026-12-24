#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include <uinfer/threadpool.h>

namespace uinfer {

// Blocking and packing around the instructions that add up several neighbouring
// products at once: SDOT, SMMLA and BFMMLA. Internal to src/kernels/neon.
//
// A tile is 8 tokens x 8 weight rows, 16 accumulators of four sums. Both sides
// are packed as [unit][lane][terms of one unit], and what is missing (rows past
// the end, the last partial unit) is zero, which adds nothing to a sum.
constexpr int kBlockTokens = 8;
constexpr int kBlockRows = 8;

template <class X, class W, class Packed, class Sum>
struct BlockGemm {
  int unit;        // terms of one row that stay together
  int token_step;  // the tokens of a tile are padded to a multiple of this
  void (*pack_x)(const X* src, int64_t stride, int count, int lanes, int depth, Packed* out);
  void (*pack_w)(const W* src, int64_t stride, int count, int lanes, int depth, Packed* out);
  // sums[tokens][8] += packed tokens x packed rows; indexed by padded tokens.
  void (*tiles[kBlockTokens + 1])(const Packed* x, const Packed* w, int units, Sum* sums);
};

// Interleaves `count` rows (stride `stride`) for a tile of `lanes` rows.
template <int Unit, class T>
void PackUnits(const T* src, int64_t stride, int count, int lanes, int depth, T* out) {
  const int whole = depth / Unit * Unit;
  if (count < lanes || whole < depth) {
    const int units = (depth + Unit - 1) / Unit;
    std::memset(out, 0, static_cast<size_t>(units) * static_cast<size_t>(lanes) * Unit * sizeof(T));
  }
  for (int i = 0; i < count; ++i) {
    const T* row = src + i * stride;
    T* dst = out + static_cast<int64_t>(i) * Unit;
    for (int j = 0; j < whole; j += Unit) {
      std::memcpy(dst, row + j, Unit * sizeof(T));
      dst += static_cast<int64_t>(lanes) * Unit;
    }
    if (whole < depth) {
      std::memcpy(dst, row + whole, static_cast<size_t>(depth - whole) * sizeof(T));
    }
  }
}

// y[n][rows] = finish(sum of x[i] * w[r], i, r). Sums are cut into blocks of
// terms at fixed columns, so neither the tile nor the thread that computes an
// element changes it. Work is split over the weight rows.
template <class X, class W, class Packed, class Sum, class FinishFn>
void RunBlockGemm(const BlockGemm<X, W, Packed, Sum>& gemm, const X* x, const W* w, int rows,
                  int cols, int n, float* y, FinishFn finish, ThreadPool& pool) {
  // Terms per block, a multiple of every unit: a packed panel takes 16 KiB.
  constexpr int kDepth = 16384 / (kBlockRows * static_cast<int>(sizeof(Packed)));
  constexpr int kTokenBlock = 128;
  constexpr int64_t kRowGrain = 16;
  pool.parallel_for(0, rows, kRowGrain, [&](int64_t begin, int64_t end) {
    const size_t depth_max = (static_cast<size_t>(std::min(cols, kDepth)) + 7) / 8 * 8;
    const size_t tokens_max = static_cast<size_t>(std::min(n, kTokenBlock)) + 1;
    const size_t row_count =
        static_cast<size_t>((end - begin + kBlockRows - 1) / kBlockRows) * kBlockRows;
    const std::unique_ptr<Packed[]> packed_x(new Packed[depth_max * tokens_max]);
    const std::unique_ptr<Sum[]> sums(new Sum[row_count * tokens_max]);
    alignas(64) Packed packed_w[kBlockRows * kDepth];
    const int64_t tile_stride = static_cast<int64_t>(tokens_max);

    for (int block = 0; block < n; block += kTokenBlock) {
      const int tokens = std::min(n - block, kTokenBlock);
      const X* block_x = x + static_cast<int64_t>(block) * cols;
      std::fill_n(sums.get(), row_count * tokens_max, Sum{});
      const auto padded = [&](int i) {
        const int count = std::min(tokens - i, kBlockTokens);
        return (count + gemm.token_step - 1) / gemm.token_step * gemm.token_step;
      };
      for (int j = 0; j < cols; j += kDepth) {
        const int depth = std::min(cols - j, kDepth);
        const int units = (depth + gemm.unit - 1) / gemm.unit;
        const int64_t token_size = static_cast<int64_t>(units) * gemm.unit;
        for (int i = 0; i < tokens; i += kBlockTokens) {
          gemm.pack_x(block_x + static_cast<int64_t>(i) * cols + j, cols,
                      std::min(tokens - i, kBlockTokens), padded(i), depth,
                      packed_x.get() + i * token_size);
        }
        for (int64_t r = begin; r < end; r += kBlockRows) {
          gemm.pack_w(w + r * cols + j, cols,
                      static_cast<int>(std::min<int64_t>(end - r, kBlockRows)), kBlockRows, depth,
                      packed_w);
          Sum* panel = sums.get() + (r - begin) * tile_stride;
          for (int i = 0; i < tokens; i += kBlockTokens) {
            gemm.tiles[padded(i)](packed_x.get() + i * token_size, packed_w, units,
                                  panel + static_cast<int64_t>(i) * kBlockRows);
          }
        }
      }
      for (int64_t r = begin; r < end; ++r) {
        const int64_t lane = (r - begin) % kBlockRows;
        const Sum* column = sums.get() + (r - begin - lane) * tile_stride + lane;
        for (int i = 0; i < tokens; ++i) {
          y[static_cast<int64_t>(block + i) * rows + r] =
              finish(column[static_cast<int64_t>(i) * kBlockRows], block + i, r);
        }
      }
    }
  });
}

}  // namespace uinfer
