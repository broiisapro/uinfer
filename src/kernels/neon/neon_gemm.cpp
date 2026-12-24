#include "neon_kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#include <arm_neon.h>

namespace uinfer {
namespace {

// Tiled f32 GEMM: Y[N,M] = X[N,K] W[M,K]^T + bias. Weights in another format
// are widened to f32 one packed panel at a time and use the same tiles.
//
// The register tile is 8 tokens x 12 weight rows. Its 24 accumulators plus
// three weight vectors and two token vectors use 29 of the 32 vector
// registers, and 24 independent sums keep four FMA pipes busy at a latency of
// up to six cycles. Tiles shorter than 8 tokens use the same code with fewer
// token rows; tiles narrower than 12 weight rows are padded with zeros and
// only the real columns are copied out.
//
// Every output element is one chain of fused multiply-adds in increasing k,
// starting at zero, with the bias added last. Where a tile, a block or a
// thread's share begins therefore never changes a result.
constexpr int kTokens = 8;
constexpr int kRows = 12;
// Terms per block: a 12-row panel of 24 KiB and an 8-token panel of 16 KiB fit
// in the 64 KiB L1 data cache of the smallest supported cores together.
constexpr int kDepth = 512;
// Tokens per block: the packed tokens (kTokenBlock x kDepth) take 256 KiB of L2.
constexpr int kTokenBlock = 128;

constexpr int64_t kRowGrain = 16;
// Token panels of up to 16 KiB per chunk of packing. Fewer are not worth waking a thread.
constexpr int64_t kPackGrain = 4;

// Packs `tokens` rows of X (stride `k`) into out[depth][tokens].
void PackTokens(const float* x, int64_t k, int tokens, int depth, float* out) {
  if (tokens == kTokens) {
    int j = 0;
    for (; j + 4 <= depth; j += 4) {
      for (int half = 0; half < 2; ++half) {
        const float* rows = x + half * 4 * k + j;
        const float32x4x2_t a = vtrnq_f32(vld1q_f32(rows), vld1q_f32(rows + k));
        const float32x4x2_t b = vtrnq_f32(vld1q_f32(rows + 2 * k), vld1q_f32(rows + 3 * k));
        float* dst = out + static_cast<int64_t>(j) * kTokens + half * 4;
        vst1q_f32(dst, vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])));
        vst1q_f32(dst + 8, vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])));
        vst1q_f32(dst + 16, vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])));
        vst1q_f32(dst + 24, vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])));
      }
    }
    for (; j < depth; ++j) {
      for (int i = 0; i < kTokens; ++i) {
        out[static_cast<int64_t>(j) * kTokens + i] = x[i * k + j];
      }
    }
    return;
  }
  for (int j = 0; j < depth; ++j) {
    for (int i = 0; i < tokens; ++i) {
      out[static_cast<int64_t>(j) * tokens + i] = x[i * k + j];
    }
  }
}

// Packs `rows` <= 12 weight rows (stride `k`) into out[depth][12], zero padded.
void PackRows(const float* w, int64_t k, int rows, int depth, float* out) {
  if (rows < kRows) {
    std::memset(out, 0, static_cast<size_t>(depth) * kRows * sizeof(float));
    for (int j = 0; j < depth; ++j) {
      for (int r = 0; r < rows; ++r) {
        out[static_cast<int64_t>(j) * kRows + r] = w[r * k + j];
      }
    }
    return;
  }
  int j = 0;
  for (; j + 4 <= depth; j += 4) {
    for (int third = 0; third < 3; ++third) {
      const float* src = w + third * 4 * k + j;
      const float32x4x2_t a = vtrnq_f32(vld1q_f32(src), vld1q_f32(src + k));
      const float32x4x2_t b = vtrnq_f32(vld1q_f32(src + 2 * k), vld1q_f32(src + 3 * k));
      float* dst = out + static_cast<int64_t>(j) * kRows + third * 4;
      vst1q_f32(dst, vcombine_f32(vget_low_f32(a.val[0]), vget_low_f32(b.val[0])));
      vst1q_f32(dst + kRows, vcombine_f32(vget_low_f32(a.val[1]), vget_low_f32(b.val[1])));
      vst1q_f32(dst + 2 * kRows, vcombine_f32(vget_high_f32(a.val[0]), vget_high_f32(b.val[0])));
      vst1q_f32(dst + 3 * kRows, vcombine_f32(vget_high_f32(a.val[1]), vget_high_f32(b.val[1])));
    }
  }
  for (; j < depth; ++j) {
    for (int r = 0; r < kRows; ++r) {
      out[static_cast<int64_t>(j) * kRows + r] = w[r * k + j];
    }
  }
}

template <int Lane>
inline void AccumulateToken(float32x4_t (&acc)[3], const float32x4_t (&w)[3], float32x4_t x) {
  acc[0] = vfmaq_laneq_f32(acc[0], w[0], x, Lane);
  acc[1] = vfmaq_laneq_f32(acc[1], w[1], x, Lane);
  acc[2] = vfmaq_laneq_f32(acc[2], w[2], x, Lane);
}

// c[8][12] += sum over depth of x[8] * w[12]; `stride` separates token rows.
void Tile8x12(const float* x, const float* w, int depth, float* c, int64_t stride) {
  float32x4_t acc[kTokens][3];
  for (int i = 0; i < kTokens; ++i) {
    for (int v = 0; v < 3; ++v) {
      acc[i][v] = vld1q_f32(c + i * stride + v * 4);
    }
  }
  for (int j = 0; j < depth; ++j) {
    const float32x4_t wv[3] = {vld1q_f32(w), vld1q_f32(w + 4), vld1q_f32(w + 8)};
    const float32x4_t x0 = vld1q_f32(x);
    const float32x4_t x1 = vld1q_f32(x + 4);
    AccumulateToken<0>(acc[0], wv, x0);
    AccumulateToken<1>(acc[1], wv, x0);
    AccumulateToken<2>(acc[2], wv, x0);
    AccumulateToken<3>(acc[3], wv, x0);
    AccumulateToken<0>(acc[4], wv, x1);
    AccumulateToken<1>(acc[5], wv, x1);
    AccumulateToken<2>(acc[6], wv, x1);
    AccumulateToken<3>(acc[7], wv, x1);
    x += kTokens;
    w += kRows;
  }
  for (int i = 0; i < kTokens; ++i) {
    for (int v = 0; v < 3; ++v) {
      vst1q_f32(c + i * stride + v * 4, acc[i][v]);
    }
  }
}

// The same tile for the 1 to 7 tokens left at the end of a block.
template <int Tokens>
void TileNx12(const float* x, const float* w, int depth, float* c, int64_t stride) {
  float32x4_t acc[Tokens][3];
  for (int i = 0; i < Tokens; ++i) {
    for (int v = 0; v < 3; ++v) {
      acc[i][v] = vld1q_f32(c + i * stride + v * 4);
    }
  }
  for (int j = 0; j < depth; ++j) {
    const float32x4_t wv[3] = {vld1q_f32(w), vld1q_f32(w + 4), vld1q_f32(w + 8)};
    for (int i = 0; i < Tokens; ++i) {
      const float32x4_t xv = vld1q_dup_f32(x + i);
      acc[i][0] = vfmaq_f32(acc[i][0], wv[0], xv);
      acc[i][1] = vfmaq_f32(acc[i][1], wv[1], xv);
      acc[i][2] = vfmaq_f32(acc[i][2], wv[2], xv);
    }
    x += Tokens;
    w += kRows;
  }
  for (int i = 0; i < Tokens; ++i) {
    for (int v = 0; v < 3; ++v) {
      vst1q_f32(c + i * stride + v * 4, acc[i][v]);
    }
  }
}

using TileFn = void (*)(const float* x, const float* w, int depth, float* c, int64_t stride);

// Indexed by the number of tokens in the tile.
constexpr TileFn kTiles[kTokens + 1] = {nullptr,     TileNx12<1>, TileNx12<2>,
                                        TileNx12<3>, TileNx12<4>, TileNx12<5>,
                                        TileNx12<6>, TileNx12<7>, Tile8x12};

// Packs weight rows [row, row + rows) and terms [col, col + depth) for a tile.
using PackPanelFn = FunctionRef<void(int64_t row, int rows, int col, int depth, float* out)>;

// The weight rows [begin, end) for all n tokens. `shared_x` holds the tokens packed
// by PackBlock, for n <= kTokenBlock; if it is null, they are packed here.
void GemmRows(const float* x, const float* bias, float* y, int n, int m, int k, int64_t begin,
              int64_t end, const float* shared_x, PackPanelFn pack_panel) {
  const int depth_max = std::min(k, kDepth);
  const int tokens_max = shared_x == nullptr ? std::min(n, kTokenBlock) : 0;
  const std::unique_ptr<float[]> packed(
      new float[static_cast<size_t>(depth_max) * static_cast<size_t>(tokens_max + kRows)]);
  float* const packed_w = packed.get();
  float* const own_x = packed_w + static_cast<int64_t>(depth_max) * kRows;

  for (int i = 0; i < n; ++i) {
    float* out = y + static_cast<int64_t>(i) * m;
    std::fill(out + begin, out + end, 0.0f);
  }
  for (int block = 0; block < n; block += kTokenBlock) {
    const int block_tokens = std::min(n - block, kTokenBlock);
    const float* block_x = x + static_cast<int64_t>(block) * k;
    float* block_y = y + static_cast<int64_t>(block) * m;
    for (int j = 0; j < k; j += kDepth) {
      const int depth = std::min(k - j, kDepth);
      const float* packed_x = own_x;
      if (shared_x != nullptr) {
        packed_x = shared_x + static_cast<int64_t>(j) * block_tokens;
      } else {
        for (int i = 0; i < block_tokens; i += kTokens) {
          PackTokens(block_x + static_cast<int64_t>(i) * k + j, k,
                     std::min(block_tokens - i, kTokens), depth,
                     own_x + static_cast<int64_t>(i) * depth);
        }
      }
      for (int64_t r = begin; r < end; r += kRows) {
        const int rows = static_cast<int>(std::min<int64_t>(end - r, kRows));
        pack_panel(r, rows, j, depth, packed_w);
        for (int i = 0; i < block_tokens; i += kTokens) {
          const int tokens = std::min(block_tokens - i, kTokens);
          const TileFn tile = kTiles[tokens];
          const float* tile_x = packed_x + static_cast<int64_t>(i) * depth;
          float* tile_y = block_y + static_cast<int64_t>(i) * m + r;
          if (rows == kRows) {
            tile(tile_x, packed_w, depth, tile_y, m);
            continue;
          }
          float edge[kTokens * kRows] = {};
          for (int t = 0; t < tokens; ++t) {
            std::copy_n(tile_y + static_cast<int64_t>(t) * m, rows, edge + t * kRows);
          }
          tile(tile_x, packed_w, depth, edge, kRows);
          for (int t = 0; t < tokens; ++t) {
            std::copy_n(edge + t * kRows, rows, tile_y + static_cast<int64_t>(t) * m);
          }
        }
      }
    }
  }
  if (bias != nullptr) {
    for (int i = 0; i < n; ++i) {
      float* out = y + static_cast<int64_t>(i) * m;
      for (int64_t r = begin; r < end; ++r) {
        out[r] += bias[r];
      }
    }
  }
}

// Packs one block of tokens: depth block after depth block, each as its panels of
// up to 8 tokens.
void PackBlock(const float* x, int tokens, int k, float* out, ThreadPool& pool) {
  const int64_t panels = (tokens + kTokens - 1) / kTokens;
  const int64_t depth_blocks = (static_cast<int64_t>(k) + kDepth - 1) / kDepth;
  pool.parallel_for(0, depth_blocks * panels, kPackGrain, [&](int64_t begin, int64_t end) {
    for (int64_t p = begin; p < end; ++p) {
      const int j = static_cast<int>(p / panels) * kDepth;
      const int i = static_cast<int>(p % panels) * kTokens;
      const int depth = std::min(k - j, kDepth);
      PackTokens(x + static_cast<int64_t>(i) * k + j, k, std::min(tokens - i, kTokens), depth,
                 out + static_cast<int64_t>(j) * tokens + static_cast<int64_t>(i) * depth);
    }
  });
}

void TiledGemm(const float* x, const float* bias, float* y, int n, int m, int k,
               PackPanelFn pack_panel, ThreadPool& pool) {
  if (pool.schedule() == Schedule::Static) {
    // One chunk per thread: packing in each costs less than another parallel step.
    pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
      GemmRows(x, bias, y, n, m, k, begin, end, nullptr, pack_panel);
    });
    return;
  }
  // Several small chunks per thread: pack each block of tokens once for all of them.
  const std::unique_ptr<float[]> packed(
      new float[static_cast<size_t>(k) * static_cast<size_t>(std::min(n, kTokenBlock))]);
  for (int block = 0; block < n; block += kTokenBlock) {
    const int tokens = std::min(n - block, kTokenBlock);
    const float* block_x = x + static_cast<int64_t>(block) * k;
    float* block_y = y + static_cast<int64_t>(block) * m;
    PackBlock(block_x, tokens, k, packed.get(), pool);
    pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
      GemmRows(block_x, bias, block_y, tokens, m, k, begin, end, packed.get(), pack_panel);
    });
  }
}

}  // namespace

void NeonGemmF32Tiled(const float* x, const float* w, const float* bias, float* y, int n, int m,
                      int k, ThreadPool& pool) {
  TiledGemm(
      x, bias, y, n, m, k,
      [&](int64_t row, int rows, int col, int depth, float* out) {
        PackRows(w + row * k + col, k, rows, depth, out);
      },
      pool);
}

void NeonGemmWidened(const float* x, const float* bias, float* y, int n, int m, int k,
                     FunctionRef<void(int64_t row, int col, int count, float* out)> widen,
                     ThreadPool& pool) {
  TiledGemm(
      x, bias, y, n, m, k,
      [&](int64_t row, int rows, int col, int depth, float* out) {
        float wide[kRows * kDepth];
        for (int r = 0; r < rows; ++r) {
          widen(row + r, col, depth, wide + static_cast<int64_t>(r) * kDepth);
        }
        PackRows(wide, kDepth, rows, depth, out);
      },
      pool);
}

}  // namespace uinfer
