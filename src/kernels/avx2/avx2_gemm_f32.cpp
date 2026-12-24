#include "avx2_gemm_f32.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <immintrin.h>

// Packed, cache-blocked GEMM for prompt processing.
//
// The tokens are what gets packed and vectorized: X is copied once into panels
// that hold 16 tokens side by side, and the micro-kernel multiplies a whole
// panel by one broadcast weight at a time. W is read in place, because every
// weight is used only N times: transposing it would cost a noticeable part of
// the work, while the cost of packing X is spread over all M rows.
//
// Every output element is one chain of fused multiply-adds over k = 0..K-1, the
// order of the reference. Blocking over k only saves and restores the running
// sum, and which panel or tile an element falls into changes nothing about its
// chain. The result is therefore the same bits for any split of the rows.
//
// Loop order, outermost first, and what each level keeps close:
//   token block    at most kMaxBlockTokens, which bounds the packed copy of X
//   row chunk      one ThreadPool chunk
//   row block      kRowBlock rows; one depth block of them (48 KiB) stays in L2
//   depth block    kDepthBlock columns
//   panel          one depth block of a panel (16 KiB) stays in L1 ...
//   row tile       ... while the tiles of the row block pass by (6 KiB each)

namespace uinfer {
namespace {

constexpr int64_t kRowGrain = 16;
constexpr int kWidth = 8;  // f32 elements in one ymm register.

// The micro-kernel updates 6 rows x 16 tokens (2 registers of tokens). That
// takes 12 running sums, 2 registers for the packed tokens and 1 for the
// broadcast weight: 15 of the 16 ymm registers. Two FMA units with a latency of
// 4 or 5 cycles need 8 to 10 independent sums to stay busy, so 12 are enough,
// and 6 x 16 needs only 8 loads for its 12 multiply-adds. 4 x 24 has as many
// sums but needs all 16 registers, and compilers then spill a running sum in
// every iteration.
constexpr int kTileRows = 6;
constexpr int kPanelVectors = 2;

constexpr int64_t kDepthBlock = 256;
constexpr int64_t kRowBlock = 48;
constexpr int kMaxBlockVectors = 24;
constexpr int64_t kMaxBlockTokens = int64_t{kMaxBlockVectors} * kWidth;

static_assert(kRowBlock % kTileRows == 0 && kRowBlock % kRowGrain == 0);
static_assert(kMaxBlockVectors % kPanelVectors == 0);

// Rows of the next tile when `rest` rows are left. 7 and 8 become 4 + 3 and
// 4 + 4: a tile of 1 or 2 rows has too few running sums to fill the FMA units.
int TileRows(int rest) { return rest == 7 || rest == 8 ? 4 : std::min(rest, kTileRows); }

// Memory for the packed tokens. It belongs to the calling thread and keeps its
// size between calls, so a forward pass allocates only the first time a shape
// needs more than any before it. It never exceeds kMaxBlockTokens * K floats
// (3.6 MiB for the widest weight matrix of Qwen2.5-0.5B).
float* PackBuffer(size_t count) {
  constexpr size_t kAlignment = 64;
  constexpr size_t kSlack = kAlignment / sizeof(float);
  thread_local std::vector<float> storage;
  if (storage.size() < count + kSlack) {
    storage = std::vector<float>();  // Release the old block before asking for the new one.
    storage.resize(count + kSlack);
  }
  void* pointer = storage.data();
  size_t space = storage.size() * sizeof(float);
  return static_cast<float*>(std::align(kAlignment, count * sizeof(float), pointer, space));
}

// Transposes an 8x8 block: `in[t]` holds 8 columns of token t, and column c of
// all 8 tokens is written to `out + c * stride`.
inline void StoreTransposed8x8(const __m256 in[kWidth], float* out, int64_t stride) {
  const __m256 a0 = _mm256_unpacklo_ps(in[0], in[1]);
  const __m256 a1 = _mm256_unpackhi_ps(in[0], in[1]);
  const __m256 a2 = _mm256_unpacklo_ps(in[2], in[3]);
  const __m256 a3 = _mm256_unpackhi_ps(in[2], in[3]);
  const __m256 a4 = _mm256_unpacklo_ps(in[4], in[5]);
  const __m256 a5 = _mm256_unpackhi_ps(in[4], in[5]);
  const __m256 a6 = _mm256_unpacklo_ps(in[6], in[7]);
  const __m256 a7 = _mm256_unpackhi_ps(in[6], in[7]);
  const __m256 b0 = _mm256_shuffle_ps(a0, a2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 b1 = _mm256_shuffle_ps(a0, a2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 b2 = _mm256_shuffle_ps(a1, a3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 b3 = _mm256_shuffle_ps(a1, a3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 b4 = _mm256_shuffle_ps(a4, a6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 b5 = _mm256_shuffle_ps(a4, a6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 b6 = _mm256_shuffle_ps(a5, a7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 b7 = _mm256_shuffle_ps(a5, a7, _MM_SHUFFLE(3, 2, 3, 2));
  _mm256_store_ps(out, _mm256_permute2f128_ps(b0, b4, 0x20));
  _mm256_store_ps(out + stride, _mm256_permute2f128_ps(b1, b5, 0x20));
  _mm256_store_ps(out + 2 * stride, _mm256_permute2f128_ps(b2, b6, 0x20));
  _mm256_store_ps(out + 3 * stride, _mm256_permute2f128_ps(b3, b7, 0x20));
  _mm256_store_ps(out + 4 * stride, _mm256_permute2f128_ps(b0, b4, 0x31));
  _mm256_store_ps(out + 5 * stride, _mm256_permute2f128_ps(b1, b5, 0x31));
  _mm256_store_ps(out + 6 * stride, _mm256_permute2f128_ps(b2, b6, 0x31));
  _mm256_store_ps(out + 7 * stride, _mm256_permute2f128_ps(b3, b7, 0x31));
}

// Packs `tokens` rows of X into one panel: for every column, the values of all
// tokens next to each other. Missing tokens of the last vector become zeros;
// their sums are computed and thrown away.
void PackPanel(const float* x, int tokens, int vectors, int64_t k, float* out) {
  const int64_t stride = int64_t{vectors} * kWidth;
  int64_t j = 0;
  for (; j + kWidth <= k; j += kWidth) {
    for (int v = 0; v < vectors; ++v) {
      __m256 rows[kWidth];
      for (int t = 0; t < kWidth; ++t) {
        const int token = v * kWidth + t;
        rows[t] = token < tokens ? _mm256_loadu_ps(x + token * k + j) : _mm256_setzero_ps();
      }
      StoreTransposed8x8(rows, out + j * stride + v * kWidth, stride);
    }
  }
  for (; j < k; ++j) {
    for (int token = 0; token < stride; ++token) {
      out[j * stride + token] = token < tokens ? x[token * k + j] : 0.0f;
    }
  }
}

// sums[r][t] += sum_j w[r][j] * panel[j][t] for `depth` columns, one fused
// multiply-add per column, in order. `sums` is [Rows, Vectors * kWidth].
template <int Rows, int Vectors>
void MicroKernel(const float* panel, const float* w, int64_t w_stride, int64_t depth, float* sums) {
  __m256 acc[Rows][Vectors];
  for (int r = 0; r < Rows; ++r) {
    for (int v = 0; v < Vectors; ++v) {
      acc[r][v] = _mm256_load_ps(sums + (r * Vectors + v) * kWidth);
    }
  }
  for (int64_t j = 0; j < depth; ++j) {
    __m256 tokens[Vectors];
    for (int v = 0; v < Vectors; ++v) {
      tokens[v] = _mm256_load_ps(panel + (j * Vectors + v) * kWidth);
    }
    for (int r = 0; r < Rows; ++r) {
      const __m256 weight = _mm256_broadcast_ss(w + r * w_stride + j);
      for (int v = 0; v < Vectors; ++v) {
        acc[r][v] = _mm256_fmadd_ps(weight, tokens[v], acc[r][v]);
      }
    }
  }
  for (int r = 0; r < Rows; ++r) {
    for (int v = 0; v < Vectors; ++v) {
      _mm256_store_ps(sums + (r * Vectors + v) * kWidth, acc[r][v]);
    }
  }
}

using MicroKernelFn = void (*)(const float*, const float*, int64_t, int64_t, float*);

// By [rows - 1][vectors - 1].
constexpr MicroKernelFn kMicroKernels[kTileRows][kPanelVectors] = {
    {MicroKernel<1, 1>, MicroKernel<1, 2>}, {MicroKernel<2, 1>, MicroKernel<2, 2>},
    {MicroKernel<3, 1>, MicroKernel<3, 2>}, {MicroKernel<4, 1>, MicroKernel<4, 2>},
    {MicroKernel<5, 1>, MicroKernel<5, 2>}, {MicroKernel<6, 1>, MicroKernel<6, 2>},
};

// Adds the bias and writes the finished sums of one panel to Y, where a token
// is a row: y[t * m + r] = sums[r][t] + bias[r]. `sums` is [rows, width].
void StoreSums(const float* sums, int64_t width, int rows, int tokens, const float* bias, float* y,
               int64_t m) {
  int t = 0;
  for (; t + 4 <= tokens; t += 4) {
    float* out = y + t * m;
    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const float* from = sums + r * width + t;
      const __m128 b = bias != nullptr ? _mm_loadu_ps(bias + r) : _mm_setzero_ps();
      __m128 s0 = _mm_load_ps(from);
      __m128 s1 = _mm_load_ps(from + width);
      __m128 s2 = _mm_load_ps(from + 2 * width);
      __m128 s3 = _mm_load_ps(from + 3 * width);
      _MM_TRANSPOSE4_PS(s0, s1, s2, s3);
      _mm_storeu_ps(out + r, _mm_add_ps(s0, b));
      _mm_storeu_ps(out + m + r, _mm_add_ps(s1, b));
      _mm_storeu_ps(out + 2 * m + r, _mm_add_ps(s2, b));
      _mm_storeu_ps(out + 3 * m + r, _mm_add_ps(s3, b));
    }
    for (; r < rows; ++r) {
      for (int i = 0; i < 4; ++i) {
        out[i * m + r] = sums[r * width + t + i] + (bias != nullptr ? bias[r] : 0.0f);
      }
    }
  }
  for (; t < tokens; ++t) {
    for (int r = 0; r < rows; ++r) {
      y[t * m + r] = sums[r * width + t] + (bias != nullptr ? bias[r] : 0.0f);
    }
  }
}

// Consecutive tokens; `packed` holds their panels one after the other.
struct TokenBlock {
  const float* packed;
  int tokens;
  int vectors;
};

// Computes output rows [begin, end) of W for one token block. `y` points at the
// first element of the block's first token.
void MultiplyRows(const TokenBlock& block, const float* w, const float* bias, float* y, int64_t m,
                  int64_t k, int64_t begin, int64_t end) {
  // Running sums of one row block, panel after panel, each panel [kRowBlock,
  // panel width]: 36 KiB, small enough for the stack of a worker thread.
  alignas(32) float sums[kRowBlock * kMaxBlockTokens];
  for (int64_t row = begin; row < end; row += kRowBlock) {
    const int rows = static_cast<int>(std::min(kRowBlock, end - row));
    std::fill_n(sums, kRowBlock * block.vectors * kWidth, 0.0f);

    for (int64_t j = 0; j < k; j += kDepthBlock) {
      const int64_t depth = std::min(kDepthBlock, k - j);
      for (int first = 0; first < block.vectors; first += kPanelVectors) {
        const int vectors = std::min(kPanelVectors, block.vectors - first);
        const int64_t width = int64_t{vectors} * kWidth;
        const float* panel = block.packed + first * kWidth * k + j * width;
        float* panel_sums = sums + first * kWidth * kRowBlock;
        for (int r = 0, tile = 0; r < rows; r += tile) {
          tile = TileRows(rows - r);
          kMicroKernels[tile - 1][vectors - 1](panel, w + (row + r) * k + j, k, depth,
                                               panel_sums + r * width);
        }
      }
    }

    for (int first = 0; first < block.vectors; first += kPanelVectors) {
      const int64_t width = int64_t{std::min(kPanelVectors, block.vectors - first)} * kWidth;
      const int first_token = first * kWidth;
      const int tokens = std::min(static_cast<int>(width), block.tokens - first_token);
      StoreSums(sums + first_token * kRowBlock, width, rows, tokens,
                bias != nullptr ? bias + row : nullptr, y + first_token * m + row, m);
    }
  }
}

}  // namespace

bool Avx2PackingPays(int n, int m) {
  // The unpacked loop keeps 4 running sums at a time, about one FMA per cycle;
  // a full tile has 12 and gets close to two. That needs at least one full
  // panel: with fewer tokens most of the gain goes into empty places of the
  // panel. With few output rows it goes into packing X instead.
  return n >= kPanelVectors * kWidth && m >= 128;
}

void Avx2PackedGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m,
                       int k, ThreadPool& pool) {
  // Token blocks of nearly equal size, so that a few tokens over the limit do
  // not cost another pass over W for almost no work.
  const int total_vectors = (n + kWidth - 1) / kWidth;
  const int blocks = (total_vectors + kMaxBlockVectors - 1) / kMaxBlockVectors;
  int first_token = 0;
  for (int b = 0; b < blocks; ++b) {
    TokenBlock block{};
    block.vectors = total_vectors / blocks + (b < total_vectors % blocks ? 1 : 0);
    block.tokens = std::min(block.vectors * kWidth, n - first_token);

    // Taken here, not inside the lambda: the buffer belongs to this thread.
    float* packed = PackBuffer(static_cast<size_t>(block.vectors) * kWidth * k);
    for (int first = 0; first < block.vectors; first += kPanelVectors) {
      const int vectors = std::min(kPanelVectors, block.vectors - first);
      const int panel_token = first * kWidth;
      PackPanel(x + static_cast<int64_t>(first_token + panel_token) * k,
                std::min(vectors * kWidth, block.tokens - panel_token), vectors, k,
                packed + static_cast<int64_t>(panel_token) * k);
    }
    block.packed = packed;

    float* block_y = y + static_cast<int64_t>(first_token) * m;
    pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
      MultiplyRows(block, w, bias, block_y, m, k, begin, end);
    });
    first_token += block.tokens;
  }
}

}  // namespace uinfer
