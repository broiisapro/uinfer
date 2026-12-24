#pragma once

#include <algorithm>
#include <cstdint>

#include <uinfer/kernels.h>

namespace uinfer {

// Internal NEON entry points. neon_kernels.cpp fills the table; the
// implementations live in neon_f32.cpp and neon_gemm.cpp (f32), neon_q8.cpp and
// neon_split_gemm.cpp (int8), neon_q8_dot.cpp (int8 activations), neon_q8g.cpp
// (grouped int8), neon_q4.cpp (int4) and neon_bf16.cpp. Only this folder and the
// tests of its code paths include this header.

// Rows per chunk for an int8 or int4 product, given the multiplications of one
// row (columns times tokens): a multiple of 16 that makes at least 131072 of them.
// Waking the workers takes longer than the product of a smaller matrix, such as the
// key and value projections of a 0.5B model.
inline int64_t NeonGemvRowGrain(int64_t cols) {
  constexpr int64_t kMinWeights = 131072;
  const int64_t rows = kMinWeights / std::max<int64_t>(cols, 1);
  return std::max<int64_t>((rows + 15) / 16 * 16, 16);
}

void NeonGemvF32(const float* w, const float* x, const float* bias, float* y, int m, int k,
                 ThreadPool& pool);
void NeonGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m, int k,
                 ThreadPool& pool);
// The two GEMMs NeonGemmF32 chooses between: row dots for a few tokens, packed
// register tiles for more. Both accept any shape, so they can be compared.
void NeonGemmF32RowDot(const float* x, const float* w, const float* bias, float* y, int n, int m,
                       int k, ThreadPool& pool);
void NeonGemmF32Tiled(const float* x, const float* w, const float* bias, float* y, int n, int m,
                      int k, ThreadPool& pool);
// The tiled GEMM for weights that are not f32: `widen` writes `count` weights of
// one row, starting at column `col`, as f32. `col` is a multiple of 512 and
// `count` is at most 512, so a call never splits a quantization group.
void NeonGemmWidened(const float* x, const float* bias, float* y, int n, int m, int k,
                     FunctionRef<void(int64_t row, int col, int count, float* out)> widen,
                     ThreadPool& pool);
void NeonGemvQ8(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool);
void NeonGemmQ8(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                ThreadPool& pool);
// Instructions of the integer kernels, to name one in tests.
enum class NeonInt8Isa { Base, DotProd, I8mm };

// The implementations NeonGemmQ8 chooses between, for tests and benchmarks.
// Split needs SDOT, at most 8192 columns and 32 tokens. It returns false without
// writing otherwise, and gives every token the bits of NeonGemvQ8. Widen reads
// the weights as f32, for four tokens at a time. Tiled goes through the f32 tiles.
bool NeonGemmQ8Split(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                     ThreadPool& pool);
bool NeonGemmQ8SplitIsa(NeonInt8Isa isa, const float* x, const QMatrix8& w, const float* bias,
                        float* y, int n, ThreadPool& pool);
void NeonGemmQ8Widen(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                     ThreadPool& pool);
void NeonGemmQ8Tiled(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                     ThreadPool& pool);
void NeonGemvQ8g(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool);
void NeonGemmQ8g(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                 ThreadPool& pool);
void NeonGemvQ4(const QMatrix4& w, const float* x, const float* bias, float* y, ThreadPool& pool);
void NeonGemmQ4(const float* x, const QMatrix4& w, const float* bias, float* y, int n,
                ThreadPool& pool);

// Integer dot products. The best implementation this CPU has is chosen once.
void NeonQuantizeActQ8(const float* x, int n, int8_t* q, float* scale);
void NeonRmsNormQuantQ8(const float* x, const float* w, float eps, int n, int8_t* q, float* scale);
void NeonGemvQ8Dot(const QMatrix8& w, const int8_t* xq, float x_scale, const float* bias, float* y,
                   ThreadPool& pool);
void NeonGemmQ8Dot(const int8_t* xq, const float* x_scales, const QMatrix8& w, const float* bias,
                   float* y, int n, ThreadPool& pool);
// The same two kernels with the instruction set named, to test every path on
// one machine. Base needs plain Armv8.0. Asking for an instruction the CPU does
// not have is an illegal instruction.
void NeonGemvQ8DotIsa(NeonInt8Isa isa, const QMatrix8& w, const int8_t* xq, float x_scale,
                      const float* bias, float* y, ThreadPool& pool);
void NeonGemmQ8DotIsa(NeonInt8Isa isa, const int8_t* xq, const float* x_scales, const QMatrix8& w,
                      const float* bias, float* y, int n, ThreadPool& pool);
void NeonGemvBf16(const QMatrixBF16& w, const float* x, const float* bias, float* y,
                  ThreadPool& pool);
void NeonGemmBf16(const float* x, const QMatrixBF16& w, const float* bias, float* y, int n,
                  ThreadPool& pool);
// As above: Widen runs on every arm64 CPU, Bf16 needs the BF16 extension.
enum class NeonBf16Isa { Widen, Bf16 };
void NeonGemvBf16Isa(NeonBf16Isa isa, const QMatrixBF16& w, const float* x, const float* bias,
                     float* y, ThreadPool& pool);
void NeonGemmBf16Isa(NeonBf16Isa isa, const float* x, const QMatrixBF16& w, const float* bias,
                     float* y, int n, ThreadPool& pool);
void NeonRmsNorm(const float* x, const float* w, float* y, int n, float eps);
void NeonRope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin);
void NeonSoftmax(float* x, int n);
void NeonSiluMul(const float* gate, const float* up, float* out, int n);
float NeonDot(const float* a, const float* b, int n);
void NeonAxpy(float a, const float* x, float* y, int n);

}  // namespace uinfer
