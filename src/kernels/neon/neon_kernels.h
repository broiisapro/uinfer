#pragma once

#include <uinfer/kernels.h>

namespace uinfer {

// Internal NEON entry points. neon_kernels.cpp fills the table; the
// implementations live in neon_f32.cpp (and neon_q8.cpp once q8 lands). Nothing
// outside src/kernels/neon includes this header.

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
enum class NeonInt8Isa { Base, DotProd, I8mm };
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
