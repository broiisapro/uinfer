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
void NeonGemvQ8(const QMatrix8& w, const float* x, const float* bias, float* y, ThreadPool& pool);
void NeonGemmQ8(const float* x, const QMatrix8& w, const float* bias, float* y, int n,
                ThreadPool& pool);
void NeonRmsNorm(const float* x, const float* w, float* y, int n, float eps);
void NeonRope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin);
void NeonSoftmax(float* x, int n);
void NeonSiluMul(const float* gate, const float* up, float* out, int n);
float NeonDot(const float* a, const float* b, int n);
void NeonAxpy(float a, const float* x, float* y, int n);

}  // namespace uinfer
