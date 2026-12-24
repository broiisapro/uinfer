#pragma once

#include <uinfer/threadpool.h>

namespace uinfer {

// Internal: the packed f32 GEMM behind the AVX2 table's gemm_f32. Nothing
// outside src/kernels/avx2 includes this header.

/// Whether Avx2PackedGemmF32 is expected to beat the unpacked loop for `n`
/// tokens and `m` output rows. The two round differently, so the answer depends
/// on the shape only and never on the size of the thread pool.
bool Avx2PackingPays(int n, int m);

/// Y[N,M] = X[N,K] W[M,K]^T + bias[M], same arguments as KernelTable::gemm_f32.
/// Correct for every shape; call it where Avx2PackingPays().
void Avx2PackedGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m,
                       int k, ThreadPool& pool);

}  // namespace uinfer
