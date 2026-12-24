#pragma once

// The plain f32 GEMM loops, copied here from before the backends got packed and
// tiled versions, so that one run of uinfer_micro_bench measures old and new
// under the same conditions. Measured only, never used by the library, and not
// to be kept in step with it.

#include <uinfer/threadpool.h>

namespace uinfer::bench {

#if UINFER_HAVE_NEON
/// Same arguments as KernelTable::gemm_f32. One weight row at a time against
/// blocks of four tokens.
void NeonBaselineGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m,
                         int k, ThreadPool& pool);
#endif

#if UINFER_HAVE_AVX2
/// Same arguments as KernelTable::gemm_f32. One weight row at a time against
/// blocks of four tokens. Needs AVX2 and FMA at run time.
void Avx2BaselineGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m,
                         int k, ThreadPool& pool);
#endif

}  // namespace uinfer::bench
