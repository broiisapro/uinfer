#include "neon_kernels.h"
#include "../backends.h"

namespace uinfer {

const KernelTable& neon_kernels() {
  // The q8 entries are filled by a later issue; kernels_for() reports the
  // backend as unavailable until every f32 entry is set. Never alias ref
  // entries here.
  static const KernelTable table{
      .name = "neon",
      .gemv_f32 = NeonGemvF32,
      .gemm_f32 = NeonGemmF32,
      .gemv_q8 = nullptr,
      .gemm_q8 = nullptr,
      .rmsnorm = NeonRmsNorm,
      .rope = NeonRope,
      .softmax = NeonSoftmax,
      .silu_mul = NeonSiluMul,
      .dot = NeonDot,
      .axpy = NeonAxpy,
  };
  return table;
}

}  // namespace uinfer
