#include "neon_kernels.h"
#include "../backends.h"

namespace uinfer {

const KernelTable& neon_kernels() {
  // All f32 entries are filled; the q8 entries were added in issue #30. Never
  // alias ref entries here.
  static const KernelTable table{
      .name = "neon",
      .gemv_f32 = NeonGemvF32,
      .gemm_f32 = NeonGemmF32,
      .gemv_q8 = NeonGemvQ8,
      .gemm_q8 = NeonGemmQ8,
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
