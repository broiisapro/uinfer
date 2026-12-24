#include "neon_kernels.h"
#include "../backends.h"

namespace uinfer {

const KernelTable& neon_kernels() {
  // Entries that are left out stay null. Never alias ref entries here.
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
      .quantize_act_q8 = NeonQuantizeActQ8,
      .gemv_q8_dot = NeonGemvQ8Dot,
      .gemm_q8_dot = NeonGemmQ8Dot,
      .gemv_q8g = NeonGemvQ8g,
      .gemm_q8g = NeonGemmQ8g,
      .gemv_bf16 = NeonGemvBf16,
      .gemm_bf16 = NeonGemmBf16,
      .gemv_q4 = NeonGemvQ4,
      .gemm_q4 = NeonGemmQ4,
      .rmsnorm_quant_q8 = NeonRmsNormQuantQ8,
  };
  return table;
}

}  // namespace uinfer
