#include "../backends.h"

namespace uinfer {

const KernelTable& neon_kernels() {
  // Null entries until the NEON workstream fills this table; kernels_for()
  // reports the backend as unavailable until every f32 entry is set. Never
  // alias ref entries here.
  static const KernelTable table{
      .name = "neon",
      .gemv_f32 = nullptr,
      .gemm_f32 = nullptr,
      .gemv_q8 = nullptr,
      .gemm_q8 = nullptr,
      .rmsnorm = nullptr,
      .rope = nullptr,
      .softmax = nullptr,
      .silu_mul = nullptr,
      .dot = nullptr,
      .axpy = nullptr,
  };
  return table;
}

}  // namespace uinfer
