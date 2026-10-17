#include "../backends.h"

namespace uinfer {

const KernelTable& accelerate_kernels() {
  // Null entries until the Accelerate workstream fills this table; kernels_for()
  // reports the backend as unavailable until every f32 entry is set. The q8
  // entries stay null forever (accelerate has no int8 path).
  static const KernelTable table{
      .name = "accelerate",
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
