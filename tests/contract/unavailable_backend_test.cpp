#include <uinfer/kernels.h>

#include "../../src/kernels/backends.h"

#include <gtest/gtest.h>

namespace {

bool HasAllF32Entries(const uinfer::KernelTable& table) {
  return table.gemv_f32 != nullptr && table.gemm_f32 != nullptr && table.rmsnorm != nullptr &&
         table.rope != nullptr && table.softmax != nullptr && table.silu_mul != nullptr &&
         table.dot != nullptr && table.axpy != nullptr;
}

}  // namespace

TEST(Contract, KernelsForUnavailableIsNull) {
  // A backend that is not compiled in is always unavailable.
#if !UINFER_HAVE_NEON
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Neon), nullptr);
#endif
#if !UINFER_HAVE_ACCELERATE
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Accelerate), nullptr);
#endif
#if !UINFER_HAVE_AVX2
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Avx2), nullptr);
#endif
#if !UINFER_HAVE_SME
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Sme), nullptr);
#endif

  // A compiled-in backend whose f32 entries are incomplete reports nullptr;
  // a complete one is returned exactly, never aliasing another table.
#if UINFER_HAVE_NEON
  EXPECT_STREQ(uinfer::neon_kernels().name, "neon");
  if (HasAllF32Entries(uinfer::neon_kernels())) {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Neon), &uinfer::neon_kernels());
  } else {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Neon), nullptr);
  }
#endif

#if UINFER_HAVE_ACCELERATE
  EXPECT_STREQ(uinfer::accelerate_kernels().name, "accelerate");
  if (HasAllF32Entries(uinfer::accelerate_kernels())) {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Accelerate), &uinfer::accelerate_kernels());
  } else {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Accelerate), nullptr);
  }
#endif

#if UINFER_HAVE_AVX2
  EXPECT_STREQ(uinfer::avx2_kernels().name, "avx2");
  if (!HasAllF32Entries(uinfer::avx2_kernels())) {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Avx2), nullptr);
  } else if (uinfer::kernels_for(uinfer::Backend::Avx2) != nullptr) {
    // Complete and CPU-supported; must be the real table, not an alias.
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Avx2), &uinfer::avx2_kernels());
  }
#endif

#if UINFER_HAVE_SME
  EXPECT_STREQ(uinfer::sme_kernels().name, "sme");
  if (!HasAllF32Entries(uinfer::sme_kernels())) {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Sme), nullptr);
  } else if (uinfer::kernels_for(uinfer::Backend::Sme) != nullptr) {
    EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Sme), &uinfer::sme_kernels());
  }
#endif

  // No hardware/vendor backend ever aliases the ref table, available or not.
  for (const uinfer::Backend backend : {uinfer::Backend::Neon, uinfer::Backend::Accelerate,
                                        uinfer::Backend::Avx2, uinfer::Backend::Sme}) {
    EXPECT_NE(uinfer::kernels_for(backend), uinfer::kernels_for(uinfer::Backend::Ref));
  }
}
