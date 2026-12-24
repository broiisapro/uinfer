#if UINFER_HAVE_SME
#include <uinfer/cpu_info.h>
#endif

#include <optional>
#include <string_view>

#include "backends.h"

#if UINFER_HAVE_AVX2
#include <cpuid.h>
#endif

namespace uinfer {
namespace {

// The f32 path needs all of these; the entries for other weight formats are
// filled in backend by backend and do not gate availability.
bool HasAllF32Entries(const KernelTable& table) {
  return table.gemv_f32 != nullptr && table.gemm_f32 != nullptr && table.rmsnorm != nullptr &&
         table.rope != nullptr && table.softmax != nullptr && table.silu_mul != nullptr &&
         table.dot != nullptr && table.axpy != nullptr;
}

#if UINFER_HAVE_AVX2
bool CpuHasAvx2AndFma() {
  unsigned int eax = 0;
  unsigned int ebx = 0;
  unsigned int ecx = 0;
  unsigned int edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
    return false;
  }
  constexpr unsigned int kFmaBit = 1u << 12;
  if ((ecx & kFmaBit) == 0) {
    return false;
  }
  if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
    return false;
  }
  constexpr unsigned int kAvx2Bit = 1u << 5;
  return (ebx & kAvx2Bit) != 0;
}
#endif

}  // namespace

const KernelTable* kernels_for(Backend backend) {
  switch (backend) {
    case Backend::Ref:
      return &ref_kernels();
    case Backend::Neon:
#if UINFER_HAVE_NEON
      return HasAllF32Entries(neon_kernels()) ? &neon_kernels() : nullptr;
#else
      return nullptr;
#endif
    case Backend::Accelerate:
#if UINFER_HAVE_ACCELERATE
      return HasAllF32Entries(accelerate_kernels()) ? &accelerate_kernels() : nullptr;
#else
      return nullptr;
#endif
    case Backend::Avx2:
#if UINFER_HAVE_AVX2
      if (!CpuHasAvx2AndFma()) {
        return nullptr;
      }
      return HasAllF32Entries(avx2_kernels()) ? &avx2_kernels() : nullptr;
#else
      return nullptr;
#endif
    case Backend::Sme:
#if UINFER_HAVE_SME
      if (!CpuInfo::get().sme) {
        return nullptr;
      }
      return HasAllF32Entries(sme_kernels()) ? &sme_kernels() : nullptr;
#else
      return nullptr;
#endif
    case Backend::Metal:
      // The graphics backend runs whole forward passes, not single kernels.
      return nullptr;
    case Backend::Auto:
      return kernels_for(resolve_auto());
  }
  return nullptr;
}

const char* backend_name(Backend backend) {
  switch (backend) {
    case Backend::Ref:
      return "ref";
    case Backend::Neon:
      return "neon";
    case Backend::Accelerate:
      return "accelerate";
    case Backend::Avx2:
      return "avx2";
    case Backend::Sme:
      return "sme";
    case Backend::Metal:
      return "metal";
    case Backend::Auto:
      return "auto";
  }
  return "unknown";
}

std::optional<Backend> parse_backend(std::string_view name) {
  if (name == "ref") {
    return Backend::Ref;
  }
  if (name == "neon") {
    return Backend::Neon;
  }
  if (name == "accelerate") {
    return Backend::Accelerate;
  }
  if (name == "avx2") {
    return Backend::Avx2;
  }
  if (name == "sme") {
    return Backend::Sme;
  }
  if (name == "metal") {
    return Backend::Metal;
  }
  if (name == "auto") {
    return Backend::Auto;
  }
  return std::nullopt;
}

Backend resolve_auto() {
  if (kernels_for(Backend::Neon) != nullptr) {
    return Backend::Neon;
  }
  if (kernels_for(Backend::Avx2) != nullptr) {
    return Backend::Avx2;
  }
  return Backend::Ref;
}

}  // namespace uinfer
