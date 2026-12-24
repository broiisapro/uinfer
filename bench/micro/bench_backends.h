#pragma once

// Backend discovery shared by the kernel microbenchmarks.
//
// The list comes from the internal backend tables in src/kernels/backends.h
// rather than from a hardcoded set, so a backend added there is picked up by
// the benchmarks as soon as its sources are compiled. Individual entries may
// still be null while a backend is incomplete; every benchmark checks the one
// entry it needs and skips when it is absent.

#include <vector>

#include <uinfer/kernels.h>

#include "../../src/kernels/backends.h"
#include "gemm_baseline.h"

namespace uinfer::bench {

struct BenchBackend {
  const char* name;
  const KernelTable* table;
  /// The plain loop to compare this backend's gemm_f32 with, or nullptr.
  decltype(KernelTable::gemm_f32) gemm_f32_baseline = nullptr;
};

inline std::vector<BenchBackend> CompiledBackends() {
  std::vector<BenchBackend> backends;
  backends.push_back({"ref", &ref_kernels()});
#if UINFER_HAVE_NEON
  backends.push_back({"neon", &neon_kernels(), NeonBaselineGemmF32});
#endif
#if UINFER_HAVE_ACCELERATE
  backends.push_back({"accelerate", &accelerate_kernels()});
#endif
#if UINFER_HAVE_AVX2
  // The AVX2 table must only be exercised on a CPU that actually supports
  // AVX2+FMA; kernels_for() performs that CPUID check.
  if (kernels_for(Backend::Avx2) != nullptr) {
    backends.push_back({"avx2", &avx2_kernels(), Avx2BaselineGemmF32});
  }
#endif
#if UINFER_HAVE_SME
  // Same for SME, which not every arm64 CPU has.
  if (kernels_for(Backend::Sme) != nullptr) {
    backends.push_back({"sme", &sme_kernels()});
  }
#endif
  return backends;
}

}  // namespace uinfer::bench
