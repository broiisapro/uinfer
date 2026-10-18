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

namespace uinfer::bench {

struct BenchBackend {
  const char* name;
  const KernelTable* table;
};

inline std::vector<BenchBackend> CompiledBackends() {
  std::vector<BenchBackend> backends;
  backends.push_back({"ref", &ref_kernels()});
#if UINFER_HAVE_NEON
  backends.push_back({"neon", &neon_kernels()});
#endif
#if UINFER_HAVE_ACCELERATE
  backends.push_back({"accelerate", &accelerate_kernels()});
#endif
#if UINFER_HAVE_AVX2
  // The AVX2 table must only be exercised on a CPU that actually supports
  // AVX2+FMA; kernels_for() performs that CPUID check.
  if (kernels_for(Backend::Avx2) != nullptr) {
    backends.push_back({"avx2", &avx2_kernels()});
  }
#endif
  return backends;
}

}  // namespace uinfer::bench
