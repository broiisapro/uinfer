#include <uinfer/cpu_info.h>
#include <uinfer/kernels.h>
#include <uinfer/threadpool.h>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#if UINFER_HAVE_AVX2
#include "../../src/kernels/backends.h"
#endif

namespace {

const uinfer::CpuInfo& Info() { return uinfer::CpuInfo::get(); }

// Printed on every run; ctest keeps it in Testing/Temporary/LastTest.log.
void PrintDetectedFeatures() {
  const uinfer::CpuInfo& info = Info();
  std::cout << "[cpu_info] brand=\"" << info.brand << "\" neon=" << info.neon
            << " dotprod=" << info.dotprod << " i8mm=" << info.i8mm << " bf16=" << info.bf16
            << " sme=" << info.sme << " avx2=" << info.avx2 << " fma=" << info.fma
            << " f16c=" << info.f16c << " p_cores=" << info.p_cores << " e_cores=" << info.e_cores
            << std::endl;
}

#if UINFER_HAVE_AVX2
bool AllF32EntriesPresent(const uinfer::KernelTable& table) {
  return table.gemv_f32 != nullptr && table.gemm_f32 != nullptr && table.rmsnorm != nullptr &&
         table.rope != nullptr && table.softmax != nullptr && table.silu_mul != nullptr &&
         table.dot != nullptr && table.axpy != nullptr;
}
#endif

}  // namespace

// On x86_64 the build must detect AVX2+FMA (true natively on an AVX2 host and
// under Rosetta with ROSETTA_ADVERTISE_AVX=1, which the x86_64-rosetta preset
// sets); on arm64 the same test is meaningful as "a SIMD backend is detected"
// and asserts NEON.
TEST(CpuInfo, Avx2Detected) {
  PrintDetectedFeatures();
  const uinfer::CpuInfo& info = Info();
#if defined(__x86_64__)
  EXPECT_TRUE(info.avx2);
  EXPECT_TRUE(info.fma);
#else
  EXPECT_TRUE(info.neon);
#endif
}

TEST(CpuInfo, CoreCountsPositive) {
  PrintDetectedFeatures();
  const uinfer::CpuInfo& info = Info();
  EXPECT_GE(info.p_cores, 1);
  EXPECT_GE(info.e_cores, 0);
}

TEST(CpuInfo, CachedSingleton) {
  const uinfer::CpuInfo* first = &Info();
  constexpr int kCalls = 64;
  std::vector<const uinfer::CpuInfo*> seen(kCalls, nullptr);
  uinfer::ThreadPool pool(4);
  pool.parallel_for(0, kCalls, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      seen[static_cast<size_t>(i)] = &uinfer::CpuInfo::get();
    }
  });
  for (const uinfer::CpuInfo* info : seen) {
    EXPECT_EQ(info, first);
  }
}

TEST(CpuInfo, BrandNonEmpty) {
  PrintDetectedFeatures();
  EXPECT_FALSE(Info().brand.empty());
}

TEST(CpuInfo, RegistryConsistency) {
  const uinfer::CpuInfo& info = Info();
  const bool cpu_supports_avx2 = info.avx2 && info.fma;
#if UINFER_HAVE_AVX2
  // kernels_for(Avx2) is non-null exactly when the CPU supports AVX2+FMA and
  // the backend's f32 table is complete (filled by issue #33; until then the
  // registry reports nullptr even on a supported CPU, by design).
  const bool available = cpu_supports_avx2 && AllF32EntriesPresent(uinfer::avx2_kernels());
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Avx2) != nullptr, available);
#else
  EXPECT_FALSE(cpu_supports_avx2);
  EXPECT_EQ(uinfer::kernels_for(uinfer::Backend::Avx2), nullptr);
#endif
}
