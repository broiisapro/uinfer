#pragma once

#include <string>

namespace uinfer {

/// Description of the machine uinfer is running on.
///
/// Feature detection is honest and never guesses: NEON/dotprod/i8mm/bf16/sme
/// come from the OS feature flags on arm64 (sysctl `hw.optional.arm.FEAT_*`
/// on macOS, `AT_HWCAP` on Linux), x86 features from CPUID only. Under
/// Rosetta 2 the CPUID-reported x86 feature set is used as-is, so AVX2/FMA
/// read false unless the process is started with `ROSETTA_ADVERTISE_AVX=1`
/// (Rosetta executes the instructions but only advertises them under that
/// setting).
///
/// Core counts are physical cores: p_cores is the number of performance
/// cores (0 when unknown) and e_cores the efficiency cores.
struct CpuInfo {
  std::string brand;
  bool neon = false;
  bool dotprod = false;
  bool i8mm = false;
  bool bf16 = false;
  bool sme = false;
  bool avx2 = false;
  bool fma = false;
  bool f16c = false;
  int p_cores = 0;
  int e_cores = 0;

  /// Detected once and cached; the returned reference is valid for the
  /// lifetime of the process and safe to read from any thread.
  static const CpuInfo& get();
};

}  // namespace uinfer
