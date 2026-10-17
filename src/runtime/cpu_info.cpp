#include <uinfer/cpu_info.h>

#include <string>
#include <string_view>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>

#include <fstream>
#endif

#if defined(__x86_64__)
#include <cpuid.h>
#endif

namespace uinfer {
namespace {

#if defined(__APPLE__)

std::string SysctlString(const char* name) {
  char buffer[256] = {};
  size_t size = sizeof(buffer) - 1;
  if (sysctlbyname(name, buffer, &size, nullptr, 0) != 0) {
    return {};
  }
  return {buffer};
}

#if defined(__aarch64__)
bool SysctlFlag(const char* name) {
  int value = 0;
  size_t size = sizeof(value);
  return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value != 0;
}
#endif

int SysctlInt(const char* name) {
  int value = 0;
  size_t size = sizeof(value);
  if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) {
    return 0;
  }
  return value;
}

#endif  // __APPLE__

#if defined(__linux__)

std::string CpuInfoField(std::string_view key) {
  std::ifstream file("/proc/cpuinfo");
  if (!file) {
    return {};
  }
  std::string line;
  while (std::getline(file, line)) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    std::string_view name(line.data(), colon);
    while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) {
      name.remove_suffix(1);
    }
    if (name != key) {
      continue;
    }
    std::string_view value(line.data() + colon + 1, line.size() - colon - 1);
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
      value.remove_prefix(1);
    }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
      value.remove_suffix(1);
    }
    return std::string(value);
  }
  return {};
}

std::string LinuxBrand() {
#if defined(__x86_64__)
  return CpuInfoField("model name");
#else
  // arm64: the device-tree model when the kernel exports one, otherwise the
  // MIDR fields, which every arm64 /proc/cpuinfo carries.
  std::string brand = CpuInfoField("model name");
  if (brand.empty()) {
    brand = CpuInfoField("Model");
  }
  if (brand.empty()) {
    brand = CpuInfoField("Hardware");
  }
  if (brand.empty()) {
    const std::string implementer = CpuInfoField("CPU implementer");
    const std::string variant = CpuInfoField("CPU variant");
    const std::string part = CpuInfoField("CPU part");
    const std::string revision = CpuInfoField("CPU revision");
    if (!implementer.empty() || !part.empty()) {
      brand = "aarch64 implementer " + implementer + " variant " + variant + " part " + part +
              " revision " + revision;
    }
  }
  if (brand.empty()) {
    brand = "unknown aarch64";
  }
  return brand;
#endif
}

#endif  // __linux__

#if defined(__linux__) && defined(__aarch64__)
// HWCAP bits from arch/arm64/include/uapi/asm/hwcap.h (stable ABI):
// HWCAP_ASIMDDP is HWCAP bit 20; HWCAP2_I8MM/BF16/SME are HWCAP2 bits 13/14/23.
constexpr unsigned long kHwcapAsimddp = 1UL << 20;
constexpr unsigned long kHwcap2I8mm = 1UL << 13;
constexpr unsigned long kHwcap2Bf16 = 1UL << 14;
constexpr unsigned long kHwcap2Sme = 1UL << 23;
#endif

#if defined(__x86_64__)

struct X86Features {
  bool avx2 = false;
  bool fma = false;
  bool f16c = false;
};

// x86 features come from CPUID only: leaf 1 (FMA bit 12, OSXSAVE bit 27, AVX
// bit 28, F16C bit 29), leaf 7 subleaf 0 (AVX2 bit 5) and XGETBV confirming
// the OS has enabled XMM+YMM state (XCR0 bits 1..2), which is required before
// any of those registers may be touched. Under Rosetta 2 this reports the
// advertised set, so AVX2/FMA read false unless the process runs with
// ROSETTA_ADVERTISE_AVX=1.
X86Features DetectX86Features() {
  X86Features features;
  unsigned int eax = 0;
  unsigned int ebx = 0;
  unsigned int ecx = 0;
  unsigned int edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
    return features;
  }
  const bool osxsave = (ecx & (1u << 27)) != 0;
  const bool avx = (ecx & (1u << 28)) != 0;
  const bool has_fma = (ecx & (1u << 12)) != 0;
  const bool has_f16c = (ecx & (1u << 29)) != 0;
  bool has_avx2 = false;
  if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) != 0) {
    has_avx2 = (ebx & (1u << 5)) != 0;
  }
  bool ymm_enabled = false;
  if (osxsave && avx) {
    unsigned int xcr0_low = 0;
    unsigned int xcr0_high = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_low), "=d"(xcr0_high) : "c"(0));
    ymm_enabled = (xcr0_low & 0x6u) == 0x6u;
  }
  features.avx2 = has_avx2 && ymm_enabled;
  features.fma = has_fma && ymm_enabled;
  features.f16c = has_f16c && ymm_enabled;
  return features;
}

#endif  // __x86_64__

CpuInfo DetectCpuInfo() {
  CpuInfo info;
#if defined(__APPLE__)
  info.brand = SysctlString("machdep.cpu.brand_string");
  info.p_cores = SysctlInt("hw.perflevel0.physicalcpu");
  info.e_cores = SysctlInt("hw.perflevel1.physicalcpu");
  if (info.p_cores < 1) {
    info.p_cores = static_cast<int>(std::thread::hardware_concurrency());
  }
#elif defined(__linux__)
  info.brand = LinuxBrand();
  info.p_cores = static_cast<int>(std::thread::hardware_concurrency());
#endif

#if defined(__aarch64__)
  info.neon = true;
#if defined(__APPLE__)
  info.dotprod = SysctlFlag("hw.optional.arm.FEAT_DotProd");
  info.i8mm = SysctlFlag("hw.optional.arm.FEAT_I8MM");
  info.bf16 = SysctlFlag("hw.optional.arm.FEAT_BF16");
  info.sme = SysctlFlag("hw.optional.arm.FEAT_SME");
#elif defined(__linux__)
  const unsigned long hwcap = getauxval(AT_HWCAP);
  const unsigned long hwcap2 = getauxval(AT_HWCAP2);
  info.dotprod = (hwcap & kHwcapAsimddp) != 0;
  info.i8mm = (hwcap2 & kHwcap2I8mm) != 0;
  info.bf16 = (hwcap2 & kHwcap2Bf16) != 0;
  info.sme = (hwcap2 & kHwcap2Sme) != 0;
#endif
#elif defined(__x86_64__)
  const X86Features features = DetectX86Features();
  info.avx2 = features.avx2;
  info.fma = features.fma;
  info.f16c = features.f16c;
#endif
  return info;
}

}  // namespace

const CpuInfo& CpuInfo::get() {
  static const CpuInfo info = DetectCpuInfo();
  return info;
}

}  // namespace uinfer
