#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/cpu_info.h>
#include <uinfer/kernels.h>
#include <uinfer/metal.h>
#include <uinfer/model.h>

#include "../../src/model/weight_format.h"
#include "cli.h"

namespace uinfer::cli {
namespace {

std::vector<std::string> AvailableBackends() {
  std::vector<std::string> backends;
  for (const Backend backend :
       {Backend::Ref, Backend::Neon, Backend::Accelerate, Backend::Avx2, Backend::Sme}) {
    if (kernels_for(backend) != nullptr) {
      backends.emplace_back(backend_name(backend));
    }
  }
  if (metal_available()) {
    backends.emplace_back(backend_name(Backend::Metal));
  }
  return backends;
}

std::vector<std::string> FormatNames(const std::string& backend) {
  if (backend == backend_name(Backend::Metal)) {
    return {"f32", "int8", "bf16"};  // It has no kernel table to look at.
  }
  std::vector<std::string> formats;
  const KernelTable* table = kernels_for(*parse_backend(backend));
  for (const LoadOptions::Quant quant : detail::AllQuants()) {
    if (detail::SupportsQuant(*table, quant)) {
      formats.emplace_back(quant_name(quant));
    }
  }
  return formats;
}

std::vector<std::string> FeatureNames(const CpuInfo& cpu) {
  std::vector<std::string> features;
  if (cpu.neon) {
    features.emplace_back("NEON");
  }
  if (cpu.dotprod) {
    features.emplace_back("DotProd");
  }
  if (cpu.i8mm) {
    features.emplace_back("I8MM");
  }
  if (cpu.bf16) {
    features.emplace_back("BF16");
  }
  if (cpu.sme) {
    features.emplace_back("SME");
  }
  if (cpu.avx2) {
    features.emplace_back("AVX2");
  }
  if (cpu.fma) {
    features.emplace_back("FMA");
  }
  if (cpu.f16c) {
    features.emplace_back("F16C");
  }
  return features;
}

void PrintInfoHelp() {
  std::printf(
      "Usage: uinfer info [--json]\n"
      "\n"
      "Prints the CPU brand, detected features, performance/efficiency core\n"
      "counts, the compiled backends, the backend 'auto' selects and the version.\n"
      "With --json the same data is one JSON object whose 'backends' array lists\n"
      "the backend names.\n");
}

}  // namespace

int RunInfo(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments, {}, {"json", "help"});
  if (command_line.Has("help")) {
    PrintInfoHelp();
    return 0;
  }

  const CpuInfo& cpu = CpuInfo::get();
  const std::vector<std::string> backends = AvailableBackends();
  const std::string auto_backend = backend_name(resolve_auto());

  if (command_line.Has("json")) {
    nlohmann::json document;
    document["backends"] = backends;
    for (const std::string& backend : backends) {
      document["formats"][backend] = FormatNames(backend);
    }
    document["version"] = kVersion;
    document["auto_backend"] = auto_backend;
    document["cpu"] = {{"brand", cpu.brand},
                       {"p_cores", cpu.p_cores},
                       {"e_cores", cpu.e_cores},
                       {"features",
                        {{"neon", cpu.neon},
                         {"dotprod", cpu.dotprod},
                         {"i8mm", cpu.i8mm},
                         {"bf16", cpu.bf16},
                         {"sme", cpu.sme},
                         {"avx2", cpu.avx2},
                         {"fma", cpu.fma},
                         {"f16c", cpu.f16c}}}};
    std::printf("%s\n", document.dump().c_str());
    return 0;
  }

  const std::vector<std::string> features = FeatureNames(cpu);
  std::printf("uinfer %.*s\n", static_cast<int>(kVersion.size()), kVersion.data());
  std::printf("cpu: %s\n", cpu.brand.empty() ? "unknown" : cpu.brand.c_str());
  std::printf("cores: %d P + %d E\n", cpu.p_cores, cpu.e_cores);
  std::printf("features:");
  for (const std::string& feature : features) {
    std::printf(" %s", feature.c_str());
  }
  if (features.empty()) {
    std::printf(" (none detected)");
  }
  std::printf("\n");
  std::printf("backends:");
  for (const std::string& backend : backends) {
    std::printf(" %s", backend.c_str());
  }
  std::printf("\n");
  for (const std::string& backend : backends) {
    std::printf("formats on %s:", backend.c_str());
    for (const std::string& format : FormatNames(backend)) {
      std::printf(" %s", format.c_str());
    }
    std::printf("\n");
  }
  std::printf("auto backend: %s\n", auto_backend.c_str());
  return 0;
}

}  // namespace uinfer::cli
