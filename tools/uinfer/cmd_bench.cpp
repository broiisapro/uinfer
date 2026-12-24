#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/cpu_info.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/utsname.h>
#elif defined(__linux__)
#include <sys/utsname.h>
#endif

#include "../../src/runtime/generate_internal.h"
#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintBenchHelp() {
  std::printf(
      "Usage: uinfer bench --model DIR [options]\n"
      "\n"
      "Warms up once, then measures prefill and decode throughput over --reps\n"
      "repetitions. Decode tok/s excludes the first generated token. Prints a\n"
      "short table, or one benchmark record with --json.\n"
      "\n"
      "Options:\n"
      "  --pp N           prompt tokens per repetition (default: 128)\n"
      "  --tg N           generated tokens per repetition (default: 128)\n"
      "  --reps R         measured repetitions (default: 5)\n"
      "  --json           print one benchmark record instead of the table\n"
      "  --backend B      ref, neon, accelerate, avx2, sme, metal or auto\n"
      "                   (default: auto)\n"
      "  --quant Q        weight format: f32, int8, int8-dot, int8-g32, int8-g64,\n"
      "                   int8-g128, bf16, int4 or int4-rtn (default: f32, or what\n"
      "                   a .uinfer file holds); see 'uinfer info'\n"
      "  --threads K      worker threads, 0 = performance cores (default: 0)\n"
      "  --threads-e N    extra threads for efficiency cores (default: 0)\n"
      "  --schedule S     static or dynamic (default: dynamic with --threads-e,\n"
      "                   else static); never changes any result\n"
      "  --max-seq L      KV cache capacity in positions (default: 2048)\n");
}

struct Stats {
  double median = 0.0;
  double minimum = 0.0;
  double maximum = 0.0;
};

Stats Summarize(std::vector<double> values) {
  Stats stats;
  if (values.empty()) {
    return stats;
  }
  std::sort(values.begin(), values.end());
  stats.minimum = values.front();
  stats.maximum = values.back();
  const size_t middle = values.size() / 2;
  stats.median =
      values.size() % 2 == 0 ? 0.5 * (values[middle - 1] + values[middle]) : values[middle];
  return stats;
}

std::string IsoTimestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  char buffer[32] = {};
  std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return buffer;
}

std::string OsDescription() {
#if defined(__APPLE__)
  char version[64] = {};
  size_t size = sizeof(version);
  if (sysctlbyname("kern.osproductversion", version, &size, nullptr, 0) == 0 && version[0] != 0) {
    return std::string("macOS ") + version;
  }
  return "macOS";
#elif defined(__linux__)
  struct utsname information{};
  if (uname(&information) == 0) {
    return std::string("Linux ") + information.release;
  }
  return "Linux";
#else
  return "unknown";
#endif
}

std::string CompilerDescription() {
#if defined(__clang__)
  const std::string version = std::to_string(__clang_major__) + "." +
                              std::to_string(__clang_minor__) + "." +
                              std::to_string(__clang_patchlevel__);
  return std::string(
#if defined(__apple_build_version__)
             "Apple clang "
#else
             "clang "
#endif
             ) +
         version;
#elif defined(__GNUC__)
  return std::string("gcc ") + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) +
         "." + std::to_string(__GNUC_PATCHLEVEL__);
#else
  return "unknown";
#endif
}

}  // namespace

int RunBench(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments,
                                 {"model", "pp", "tg", "reps", "backend", "quant", "threads",
                                  "threads-e", "schedule", "max-seq"},
                                 {"json", "help"});
  if (command_line.Has("help")) {
    PrintBenchHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  const int pp =
      command_line.Find("pp").has_value() ? ParseCount(*command_line.Find("pp"), "--pp", 1) : 128;
  const int tg =
      command_line.Find("tg").has_value() ? ParseCount(*command_line.Find("tg"), "--tg", 1) : 128;
  const int reps = command_line.Find("reps").has_value()
                       ? ParseCount(*command_line.Find("reps"), "--reps", 1)
                       : 5;
  const bool json = command_line.Has("json");

  const auto load_start = std::chrono::steady_clock::now();
  std::unique_ptr<Qwen2Model> model = LoadModel(options);
  const double load_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start)
          .count();
  const int vocab = model->config().vocab;
  std::vector<int32_t> prompt_ids(static_cast<size_t>(pp));
  for (int index = 0; index < pp; ++index) {
    // A deterministic, in-vocabulary token stream: the throughput does not
    // depend on which valid ids are fed.
    prompt_ids[static_cast<size_t>(index)] = index % vocab;
  }

  GenerateOptions generate;
  generate.max_new_tokens = tg;
  generate.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};

  const auto run_once = [&](KVCache& cache) {
    const GenerateResult result = Generate(*model, cache, prompt_ids, generate);
    const double pp_tps = result.prefill_seconds > 0.0 ? pp / result.prefill_seconds : 0.0;
    const int decode_tokens = result.ids.empty() ? 0 : static_cast<int>(result.ids.size()) - 1;
    const double tg_tps = result.decode_seconds > 0.0 ? decode_tokens / result.decode_seconds : 0.0;
    return std::pair<double, double>(pp_tps, tg_tps);
  };

  {
    KVCache warmup(model->config(), options.max_seq);
    run_once(warmup);
  }

  std::vector<double> pp_samples;
  std::vector<double> tg_samples;
  for (int repetition = 0; repetition < reps; ++repetition) {
    KVCache cache(model->config(), options.max_seq);
    const std::pair<double, double> sample = run_once(cache);
    pp_samples.push_back(sample.first);
    tg_samples.push_back(sample.second);
  }
  const Stats pp_stats = Summarize(pp_samples);
  const Stats tg_stats = Summarize(tg_samples);

  const std::string backend = ResolvedBackend(*model);
  const int threads = model->pool().size();
  if (json) {
    nlohmann::json record;
    record["schema"] = 1;
    record["engine"] = "uinfer";
    record["variant"] = quant_name(options.quant);
    record["backend"] = backend;
    record["threads"] = threads;
    record["threads_e"] = model->pool().efficiency_threads();
    record["schedule"] = ScheduleName(model->pool().schedule());
    record["load_ms"] = load_ms;
    record["pp"] = pp;
    record["tg"] = tg;
    record["pp_tps"] = {
        {"median", pp_stats.median}, {"min", pp_stats.minimum}, {"max", pp_stats.maximum}};
    record["tg_tps"] = {
        {"median", tg_stats.median}, {"min", tg_stats.minimum}, {"max", tg_stats.maximum}};
#ifdef UINFER_GIT_SHA
    record["engine_version"] = UINFER_GIT_SHA;
#else
    record["engine_version"] = "unknown";
#endif
    const CpuInfo& cpu = CpuInfo::get();
    record["machine"] = {{"cpu", cpu.brand},
                         {"p_cores", cpu.p_cores},
                         {"e_cores", cpu.e_cores},
                         {"os", OsDescription()},
                         {"compiler", CompilerDescription()}};
    record["timestamp"] = IsoTimestamp();
    std::printf("%s\n", record.dump().c_str());
    return 0;
  }

  std::printf(
      "uinfer bench backend=%s quant=%s threads=%d (%d efficiency, %s) pp=%d tg=%d reps=%d\n",
      backend.c_str(), quant_name(options.quant), threads, model->pool().efficiency_threads(),
      ScheduleName(model->pool().schedule()), pp, tg, reps);
  std::printf("load ms: %.1f\n", load_ms);
  std::printf("pp tok/s: median=%.2f min=%.2f max=%.2f\n", pp_stats.median, pp_stats.minimum,
              pp_stats.maximum);
  std::printf("tg tok/s: median=%.2f min=%.2f max=%.2f (first generated token excluded)\n",
              tg_stats.median, tg_stats.minimum, tg_stats.maximum);
  return 0;
}

}  // namespace uinfer::cli
