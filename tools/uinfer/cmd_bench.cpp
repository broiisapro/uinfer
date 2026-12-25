#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/cpu_info.h>
#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/utsname.h>
#elif defined(__linux__)
#include <sys/utsname.h>
#endif

#include "../../src/runtime/chat_internal.h"
#include "../../src/runtime/generate_internal.h"
#include "cli.h"
#include "draft.h"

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
      "  --prompts FILE   measure these prompts instead, one per line, each as a chat\n"
      "                   message; every one generates exactly --tg tokens\n"
      "  --tokenizer DIR  folder with tokenizer.json, for --prompts (default: next to\n"
      "                   the weights)\n"
      "  --tg N           generated tokens per repetition (default: 128)\n"
      "  --reps R         measured repetitions (default: 5)\n"
      "  --json           print one benchmark record instead of the table\n"
      "  --draft DIR      smaller model that guesses ahead; the main model checks its\n"
      "                   guesses, so the output keeps the main model's distribution\n"
      "  --draft-quant Q  weight format of the draft model (default: f32, or what a\n"
      "                   .uinfer file holds)\n"
      "  --spec-k K       tokens the draft model guesses per round (default: 4)\n"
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

// The prompts of `file`, one per line, as token ids of a chat with one message.
std::vector<std::vector<int32_t>> ReadPrompts(const std::filesystem::path& file,
                                              const Tokenizer& tokenizer) {
  std::ifstream input(file);
  if (!input) {
    throw Error("cannot open '" + file.string() + "'");
  }
  std::vector<std::vector<int32_t>> prompts;
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (!line.empty()) {
      const std::vector<ChatMessage> messages = {{"user", line}};
      prompts.push_back(tokenizer.encode(BuildChatPrompt(messages)));
    }
  }
  if (prompts.empty()) {
    throw Error("'" + file.string() + "' has no prompts");
  }
  return prompts;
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
  const CommandLine command_line(
      arguments,
      {"model", "pp", "tg", "reps", "backend", "quant", "threads", "threads-e", "schedule",
       "max-seq", "prompts", "tokenizer", "draft", "draft-quant", "spec-k"},
      {"json", "help"});
  if (command_line.Has("help")) {
    PrintBenchHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  const std::optional<DraftOptions> draft_options = ParseDraftOptions(command_line, options);
  const std::optional<std::string> prompts_file = command_line.Find("prompts");
  if (prompts_file.has_value() && command_line.Find("pp").has_value()) {
    throw UsageError("specify at most one of '--pp' and '--prompts'");
  }
  int pp =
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
  std::unique_ptr<Qwen2Model> draft;
  if (draft_options.has_value()) {
    draft = LoadModel(draft_options->model);
  }

  std::vector<std::vector<int32_t>> prompts;
  if (prompts_file.has_value()) {
    prompts = ReadPrompts(*prompts_file, LoadTokenizer(options));
    size_t total = 0;
    for (const std::vector<int32_t>& prompt : prompts) {
      total += prompt.size();
    }
    // The record's prompt length is the average one.
    pp = static_cast<int>((total + prompts.size() / 2) / prompts.size());
  } else {
    // A deterministic, in-vocabulary token stream: without a draft model the
    // throughput does not depend on which valid ids are fed.
    prompts.emplace_back(static_cast<size_t>(pp));
    for (int index = 0; index < pp; ++index) {
      prompts.front()[static_cast<size_t>(index)] = index % vocab;
    }
  }

  GenerateOptions generate;
  generate.max_new_tokens = tg;
  generate.sampler = {.temperature = 0.0f, .top_p = 1.0f, .seed = 0};

  SpecStats drafted;
  const auto generate_one = [&](const std::vector<int32_t>& prompt) {
    KVCache cache(model->config(), options.max_seq);
    if (draft == nullptr) {
      return Generate(*model, cache, prompt, generate);
    }
    KVCache draft_cache(draft->config(), options.max_seq);
    SpecStats stats;
    GenerateResult result = GenerateWithDraft(*model, *draft, cache, draft_cache, prompt, generate,
                                              draft_options->k, stats);
    drafted.proposed += stats.proposed;
    drafted.accepted += stats.accepted;
    return result;
  };

  generate_one(prompts.front());  // warm-up
  drafted = {};

  std::vector<double> pp_samples;
  std::vector<double> tg_samples;
  for (int repetition = 0; repetition < reps; ++repetition) {
    int64_t prompt_tokens = 0;
    int64_t decode_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    for (const std::vector<int32_t>& prompt : prompts) {
      const GenerateResult result = generate_one(prompt);
      prompt_tokens += result.prompt_tokens;
      decode_tokens += static_cast<int64_t>(result.ids.size()) - 1;
      prefill_seconds += result.prefill_seconds;
      decode_seconds += result.decode_seconds;
    }
    const auto rate = [](int64_t tokens, double seconds) {
      return seconds > 0.0 ? static_cast<double>(tokens) / seconds : 0.0;
    };
    pp_samples.push_back(rate(prompt_tokens, prefill_seconds));
    tg_samples.push_back(rate(decode_tokens, decode_seconds));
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
    record["prompts"] = prompts_file.has_value() ? static_cast<int>(prompts.size()) : 0;
    record["spec_k"] = draft != nullptr ? draft_options->k : 0;
    if (draft != nullptr) {
      record["draft"] = quant_name(draft_options->model.quant);
      record["acceptance_rate"] = AcceptanceRate(drafted);
    }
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
  if (draft != nullptr) {
    std::printf("draft: quant=%s k=%d accepted=%.1f%%\n", quant_name(draft_options->model.quant),
                draft_options->k, 100.0 * AcceptanceRate(drafted));
  }
  return 0;
}

}  // namespace uinfer::cli
