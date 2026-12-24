#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/tokenizer.h>

#include "cli.h"

namespace uinfer::cli {
namespace {

struct Window {
  int start = 0;
  int count = 0;
};

struct Score {
  double nll_sum = 0.0;
  int64_t n_scored = 0;
};

void PrintPplHelp() {
  std::printf(
      "Usage: uinfer ppl --model DIR (--file FILE | --ids 1,2,3) [options]\n"
      "\n"
      "Cuts non-overlapping --ctx-token windows advanced by --stride. The logits\n"
      "at window position p predict window token p + 1, so the first token of\n"
      "each window is context only and the last position is not scored. Prints\n"
      "exp(mean NLL) using the natural log.\n"
      "\n"
      "Options:\n"
      "  --file FILE      UTF-8 text to tokenize and score\n"
      "  --ids 1,2,3      comma-separated token ids to score instead of a file\n"
      "  --ctx N          window size in tokens (default: 512)\n"
      "  --stride N       distance between window starts (default: 512)\n"
      "  --json           print {\"ppl\": x, \"n_scored\": n} instead of the plain line;\n"
      "                   a model folder with another format than f32 also adds\n"
      "                   \"top1_vs_f32\"\n"
      "  --tokenizer DIR  folder with tokenizer.json (default: next to the weights)\n"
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

std::vector<Window> MakeWindows(int n_tokens, int ctx, int stride) {
  std::vector<Window> windows;
  for (int start = 0; start < n_tokens; start += stride) {
    const int count = std::min(ctx, n_tokens - start);
    windows.push_back({start, count});
  }
  return windows;
}

std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw Error("cannot open perplexity input '" + path + "'");
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  return contents.str();
}

int32_t Argmax(std::span<const float> values) {
  int32_t best = 0;
  for (size_t index = 1; index < values.size(); ++index) {
    if (values[index] > values[static_cast<size_t>(best)]) {
      best = static_cast<int32_t>(index);
    }
  }
  return best;
}

/// Scores every window with one model. Logits at window position p predict the
/// token at p + 1, so the first token is context only and the last logits row is
/// not scored. When `top1` is not null it receives the teacher-forced argmax
/// over all scored positions, in scoring order.
Score ScoreWindows(Qwen2Model& model, const std::vector<int32_t>& ids,
                   const std::vector<Window>& windows, int max_seq, std::vector<int32_t>* top1) {
  const int vocab = model.config().vocab;
  KVCache cache(model.config(), max_seq);
  Score score;
  std::vector<float> logits;
  for (const Window& window : windows) {
    if (window.count < 2) {
      continue;
    }
    cache.clear();
    logits.assign(static_cast<size_t>(window.count) * vocab, 0.0f);
    model.forward(std::span<const int32_t>(ids.data() + window.start, window.count), 0, cache,
                  logits, true);
    for (int position = 0; position + 1 < window.count; ++position) {
      const std::span<const float> row(logits.data() + static_cast<int64_t>(position) * vocab,
                                       vocab);
      double maximum = row[0];
      for (const float value : row) {
        maximum = std::max(maximum, static_cast<double>(value));
      }
      double sum = 0.0;
      for (const float value : row) {
        sum += std::exp(static_cast<double>(value) - maximum);
      }
      const double log_sum_exp = maximum + std::log(sum);
      const int32_t target = ids[static_cast<size_t>(window.start + position + 1)];
      score.nll_sum += log_sum_exp - static_cast<double>(row[static_cast<size_t>(target)]);
      ++score.n_scored;
      if (top1 != nullptr) {
        top1->push_back(Argmax(row));
      }
    }
  }
  return score;
}

}  // namespace

int RunPpl(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments,
                                 {"model", "tokenizer", "file", "ids", "ctx", "stride", "backend",
                                  "quant", "threads", "threads-e", "schedule", "max-seq"},
                                 {"json", "help"});
  if (command_line.Has("help")) {
    PrintPplHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  const std::optional<std::string> file = command_line.Find("file");
  const std::optional<std::string> ids_option = command_line.Find("ids");
  if (file.has_value() == ids_option.has_value()) {
    throw UsageError("ppl requires exactly one of --file FILE or --ids 1,2,3");
  }
  const int ctx = command_line.Find("ctx").has_value()
                      ? ParseCount(*command_line.Find("ctx"), "--ctx", 2)
                      : 512;
  const int stride = command_line.Find("stride").has_value()
                         ? ParseCount(*command_line.Find("stride"), "--stride", 1)
                         : 512;
  const bool json = command_line.Has("json");

  std::vector<int32_t> ids;
  if (ids_option.has_value()) {
    ids = ParseIds(*ids_option);
    if (ids.empty()) {
      throw UsageError("--ids must contain at least one token id");
    }
  } else {
    Tokenizer tokenizer = LoadTokenizer(options);
    ids = tokenizer.encode(ReadFile(*file));
    if (ids.empty()) {
      throw Error("perplexity input '" + *file + "' tokenizes to no tokens");
    }
  }
  const std::vector<Window> windows = MakeWindows(static_cast<int>(ids.size()), ctx, stride);

  // With --json, a format other than f32 also reports teacher-forced top-1
  // agreement against the engine's own f32 run, when the model folder has the
  // f32 weights (a .uinfer file does not). The two models are loaded and scored sequentially so
  // peak memory stays at one model, not both.
  const bool compare = json && options.quant != LoadOptions::Quant::F32 &&
                       std::filesystem::is_directory(options.model);
  std::vector<int32_t> top1;
  std::unique_ptr<Qwen2Model> model = LoadModel(options);
  const Score score =
      ScoreWindows(*model, ids, windows, options.max_seq, compare ? &top1 : nullptr);
  std::vector<int32_t> f32_top1;
  if (compare) {
    model.reset();
    ModelOptions f32_options = options;
    f32_options.quant = LoadOptions::Quant::F32;
    std::unique_ptr<Qwen2Model> f32_model = LoadModel(f32_options);
    ScoreWindows(*f32_model, ids, windows, options.max_seq, &f32_top1);
  }

  if (score.n_scored == 0) {
    const std::string input = file.has_value() ? "'" + *file + "'" : std::string("--ids");
    throw Error("perplexity input " + input + " has no scored tokens for --ctx " +
                std::to_string(ctx) + " --stride " + std::to_string(stride));
  }
  const double ppl = std::exp(score.nll_sum / static_cast<double>(score.n_scored));

  if (!json) {
    std::printf("ppl=%.6f n_scored=%lld\n", ppl, static_cast<long long>(score.n_scored));
    return 0;
  }

  nlohmann::json document;
  document["ppl"] = ppl;
  document["n_scored"] = score.n_scored;
  if (compare) {
    if (top1.size() != f32_top1.size()) {
      throw Error("internal error: the two formats scored different numbers of positions");
    }
    int64_t matches = 0;
    for (size_t index = 0; index < top1.size(); ++index) {
      if (top1[index] == f32_top1[index]) {
        ++matches;
      }
    }
    document["top1_vs_f32"] =
        100.0 * static_cast<double>(matches) / static_cast<double>(top1.size());
  }
  std::printf("%s\n", document.dump().c_str());
  return 0;
}

}  // namespace uinfer::cli
