#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/tokenizer.h>

#include "../../src/runtime/generate_internal.h"
#include "cli.h"
#include "draft.h"

namespace uinfer::cli {
namespace {

void PrintRunHelp() {
  std::printf(
      "Usage: uinfer run --model DIR (--prompt TEXT | --ids 1,2,3) -n N [options]\n"
      "\n"
      "Generates tokens and streams decoded text to stdout. The timing summary is\n"
      "printed on stderr. With --print-ids stdout carries only the generated ids.\n"
      "\n"
      "Options:\n"
      "  -n N             number of tokens to generate (default: 32)\n"
      "  --temp T         sampling temperature, 0 = greedy (default: 0)\n"
      "  --top-p P        nucleus threshold (default: 1.0)\n"
      "  --seed S         sampling seed (default: 0)\n"
      "  --print-ids      print generated ids instead of decoded text\n"
      "  --tokenizer DIR  folder with tokenizer.json (default: next to the weights)\n"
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

std::string JoinIds(const std::vector<int32_t>& ids) {
  std::string text;
  for (size_t index = 0; index < ids.size(); ++index) {
    if (index > 0) {
      text += ",";
    }
    text += std::to_string(ids[index]);
  }
  return text;
}

}  // namespace

int RunRun(std::span<const std::string> arguments) {
  const CommandLine command_line(
      arguments,
      {"model", "tokenizer", "prompt", "ids", "n", "temp", "top-p", "seed", "backend", "quant",
       "threads", "threads-e", "schedule", "max-seq", "draft", "draft-quant", "spec-k"},
      {"print-ids", "help"});
  if (command_line.Has("help")) {
    PrintRunHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  const std::optional<DraftOptions> draft_options = ParseDraftOptions(command_line, options);
  const std::optional<std::string> prompt_text = command_line.Find("prompt");
  const std::optional<std::string> prompt_ids = command_line.Find("ids");
  if (prompt_text.has_value() == prompt_ids.has_value()) {
    throw UsageError("specify exactly one of '--prompt' and '--ids'");
  }
  const int max_new_tokens =
      command_line.Find("n").has_value() ? ParseCount(*command_line.Find("n"), "-n", 1) : 32;
  const double temperature =
      command_line.Find("temp").has_value() ? ParseTemperature(*command_line.Find("temp")) : 0.0;
  const double top_p =
      command_line.Find("top-p").has_value() ? ParseTopP(*command_line.Find("top-p")) : 1.0;
  const uint64_t seed =
      command_line.Find("seed").has_value() ? ParseSeedOption(*command_line.Find("seed")) : 0;
  const bool print_ids = command_line.Has("print-ids");

  std::unique_ptr<Qwen2Model> model = LoadModel(options);
  std::unique_ptr<Qwen2Model> draft;
  if (draft_options.has_value()) {
    draft = LoadModel(draft_options->model);
  }
  // One that was asked for has to be there. Without it the run would not stop at
  // the end-of-text token.
  const bool has_tokenizer =
      !options.tokenizer.empty() || std::filesystem::is_regular_file(TokenizerFile(options));
  std::optional<Tokenizer> tokenizer;
  std::vector<int32_t> ids;
  if (prompt_text.has_value()) {
    if (!has_tokenizer) {
      throw Error("--prompt needs a tokenizer, but there is no '" +
                  TokenizerFile(options).string() + "'; see --tokenizer");
    }
    tokenizer.emplace(LoadTokenizer(options));
    ids = tokenizer->encode(*prompt_text);
  } else {
    ids = ParseIds(*prompt_ids);
    if (has_tokenizer) {
      // The tokenizer supplies the EOS id even when only ids are printed.
      tokenizer.emplace(LoadTokenizer(options));
    } else if (!print_ids) {
      throw Error("decoding the generated ids needs a tokenizer, but there is no '" +
                  TokenizerFile(options).string() + "'; see --tokenizer and --print-ids");
    }
  }

  GenerateOptions generate;
  generate.max_new_tokens = max_new_tokens;
  generate.sampler = {.temperature = static_cast<float>(temperature),
                      .top_p = static_cast<float>(top_p),
                      .seed = seed};
  if (tokenizer.has_value()) {
    if (const std::optional<int32_t> eos = tokenizer->special_id("<|endoftext|>")) {
      generate.stop_ids.push_back(*eos);
    }
  }

  KVCache cache(model->config(), options.max_seq);
  std::optional<Tokenizer::StreamDecoder> decoder;
  std::function<void(int32_t)> on_token;
  if (tokenizer.has_value() && !print_ids) {
    decoder.emplace(*tokenizer);
    on_token = [&decoder](int32_t token) {
      const std::string piece = decoder->push(token);
      if (!piece.empty()) {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
      }
    };
  }

  GenerateResult result;
  SpecStats stats;
  if (draft != nullptr) {
    KVCache draft_cache(draft->config(), options.max_seq);
    result = GenerateWithDraft(*model, *draft, cache, draft_cache, ids, generate, draft_options->k,
                               stats, on_token);
  } else {
    result = Generate(*model, cache, ids, generate, on_token);
  }

  if (print_ids) {
    const std::string text = JoinIds(result.ids);
    std::printf("%s\n", text.c_str());
  } else {
    if (decoder.has_value()) {
      const std::string rest = decoder->flush();
      if (!rest.empty()) {
        std::fwrite(rest.data(), 1, rest.size(), stdout);
      }
    }
    std::printf("\n");
    std::fflush(stdout);
  }

  const std::string summary = FormatSummaryLine(result, ResolvedBackend(*model),
                                                quant_name(options.quant), model->pool().size());
  std::fprintf(stderr, "%s\n", summary.c_str());
  if (draft != nullptr) {
    std::fprintf(stderr, "draft: accepted %lld of %lld proposed tokens (%.1f%%)\n",
                 static_cast<long long>(stats.accepted), static_cast<long long>(stats.proposed),
                 100.0 * AcceptanceRate(stats));
  }
  return 0;
}

}  // namespace uinfer::cli
