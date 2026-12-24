#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <uinfer/error.h>
#include <uinfer/kv_cache.h>
#include <uinfer/model.h>
#include <uinfer/tokenizer.h>

#include "../../src/runtime/chat_internal.h"
#include "../../src/runtime/generate_internal.h"
#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintChatHelp() {
  std::printf(
      "Usage: uinfer chat --model DIR [--prompt TEXT] [options]\n"
      "\n"
      "One-shot with --prompt, otherwise an interactive ChatML session that keeps\n"
      "the KV cache across turns and feeds only the new turn's tokens. Type /exit\n"
      "to leave. The timing summary is printed on stderr after every answer.\n"
      "\n"
      "Options:\n"
      "  -n N             maximum tokens per answer (default: 256)\n"
      "  --temp T         sampling temperature, 0 = greedy (default: 0.7)\n"
      "  --top-p P        nucleus threshold (default: 0.8)\n"
      "  --seed S         sampling seed (default: 0)\n"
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

void StreamTurn(const Tokenizer& tokenizer, Qwen2Model& model, KVCache& cache,
                std::span<const int32_t> prompt_ids, std::span<const int32_t> closing_ids,
                const GenerateOptions& options, const ModelOptions& model_options,
                const std::vector<int32_t>& stop_ids) {
  Tokenizer::StreamDecoder decoder(tokenizer);
  const std::function<void(int32_t)> on_token = [&decoder](int32_t token) {
    const std::string piece = decoder.push(token);
    if (!piece.empty()) {
      std::fwrite(piece.data(), 1, piece.size(), stdout);
      std::fflush(stdout);
    }
  };
  GenerateOptions turn_options = options;
  turn_options.stop_ids = stop_ids;
  const ChatTurnResult turn =
      RunChatTurn(model, cache, prompt_ids, closing_ids, turn_options, on_token);
  const std::string rest = decoder.flush();
  if (!rest.empty()) {
    std::fwrite(rest.data(), 1, rest.size(), stdout);
  }
  std::printf("\n");
  std::fflush(stdout);
  const std::string summary =
      FormatSummaryLine(turn.generation, ResolvedBackend(model), quant_name(model_options.quant),
                        model.pool().size());
  std::fprintf(stderr, "%s\n", summary.c_str());
}

}  // namespace

int RunChat(std::span<const std::string> arguments) {
  const CommandLine command_line(
      arguments,
      {"model", "tokenizer", "prompt", "n", "temp", "top-p", "seed", "backend", "quant", "threads",
       "threads-e", "schedule", "max-seq"},
      {"help"});
  if (command_line.Has("help")) {
    PrintChatHelp();
    return 0;
  }

  const ModelOptions options = ParseModelOptions(command_line, true);
  const int max_new_tokens =
      command_line.Find("n").has_value() ? ParseCount(*command_line.Find("n"), "-n", 1) : 256;
  const double temperature =
      command_line.Find("temp").has_value() ? ParseTemperature(*command_line.Find("temp")) : 0.7;
  const double top_p =
      command_line.Find("top-p").has_value() ? ParseTopP(*command_line.Find("top-p")) : 0.8;
  const uint64_t seed =
      command_line.Find("seed").has_value() ? ParseSeedOption(*command_line.Find("seed")) : 0;

  std::unique_ptr<Qwen2Model> model = LoadModel(options);
  Tokenizer tokenizer = LoadTokenizer(options);
  std::vector<int32_t> stop_ids;
  for (const std::string_view spelling : {"<|im_end|>", "<|endoftext|>"}) {
    if (const std::optional<int32_t> id = tokenizer.special_id(spelling)) {
      stop_ids.push_back(*id);
    }
  }
  if (stop_ids.empty()) {
    throw Error("tokenizer has neither <|im_end|> nor <|endoftext|>");
  }
  const std::vector<int32_t> closing_ids = tokenizer.encode("<|im_end|>\n");

  GenerateOptions generate;
  generate.max_new_tokens = max_new_tokens;
  generate.sampler = {.temperature = static_cast<float>(temperature),
                      .top_p = static_cast<float>(top_p),
                      .seed = seed};

  KVCache cache(model->config(), options.max_seq);
  if (const std::optional<std::string> prompt = command_line.Find("prompt")) {
    std::vector<ChatMessage> messages = {{"user", *prompt}};
    const std::string text = BuildChatPrompt(messages);
    const std::vector<int32_t> ids = tokenizer.encode(text);
    StreamTurn(tokenizer, *model, cache, ids, closing_ids, generate, options, stop_ids);
    return 0;
  }

  bool first_turn = true;
  while (true) {
    std::printf("> ");
    std::fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line)) {
      std::printf("\n");
      break;
    }
    if (line == "/exit") {
      break;
    }
    if (line.empty()) {
      continue;
    }
    std::vector<int32_t> ids;
    if (first_turn) {
      const std::vector<ChatMessage> messages = {{"user", line}};
      ids = tokenizer.encode(BuildChatPrompt(messages));
      first_turn = false;
    } else {
      ids = tokenizer.encode(BuildChatTurnPrompt(line));
    }
    StreamTurn(tokenizer, *model, cache, ids, closing_ids, generate, options, stop_ids);
  }
  return 0;
}

}  // namespace uinfer::cli
