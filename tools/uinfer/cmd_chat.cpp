#include <cstdio>
#include <span>
#include <string>

#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintChatHelp() {
  std::printf(
      "Usage: uinfer chat --model DIR [--prompt TEXT] [options]\n"
      "\n"
      "One-shot with --prompt, otherwise an interactive ChatML session that keeps\n"
      "the KV cache across turns. Type /exit to leave.\n"
      "\n"
      "Options:\n"
      "  -n N             maximum tokens per answer (default: 256)\n"
      "  --temp T         sampling temperature, 0 = greedy (default: 0)\n"
      "  --top-p P        nucleus threshold (default: 1.0)\n"
      "  --seed S         sampling seed (default: 0)\n"
      "  --backend B      ref, neon, accelerate, avx2 or auto (default: auto)\n"
      "  --quant Q        f32 or int8 (default: f32)\n"
      "  --threads K      worker threads, 0 = performance cores (default: 0)\n"
      "  --max-seq L      KV cache capacity in positions (default: 2048)\n");
}

}  // namespace

int RunChat(std::span<const std::string> arguments) {
  const CommandLine command_line(
      arguments,
      {"model", "prompt", "n", "temp", "top-p", "seed", "backend", "quant", "threads", "max-seq"},
      {"help"});
  if (command_line.Has("help")) {
    PrintChatHelp();
    return 0;
  }
  std::fprintf(stderr, "uinfer: chat: not implemented\n");
  return kUsageExit;
}

}  // namespace uinfer::cli
