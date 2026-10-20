#include <cstdio>
#include <span>
#include <string>

#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintRunHelp() {
  std::printf(
      "Usage: uinfer run --model DIR (--prompt TEXT | --ids 1,2,3) -n N [options]\n"
      "\n"
      "Generates tokens, streams text to stdout and prints the timing summary on\n"
      "stderr. With --print-ids stdout carries only the generated ids.\n"
      "\n"
      "Options:\n"
      "  -n N             number of tokens to generate (default: 32)\n"
      "  --temp T         sampling temperature, 0 = greedy (default: 0)\n"
      "  --top-p P        nucleus threshold (default: 1.0)\n"
      "  --seed S         sampling seed (default: 0)\n"
      "  --print-ids      print generated ids instead of decoded text\n"
      "  --backend B      ref, neon, accelerate, avx2 or auto (default: auto)\n"
      "  --quant Q        f32 or int8 (default: f32)\n"
      "  --threads K      worker threads, 0 = performance cores (default: 0)\n"
      "  --max-seq L      KV cache capacity in positions (default: 2048)\n");
}

}  // namespace

int RunRun(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments,
                                 {"model", "prompt", "ids", "n", "temp", "top-p", "seed", "backend",
                                  "quant", "threads", "max-seq"},
                                 {"print-ids", "help"});
  if (command_line.Has("help")) {
    PrintRunHelp();
    return 0;
  }
  std::fprintf(stderr, "uinfer: run: not implemented\n");
  return kUsageExit;
}

}  // namespace uinfer::cli
