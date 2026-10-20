#include <cstdio>
#include <span>
#include <string>

#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintBenchHelp() {
  std::printf(
      "Usage: uinfer bench --model DIR [options]\n"
      "\n"
      "Warms up once, then measures prefill and decode throughput over --reps\n"
      "repetitions. Prints a short table, or one benchmark record with --json.\n"
      "\n"
      "Options:\n"
      "  --pp N           prompt tokens per repetition (default: 128)\n"
      "  --tg N           generated tokens per repetition (default: 128)\n"
      "  --reps R         measured repetitions (default: 5)\n"
      "  --json           print one benchmark record instead of the table\n"
      "  --backend B      ref, neon, accelerate, avx2 or auto (default: auto)\n"
      "  --quant Q        f32 or int8 (default: f32)\n"
      "  --threads K      worker threads, 0 = performance cores (default: 0)\n"
      "  --max-seq L      KV cache capacity in positions (default: 2048)\n");
}

}  // namespace

int RunBench(std::span<const std::string> arguments) {
  const CommandLine command_line(
      arguments, {"model", "pp", "tg", "reps", "backend", "quant", "threads", "max-seq"},
      {"json", "help"});
  if (command_line.Has("help")) {
    PrintBenchHelp();
    return 0;
  }
  std::fprintf(stderr, "uinfer: bench: not implemented\n");
  return kUsageExit;
}

}  // namespace uinfer::cli
