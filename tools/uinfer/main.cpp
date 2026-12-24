#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <vector>

#include "cli.h"

namespace {

void PrintMainHelp() {
  std::printf(
      "Usage: uinfer <command> [options]\n"
      "\n"
      "Commands:\n"
      "  run          generate text from a prompt or token ids\n"
      "  chat         ChatML conversation with multi-turn KV reuse\n"
      "  serve        OpenAI-compatible HTTP server\n"
      "  bench        measure prefill and decode throughput\n"
      "  dump-logits  write final-position or per-position logits to .npy\n"
      "  dump-hidden  write the last hidden states to .npy\n"
      "  ppl          perplexity over a text file\n"
      "  convert      write a model as one .uinfer file that loads faster\n"
      "  info         CPU features, backends and version\n"
      "\n"
      "Run 'uinfer <command> --help' for the options of one command.\n"
      "Version: uinfer %.*s\n",
      static_cast<int>(uinfer::cli::kVersion.size()), uinfer::cli::kVersion.data());
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> arguments;
  arguments.reserve(argc > 0 ? static_cast<size_t>(argc - 1) : 0);
  for (int index = 1; index < argc; ++index) {
    arguments.emplace_back(argv[index]);
  }

  try {
    if (arguments.empty()) {
      std::fprintf(stderr, "uinfer: missing command\n");
      return uinfer::cli::kUsageExit;
    }
    const std::string command = arguments.front();
    const std::span<const std::string> rest(arguments.data() + 1, arguments.size() - 1);
    if (command == "--version") {
      std::printf("uinfer %.*s\n", static_cast<int>(uinfer::cli::kVersion.size()),
                  uinfer::cli::kVersion.data());
      return 0;
    }
    if (command == "--help" || command == "-h") {
      PrintMainHelp();
      return 0;
    }
    if (command == "info") {
      return uinfer::cli::RunInfo(rest);
    }
    if (command == "dump-logits") {
      return uinfer::cli::RunDumpLogits(rest);
    }
    if (command == "dump-hidden") {
      return uinfer::cli::RunDumpHidden(rest);
    }
    if (command == "ppl") {
      return uinfer::cli::RunPpl(rest);
    }
    if (command == "run") {
      return uinfer::cli::RunRun(rest);
    }
    if (command == "chat") {
      return uinfer::cli::RunChat(rest);
    }
    if (command == "serve") {
      return uinfer::cli::RunServe(rest);
    }
    if (command == "convert") {
      return uinfer::cli::RunConvert(rest);
    }
    if (command == "bench") {
      return uinfer::cli::RunBench(rest);
    }
    std::fprintf(stderr, "uinfer: %s: unknown command\n", command.c_str());
    return uinfer::cli::kUsageExit;
  } catch (const uinfer::cli::UsageError& error) {
    std::fprintf(stderr, "uinfer: %s\n", error.what());
    return uinfer::cli::kUsageExit;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "uinfer: %s\n", error.what());
    return 1;
  }
}
