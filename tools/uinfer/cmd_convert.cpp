#include <cstdio>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

#include <uinfer/error.h>
#include <uinfer/format.h>
#include <uinfer/model.h>

#include "../../src/model/weight_format.h"
#include "cli.h"

namespace uinfer::cli {
namespace {

void PrintConvertHelp() {
  std::printf(
      "Usage: uinfer convert --model DIR --quant Q --out FILE\n"
      "\n"
      "Reads config.json and model.safetensors from DIR, converts the weights and\n"
      "writes them to one .uinfer file, which loads without any conversion: pass\n"
      "it as --model to the other commands.\n"
      "\n"
      "Options:\n"
      "  --model DIR      model folder\n"
      "  --quant Q        %s\n"
      "                   (int4 files come from uinfer-gptq)\n"
      "  --out FILE       file to write; an older .uinfer file is replaced when\n"
      "                   writing succeeds, any other file is an error\n",
      QuantChoices().c_str());
}

}  // namespace

int RunConvert(std::span<const std::string> arguments) {
  const CommandLine command_line(arguments, {"model", "quant", "out"}, {"help"});
  if (command_line.Has("help")) {
    PrintConvertHelp();
    return 0;
  }
  const std::filesystem::path model = command_line.Require("model");
  const LoadOptions::Quant quant = ParseQuantOption(command_line.Require("quant"));
  const std::filesystem::path out = command_line.Require("out");
  if (detail::IsUinferFile(model)) {
    throw Error("'" + model.string() + "' is already a .uinfer file; convert reads a model folder");
  }

  // The model's own weights could be meant, and nothing else has a copy of them.
  if (std::filesystem::exists(out) && !detail::IsUinferFile(out)) {
    throw Error("'" + out.string() + "' exists and is not a .uinfer file, so it is not replaced");
  }

  const Weights weights = detail::LoadWeights(model, quant);
  write_uinfer(out, weights, quant);
  std::printf("wrote %s quant=%s bytes=%llu\n", out.string().c_str(), quant_name(quant),
              static_cast<unsigned long long>(std::filesystem::file_size(out)));
  return 0;
}

}  // namespace uinfer::cli
